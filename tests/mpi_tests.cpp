// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <flotelle/distributed_dof.h>
#include <flotelle/distributed_linalg.h>
#include <flotelle/fvm.h>
#include <flotelle/io.h>
#include <flotelle/modules.h>
#include <flotelle/parallel.h>
#include <iostream>

static bool test_periodic_partition(const flotelle::MpiRuntime &base, int dimension,
                                    flotelle::Reconstruction method, bool viscous = false) {
  using namespace flotelle;
  auto mesh = Mesh::cartesian(12, 4, dimension == 2 ? 1 : 3);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  mesh.pair_periodic("ymin", "ymax", {0, 1, 0});
  BoundaryCondition periodic;
  periodic.kind = BoundaryKind::periodic;
  std::map<std::string, BoundaryCondition> boundaries;
  for (auto name : {"xmin", "xmax", "ymin", "ymax"})
    boundaries[name] = periodic;
  Euler euler;
  NavierStokes ns;
  const Euler &physics = viscous ? static_cast<const Euler &>(ns) : euler;
  FvmOptions options;
  options.reconstruction = method;
  options.viscous = viscous;
  EulerFvm serial(mesh, physics, options, boundaries);
  Index variables = physics.variables(dimension);
  Vector state(serial.size()), rate(serial.size());
  std::vector<Index> owners(mesh.cells.size());
  for (Index cell = 0; cell < owners.size(); ++cell) {
    auto point = mesh.cells[cell].center;
    owners[cell] = point[0] < 0.5 ? 0 : 1;
    auto value = physics.conservative(1 + point[0], {0.3, point[1], 0}, 1 + point[2], dimension);
    std::copy(value.begin(), value.end(), state.begin() + cell * variables);
  }
  serial.residual(state, 0, rate);
  Index layers = method == Reconstruction::first_order ? 1 : method == Reconstruction::muscl ? 2 : 3;
  if (viscous) layers = std::max<Index>(layers, 2);
  auto part = partition_mesh(mesh, owners, base.rank(), base.size(), variables, serial);
  if (part.ghost_layers != layers) return false;
  if (layers > 1) {
    auto thin = partition_mesh(mesh, owners, base.rank(), base.size(), variables, layers - 1);
    try { EulerFvm rejected(thin.local, physics, options, boundaries); return false; }
    catch (const Error &e) {
      if (std::string_view(e.what()).find("insufficient ghost layers") == std::string_view::npos) return false;
    }
  }
  MpiRuntime runtime(base.communicator(), part.halo);
  EulerFvm local(part.local, physics, options, boundaries);
  Vector packed(local.size()), computed(local.size());
  for (Index cell = 0; cell < part.owned_cells; ++cell)
    std::copy_n(state.begin() + part.global_cell_ids[cell] * variables, variables,
                packed.begin() + cell * variables);
  runtime.exchange(packed);
  local.residual(packed, 0, computed);
  double error = 0;
  for (Index cell = 0; cell < part.owned_cells; ++cell)
    for (Index component = 0; component < variables; ++component)
      error = std::max(error, std::abs(computed[cell * variables + component] -
                                      rate[part.global_cell_ids[cell] * variables + component]));
  return runtime.maximum(error) < 1e-10;
}

static bool test_rebalance(const flotelle::MpiRuntime &base) {
  using namespace flotelle;
  auto mesh = Mesh::cartesian(12, 4, 2, {}, {3, 1, 1});
  mesh.pair_periodic("xmin", "xmax", {3, 0, 0});
  auto owners = balanced_owners(mesh, base.size());
  auto part = partition_mesh(mesh, owners, base.rank(), base.size(), 2, 2);
  FieldRegistry registry;
  auto &state = registry.add(std::make_unique<Field<>>("q", Location::cell, FieldRole::primary,
                                                      part.global_cell_ids.size(), 2, 3, DataLayout::soa));
  auto &scalar = registry.add(std::make_unique<Field<>>("p", Location::cell, FieldRole::auxiliary,
                                                       part.global_cell_ids.size(), 1));
  std::array fields{&state, &scalar};
  Vector costs(part.owned_cells);
  for (Index cell = 0; cell < part.owned_cells; ++cell) {
    Index global = part.global_cell_ids[cell];
    costs[cell] = owners[global] == 0 ? 3 : 1;
    scalar.value(cell, 0) = global + 1;
    for (Index level = 0; level < 3; ++level)
      for (Index component = 0; component < 2; ++component)
        state.value(cell, component, level) = 1000 * level + 100 * component + global + 1;
  }
  double error = 0;
  auto invalid = costs;
  if (!base.rank())
    invalid[0] = -1;
  try {
    rebalance(part, base, invalid, fields);
    error = 1;
  } catch (const Error &) {
  }
  if (part.owned_cells != 48 || state.version())
    error = 1;
  MpiRuntime old(base.communicator(), part.halo);
  auto integral = [&] {
    double total = 0;
    for (Index i = 0; i < part.owned_cells; ++i)
      total += part.local.cells[i].volume * scalar.value(i, 0);
    return base.sum(total);
  };
  auto expected = owners;
  Index used = 0;
  for (auto &owner : expected)
    if (!owner && ++used > 32) owner = 1;
  auto reference = partition_mesh(mesh, expected, base.rank(), base.size(), 2, 2);
  mesh = {};
  double initial = integral();
  rebalance(part, base, costs, fields);
  if (std::abs(integral() - initial) > 1e-12 || part.global_face_ids != reference.global_face_ids ||
      std::set<Index>(part.global_cell_ids.begin(), part.global_cell_ids.end()) !=
      std::set<Index>(reference.global_cell_ids.begin(), reference.global_cell_ids.end())) error = 1;
  for (Index i = 0; i < part.local.faces.size(); ++i)
    if (part.local.faces[i].periodic_partner != reference.local.faces.at(i).periodic_partner) error = 1;
  Vector obsolete(2 * part.global_cell_ids.size());
  try { old.exchange(obsolete); error = 1; } catch (const Error &) {}
  double work = 0;
  for (Index cell = 0; cell < part.global_cell_ids.size(); ++cell) {
    Index global = part.global_cell_ids[cell];
    if (cell < part.owned_cells)
      work += owners[global] == 0 ? 3 : 1;
    if (scalar.value(cell, 0) != global + 1)
      error = 1;
    for (Index level = 0; level < 3; ++level)
      for (Index component = 0; component < 2; ++component)
        if (state.value(cell, component, level) != 1000 * level + 100 * component + global + 1)
          error = 1;
  }
  if (work != 96 || part.ghost_layers != 2 || state.version() != 1 || scalar.version() != 1)
    error = 1;
  rebalance(part, base, Vector(part.owned_cells, 1), registry);
  if (std::abs(integral() - initial) > 1e-12 || part.owned_cells != 48 || scalar.version() != 2) error = 1;
  for (Index i = part.owned_cells; i < state.entities(); ++i) state.value(i, 1, 2) = -1;
  exchange_field(MpiRuntime(base.communicator(), part.halo), state, 2);
  for (Index i = 0; i < state.entities(); ++i)
    if (state.value(i, 1, 2) != part.global_cell_ids[i] + 2101) error = 1;
  return base.maximum(error) == 0;
}

static bool test_arbitrary_rows(const flotelle::MpiRuntime &rt) {
  using namespace flotelle;
  const std::array<Index, 6> ids{70, 2, 90, 0, std::numeric_limits<Index>::max(), 6};
  auto layout = distribute_rows(3, rt);
  std::vector<Index> owned(ids.begin() + 3 * rt.rank(), ids.begin() + 3 * rt.rank() + 3);
  std::vector<SparseContribution> entries;
  std::vector<RowLoad> loads;
  Index first = 3 * (1 - rt.rank());
  for (Index i = first; i < first + 3; ++i) {
    entries.push_back({i, i, 3});
    entries.push_back({i, (i + 1) % 6, -1});
    entries.push_back({i, (i + 3) % 6, 2});
    entries.push_back({i, (i + 3) % 6, -2});
    loads.push_back({i, static_cast<double>(i + 1)});
  }
  auto reference = assemble_rows(layout, entries, loads, rt);
  for (auto &e : entries) { e.row = ids[e.row]; e.column = ids[e.column]; }
  for (auto &l : loads) l.row = ids[l.row];
  auto actual = assemble_rows(owned, entries, loads, rt);
  auto &a = actual.matrix;
  auto &b = reference.matrix;
  bool failed = a.local.entries != b.local.entries || a.local.offsets != b.local.offsets ||
                a.local.columns != b.local.columns || a.global_ids.size() != 4 || a.global_ids.back() != ids[first] ||
                !std::ranges::equal(actual.rhs.values(), reference.rhs.values());
  MpiRuntime(rt.communicator(), a.halo).exchange(actual.rhs.values());
  failed |= actual.rhs.values().back() != first + 1;
  if (rt.rank()) entries.push_back({ids[0], 1234, 1});
  try { assemble_rows(owned, entries, loads, rt); failed = true; } catch (const Error &) {}
  if (rt.rank()) owned[0] = ids[0];
  try { assemble_rows(owned, {}, {}, rt); failed = true; } catch (const Error &) {}
  return !rt.maximum(failed);
}

static bool test_amg_partitions(const flotelle::MpiRuntime &base) {
  using namespace flotelle;
  struct Result {
    Index iterations;
    Vector correction;
    bool valid;
  };
  auto run = [](const MpiRuntime &rt, Index width, bool cyclic) {
    const Index n = width * width;
    auto id = [](Index i) { return 101 + 7 * i; };
    auto exact = [](Index i) { return 1 + std::sin(0.073 * static_cast<double>(i)); };
    std::vector<Index> owned;
    std::vector<SparseContribution> entries;
    std::vector<RowLoad> loads;
    for (Index i = 0; i < n; ++i) {
      Index owner = cyclic ? (i / width + i % width) % rt.size() : i * rt.size() / n;
      if (owner != rt.rank()) continue;
      owned.push_back(id(i));
      auto add = [&](Index j, double value) {
        entries.push_back({id(i), id(j), value});
        loads.push_back({id(i), value * exact(j)});
      };
      add(i, 4);
      if (i % width) add(i - 1, -1);
      if (i % width + 1 < width) add(i + 1, -1);
      if (i >= width) add(i - width, -1);
      if (i + width < n) add(i + width, -1);
    }
    auto system = assemble_rows(owned, entries, loads, rt);
    auto &a = system.matrix;
    MpiRuntime halo(rt.communicator(), a.halo);
    DistributedAmg amg(a, rt, {.max_levels = width == 10 ? 2u : 10u, .coarse_size = 8});
    Vector correction(owned.size());
    amg.apply(system.rhs.values().first(owned.size()), correction);
    DistributedVector x(a);
    auto info = distributed_cg(a, halo, system.rhs, x, amg, 1e-11, 60);
    bool valid = info.converged && amg.levels() >= (width == 10 ? 2u : 3u);
    for (Index i = 0; i < x.size(); ++i)
      valid &= std::abs(x.values()[i] - exact((a.global_ids[i] - 101) / 7)) < 1e-9;
    return Result{info.iterations, std::move(correction), valid};
  };
  bool failed = false;
  for (Index width : {10u, 24u}) {
    auto reference = run(MpiRuntime(MPI_COMM_SELF), width, false);
    failed |= !reference.valid;
    for (bool cyclic : {false, true}) {
      auto actual = run(base, width, cyclic);
      failed |= !actual.valid || actual.iterations > 2 * reference.iterations;
      if (!base.rank())
        std::cout << width << "x" << width << " ranks " << base.size() << " cyclic " << cyclic
                  << " iterations " << actual.iterations << " serial " << reference.iterations << '\n';
      // With an exact second level, P^T A P and both transfers must agree up to reordering.
      if (width == 10) {
        Index local = 0;
        for (Index i = 0; i < width * width; ++i) {
          Index owner = cyclic ? (i / width + i % width) % base.size() : i * base.size() / (width * width);
          if (owner == base.rank())
            failed |= std::abs(actual.correction[local++] - reference.correction[i]) > 1e-11;
        }
      }
    }
  }
  return !base.maximum(failed);
}

static bool test_distributed_amg(const flotelle::MpiRuntime &base) {
  using namespace flotelle;
  const auto layout = distribute_rows(base.rank() ? 119 : 73, base);
  Index other = 1 - base.rank();
  std::vector<SparseContribution> entries;
  std::vector<RowLoad> loads;
  auto exact = [](Index row) { return 1 + std::sin(0.07 * static_cast<double>(row)); };
  for (Index row = layout.offsets[other]; row < layout.offsets[other + 1]; ++row) {
    auto add = [&](Index column, double coefficient) {
      entries.push_back({row, column, coefficient});
      loads.push_back({row, coefficient * exact(column)});
    };
    add(row, 2);
    add(row, 2);
    if (row % 16)
      add(row - 1, -1);
    if (row % 16 != 15)
      add(row + 1, -1);
    if (row >= 16)
      add(row - 16, -1);
    if (row + 16 < layout.offsets.back())
      add(row + 16, -1);
  }
  auto system = assemble_rows(layout, entries, loads, base);
  const auto &matrix = system.matrix;
  MpiRuntime runtime(base.communicator(), matrix.halo);
  DistributedAmg amg(matrix, base, {.coarse_size = 8});
  double error = amg.levels() < 3 ? 1 : 0;
  Vector pulse(matrix.owned_rows), correction(pulse.size());
  if (base.rank() == 0)
    pulse[0] = 1;
  amg.apply(pulse, correction);
  if (base.rank() == 1 && magnitude(correction) < 1e-15)
    error = 1;
  DistributedVector solution(matrix);
  auto info = distributed_cg(matrix, runtime, system.rhs, solution, amg, 1e-11, 50);
  if (!info.converged)
    error = 1;
  for (Index row = 0; row < solution.size(); ++row)
    error = std::max(error, std::abs(solution.values()[row] - exact(matrix.global_ids[row])));
  if (base.rank())
    entries.push_back({0, layout.offsets.back(), 1});
  try {
    assemble_rows(layout, entries, loads, base);
    error = 1;
  } catch (const Error &) {
  }
  try {
    DistributedAmg inconsistent(matrix, base, {.coarse_size = 5 + base.rank()});
    error = 1;
  } catch (const Error &) {
  }
  return runtime.maximum(error) < 1e-9;
}

static bool test_remote_constraints(const flotelle::MpiRuntime &rt) {
  using namespace flotelle;
  DofMap reference{Location::vertex, 8, 1};
  reference.masters.resize(8);
  reference.masters[7] = 6;
  reference.masters[6] = 3;
  reference.masters[1] = 0;
  reference.fixed_values.resize(8);
  reference.fixed_values[1] = 2.5;
  SparseMatrix natural;
  natural.n = 8;
  Vector load{1, 2, 3, 4, 5, 6, 7, 8};
  DistributedMixedDofMap map;
  std::vector<MatrixContribution> entries;
  std::vector<LoadContribution> loads;
  auto dof = [](Index i) -> FieldDof { return {i / 4, i % 4}; };
  for (Index i = 0; i < 8; ++i) {
    natural.offsets.push_back(natural.entries.size());
    bool mine = i % 2 == rt.rank();
    if (mine) {
      map.owned.push_back({dof(i), i, reference.masters[i], reference.fixed_values[i]});
      loads.push_back({dof(i), load[i]});
    } else map.ghosts.emplace_back(dof(i), i);
    for (Index j = 0; j < 8; ++j) {
      if (i + 1 < j || j + 1 < i) continue;
      double v = i == j ? 4 : -1;
      natural.columns.push_back(j);
      natural.entries.push_back(v);
      if (mine) entries.push_back({dof(i), dof(j), v});
    }
  }
  natural.offsets.push_back(natural.entries.size());
  auto [a, b] = constrain_system(natural, load, reference);
  Vector x(8);
  bool failed = !cg(a, b, x, IdentityPreconditioner{}, 1e-13).converged;
  auto exact = expand_dof_solution(x, reference);
  auto assembled = assemble_distributed_system(map, entries, loads, rt);
  auto &system = assembled.system;
  DistributedVector solution(system.matrix);
  MpiRuntime runtime(rt.communicator(), system.matrix.halo);
  failed |= !distributed_cg(system.matrix, runtime, system.rhs, solution, 1e-13).converged;
  std::fill(solution.values().begin() + solution.owned_size(), solution.values().end(), -999);
  auto result = assembled.recover(solution, rt);
  for (Index j = 0; j < 4; ++j) {
    failed |= std::abs(result.at(j) - exact[map.owned[j].id]) > 1e-11;
    failed |= std::abs(result.at(j + 4) - exact[map.ghosts[j].second]) > 1e-11;
  }
  for (int mode = 0; mode < 3; ++mode) {
    auto bad = map;
    if (!rt.rank()) {
      if (mode == 0) bad.owned[0].fixed = 3;
      if (mode == 1) bad.owned[0].master = 1;
      if (mode == 2) bad.owned[0].master = 999;
    }
    try { assembled = assemble_distributed_system(bad, entries, loads, rt); failed = true; }
    catch (const Error &) {}
    failed |= assembled.recover(solution, rt) != result;
  }
  return !rt.maximum(failed);
}

static bool test_distributed_system(const flotelle::MpiRuntime &base) {
  using namespace flotelle;
  MixedDofMap fields;
  DofMap pressure{Location::cell, 4, 1};
  pressure.ordering = {2, 0, 3, 1};
  fields.add("pressure", pressure);
  DofMap displacement{Location::vertex, 2, 2};
  displacement.fixed_values.resize(4);
  displacement.fixed_values[0] = 5;
  displacement.masters.resize(4);
  displacement.masters[3] = 1;
  fields.add("displacement", displacement);
  const std::vector<Index> owners{0, 0, 1, 1, 0, 1, 0, 1};
  std::vector<MatrixContribution> entries;
  std::vector<LoadContribution> loads;
  const std::array<FieldDof, 8> dofs{{{0, 1}, {0, 3}, {0, 0}, {0, 2}, {1, 0}, {1, 0, 1}, {1, 1}, {1, 1, 1}}};
  const Vector exact{1, 2, 3, 4, 5, 6, 7, 0};
  for (Index row = 0; row < dofs.size(); ++row) {
    Index root = row == 7 ? 5 : row;
    entries.push_back({dofs[row], dofs[row], 2});
    loads.push_back({dofs[row], 2 * exact[root]});
    if (owners[row] == base.rank())
      continue;
    Index column = row == 6 ? 7 : (row + 1) % 7;
    entries.push_back({dofs[row], dofs[column], -1});
    loads.push_back({dofs[row], -exact[column == 7 ? 5 : column]});
  }
  auto system = assemble_distributed_system(fields, owners, entries, loads, base);
  const auto &matrix = system.matrix;
  MpiRuntime runtime(base.communicator(), matrix.halo);
  DistributedVector solution(matrix);
  double error = 0;
  for (auto kind : {LocalSolver::identity, LocalSolver::jacobi, LocalSolver::block_jacobi,
                    LocalSolver::ilu0, LocalSolver::lu_sgs}) {
    auto local = distributed_preconditioner(matrix, runtime, kind, 2);
    std::fill(solution.values().begin(), solution.values().end(), -3);
    Index calls = 0;
    auto monitor = [&](Index iteration, double residual) {
      if (iteration != ++calls || !std::isfinite(residual))
        error = 1;
    };
    auto info = distributed_gmres(matrix, runtime, system.rhs, solution, *local, 1e-12, 100, 2, monitor);
    if (!info.converged || calls != info.iterations || info.residual > 1e-10 ||
        (kind == LocalSolver::identity && calls <= 2))
      error = 1;
    for (Index row = 0; row < solution.size(); ++row)
      error = std::max(error, std::abs(solution.values()[row] - exact[matrix.global_ids[row]]));
    std::fill(solution.values().begin() + matrix.owned_rows, solution.values().end(), 999);
    auto initial = distributed_gmres(matrix, runtime, system.rhs, solution, *local, 1e-11, 0, 2);
    if (!initial.converged || initial.iterations)
      error = 1;
    for (Index row = matrix.owned_rows; row < solution.size(); ++row)
      error = std::max(error, std::abs(solution.values()[row] - exact[matrix.global_ids[row]]));
  }
  if (base.rank() == 1)
    loads.push_back({{0, 99}, 1});
  try {
    assemble_distributed_system(fields, owners, entries, loads, base);
    error = 1;
  } catch (const Error &) {
  }
  auto singular = matrix;
  if (base.rank() == 0)
    singular.local.entries.front() = 0;
  try {
    distributed_preconditioner(singular, runtime, LocalSolver::jacobi);
    error = 1;
  } catch (const Error &) {
  }
  return base.maximum(error) < 1e-9;
}

int main(int argc, char **argv) {
  flotelle::MpiSession session(&argc, &argv);
  flotelle::HaloPlan plan;
  plan.components = 2;
  flotelle::MpiRuntime base;
  if (!test_amg_partitions(base)) return 21;
  if (argc == 2 && std::string_view(argv[1]) == "--amg") return 0;
  if (base.size() != 2)
    return 2;
  if (!test_arbitrary_rows(base)) return 19;
  if (!test_distributed_amg(base))
    return 17;
  if (!test_rebalance(base))
    return 18;
  if (!test_remote_constraints(base)) return 20;
  if (!test_distributed_system(base))
    return 15;
  for (int dimension : {2, 3})
    for (auto method : {flotelle::Reconstruction::first_order, flotelle::Reconstruction::muscl,
                        flotelle::Reconstruction::weno5, flotelle::Reconstruction::teno5})
      if (!test_periodic_partition(base, dimension, method))
        return 16;
  if (!test_periodic_partition(base, 2, flotelle::Reconstruction::first_order, true)) return 21;
  int peer = base.rank() == 0 ? 1 : 0;
  plan.peers.push_back({peer, {0}, {1}});
  flotelle::MpiRuntime runtime(MPI_COMM_WORLD, plan);
  std::vector<double> field = {static_cast<double>(runtime.rank() + 1),
                               10 + static_cast<double>(runtime.rank()), 0, 0};
  runtime.exchange(field);
  if (std::abs(field[2] - static_cast<double>(peer + 1)) > 1e-12 ||
      std::abs(field[3] - (10 + static_cast<double>(peer))) > 1e-12)
    return 3;
  if (std::abs(runtime.sum(field[0]) - 3) > 1e-12 || std::abs(runtime.maximum(field[0]) - 2) > 1e-12)
    return 4;
  auto mesh = flotelle::Mesh::cartesian(4, 2);
  std::vector<flotelle::Index> owners(mesh.cells.size());
  for (flotelle::Index c = 0; c < mesh.cells.size(); ++c)
    owners[c] = mesh.cells[c].center[0] < 0.5 ? 0 : 1;
  auto partition = flotelle::partition_mesh(mesh, owners, runtime.rank(), runtime.size(), 4);
  flotelle::DofMap global_dofs;
  global_dofs.location = flotelle::Location::cell;
  global_dofs.entities = mesh.cells.size();
  global_dofs.components = 2;
  global_dofs.per_component = 2;
  auto local_dofs = flotelle::distribute_cell_dofs(global_dofs, partition);
  flotelle::MpiRuntime dof_runtime(MPI_COMM_WORLD, local_dofs.halo);
  flotelle::Vector dof_values(local_dofs.size(), 0);
  for (flotelle::Index entity = 0; entity < local_dofs.owned_entities; ++entity)
    for (flotelle::Index component = 0; component < 2; ++component)
      for (flotelle::Index local = 0; local < 2; ++local)
        dof_values[local_dofs.local_index(entity, component, local)] =
            static_cast<double>(local_dofs.global_index(entity, component, local));
  dof_runtime.exchange(dof_values);
  for (flotelle::Index entity = 0; entity < local_dofs.global_entity_ids.size(); ++entity)
    for (flotelle::Index component = 0; component < 2; ++component)
      for (flotelle::Index local = 0; local < 2; ++local)
        if (std::abs(dof_values[local_dofs.local_index(entity, component, local)] -
                     static_cast<double>(local_dofs.global_index(entity, component, local))) > 1e-12)
          return 12;
  flotelle::MpiRuntime partition_runtime(MPI_COMM_WORLD, partition.halo);
  flotelle::Euler physics;
  flotelle::FvmOptions options;
  options.reconstruction = flotelle::Reconstruction::first_order;
  flotelle::EulerFvm serial_operator(mesh, physics, options);
  flotelle::Vector serial_state(serial_operator.size()), serial_rate(serial_operator.size());
  for (flotelle::Index c = 0; c < mesh.cells.size(); ++c) {
    auto x = mesh.cells[c].center;
    auto value = physics.conservative(1 + 0.1 * x[0], {0.3, -0.1, 0}, 1 + 0.1 * x[1], 2);
    std::copy(value.begin(), value.end(), serial_state.begin() + static_cast<std::ptrdiff_t>(4 * c));
  }
  serial_operator.residual(serial_state, 0, serial_rate);
  flotelle::EulerFvm local_operator(partition.local, physics, options);
  flotelle::Vector local_state(local_operator.size(), 0), local_rate(local_operator.size());
  for (flotelle::Index c = 0; c < partition.owned_cells; ++c) {
    auto global = partition.global_cell_ids[c];
    std::copy_n(serial_state.begin() + static_cast<std::ptrdiff_t>(4 * global), 4,
                local_state.begin() + static_cast<std::ptrdiff_t>(4 * c));
  }
  partition_runtime.exchange(local_state);
  flotelle::Field<double> distributed("state", flotelle::Location::cell, flotelle::FieldRole::primary,
                                      partition.local.cells.size(), 4, 2, flotelle::DataLayout::soa);
  for (flotelle::Index c = 0; c < partition.owned_cells; ++c)
    for (flotelle::Index q = 0; q < 4; ++q) {
      distributed.value(c, q, 0) = local_state[4 * c + q];
      distributed.value(c, q, 1) = 2 * local_state[4 * c + q];
    }
  flotelle::exchange_field(partition_runtime, distributed, 0);
  flotelle::exchange_field(partition_runtime, distributed, 1);
  for (flotelle::Index c = 0; c < partition.local.cells.size(); ++c) {
    auto global = partition.global_cell_ids[c];
    for (flotelle::Index q = 0; q < 4; ++q)
      for (flotelle::Index level = 0; level < 2; ++level)
        if (std::abs(distributed.value(c, q, level) - (level == 0 ? 1 : 2) * serial_state[4 * global + q]) >
            1e-12)
          return 8;
  }
  local_operator.residual(local_state, 0, local_rate);
  double local_error = 0;
  for (flotelle::Index c = 0; c < partition.owned_cells; ++c) {
    auto global = partition.global_cell_ids[c];
    for (flotelle::Index q = 0; q < 4; ++q)
      local_error = std::max(local_error, std::abs(local_rate[4 * c + q] - serial_rate[4 * global + q]));
  }
  if (partition_runtime.maximum(local_error) > 1e-10)
    return 5;
  auto second_partition = flotelle::partition_mesh(mesh, owners, runtime.rank(), runtime.size(), 4, 2);
  flotelle::MpiRuntime second_runtime(MPI_COMM_WORLD, second_partition.halo);
  flotelle::FvmOptions second_options;
  second_options.reconstruction = flotelle::Reconstruction::muscl;
  second_options.gradient = flotelle::GradientKind::least_squares;
  second_options.limiter = flotelle::LimiterKind::venkatakrishnan;
  second_options.flux = flotelle::FluxKind::hllc;
  flotelle::EulerFvm second_serial(mesh, physics, second_options);
  flotelle::EulerFvm second_local(second_partition.local, physics, second_options);
  flotelle::Vector second_serial_rate(second_serial.size());
  second_serial.residual(serial_state, 0, second_serial_rate);
  flotelle::Vector second_state(second_local.size(), 0), second_rate(second_local.size());
  for (flotelle::Index c = 0; c < second_partition.owned_cells; ++c) {
    auto global = second_partition.global_cell_ids[c];
    std::copy_n(serial_state.begin() + static_cast<std::ptrdiff_t>(4 * global), 4,
                second_state.begin() + static_cast<std::ptrdiff_t>(4 * c));
  }
  second_runtime.exchange(second_state);
  second_local.residual(second_state, 0, second_rate);
  double second_error = 0;
  for (flotelle::Index c = 0; c < second_partition.owned_cells; ++c) {
    auto global = second_partition.global_cell_ids[c];
    for (flotelle::Index q = 0; q < 4; ++q)
      second_error =
          std::max(second_error, std::abs(second_rate[4 * c + q] - second_serial_rate[4 * global + q]));
  }
  if (second_runtime.maximum(second_error) > 1e-10)
    return 13;
  auto mesh3 = flotelle::Mesh::cartesian_3d(4, 2, 2);
  std::vector<flotelle::Index> owners3(mesh3.cells.size());
  for (flotelle::Index c = 0; c < mesh3.cells.size(); ++c)
    owners3[c] = mesh3.cells[c].center[0] < 0.5 ? 0 : 1;
  auto partition3 = flotelle::partition_mesh(mesh3, owners3, runtime.rank(), runtime.size(), 5, 2);
  flotelle::MpiRuntime runtime3(MPI_COMM_WORLD, partition3.halo);
  flotelle::EulerFvm serial3(mesh3, physics, second_options);
  flotelle::EulerFvm local3(partition3.local, physics, second_options);
  flotelle::Vector state3(serial3.size()), rate3(serial3.size());
  for (flotelle::Index c = 0; c < mesh3.cells.size(); ++c) {
    auto x = mesh3.cells[c].center;
    auto value = physics.conservative(1 + 0.1 * x[0], {0.2, -0.1, 0.05}, 1 + 0.1 * x[2], 3);
    std::copy(value.begin(), value.end(), state3.begin() + static_cast<std::ptrdiff_t>(5 * c));
  }
  serial3.residual(state3, 0, rate3);
  flotelle::Vector local_state3(local3.size(), 0), local_rate3(local3.size());
  for (flotelle::Index c = 0; c < partition3.owned_cells; ++c) {
    auto global = partition3.global_cell_ids[c];
    std::copy_n(state3.begin() + static_cast<std::ptrdiff_t>(5 * global), 5,
                local_state3.begin() + static_cast<std::ptrdiff_t>(5 * c));
  }
  runtime3.exchange(local_state3);
  local3.residual(local_state3, 0, local_rate3);
  double error3 = 0;
  for (flotelle::Index c = 0; c < partition3.owned_cells; ++c) {
    auto global = partition3.global_cell_ids[c];
    for (flotelle::Index q = 0; q < 5; ++q)
      error3 = std::max(error3, std::abs(local_rate3[5 * c + q] - rate3[5 * global + q]));
  }
  if (runtime3.maximum(error3) > 1e-10)
    return 14;
  flotelle::SparseMatrix global_matrix;
  global_matrix.n = 8;
  global_matrix.offsets.push_back(0);
  for (flotelle::Index row = 0; row < 8; ++row) {
    if (row > 0) {
      global_matrix.columns.push_back(row - 1);
      global_matrix.entries.push_back(-1);
    }
    global_matrix.columns.push_back(row);
    global_matrix.entries.push_back(2);
    if (row + 1 < 8) {
      global_matrix.columns.push_back(row + 1);
      global_matrix.entries.push_back(-1);
    }
    global_matrix.offsets.push_back(global_matrix.entries.size());
  }
  std::vector<flotelle::Index> row_owners(8);
  for (flotelle::Index row = 0; row < 8; ++row)
    row_owners[row] = row < 4 ? 0 : 1;
  auto distributed_matrix =
      flotelle::partition_sparse_matrix(global_matrix, row_owners, runtime.rank(), runtime.size());
  flotelle::MpiRuntime matrix_runtime(MPI_COMM_WORLD, distributed_matrix.halo);
  flotelle::DistributedVector distributed_rhs(distributed_matrix);
  flotelle::DistributedVector distributed_solution(distributed_matrix);
  for (flotelle::Index row = 0; row < distributed_matrix.owned_rows; ++row)
    distributed_rhs.values()[row] = 1;
  auto linear_info = flotelle::distributed_cg(distributed_matrix, matrix_runtime, distributed_rhs,
                                              distributed_solution, 1e-12, 100);
  if (!linear_info.converged)
    return 9;
  flotelle::Vector serial_rhs(8, 1), serial_solution(8, 0);
  flotelle::Jacobi serial_preconditioner(global_matrix);
  auto serial_info =
      flotelle::cg(global_matrix, serial_rhs, serial_solution, serial_preconditioner, 1e-12, 100);
  if (!serial_info.converged)
    return 10;
  for (flotelle::Index row = 0; row < distributed_matrix.owned_rows; ++row)
    if (std::abs(distributed_solution.values()[row] - serial_solution[distributed_matrix.global_ids[row]]) >
        1e-10)
      return 11;
  auto prefix = (std::filesystem::temp_directory_path() / "flotelle_parallel_test").string();
  flotelle::PartitionCheckpoint checkpoint{local_state, local_state, 0.2, 0.1, 3};
  flotelle::save_partition_checkpoint(prefix, partition, checkpoint, partition_runtime);
  auto restored = flotelle::load_partition_checkpoint(prefix, partition, partition_runtime);
  if (restored.state != local_state || restored.previous_state != local_state ||
      std::abs(restored.time - 0.2) > 1e-12 || restored.steps != 3)
    return 6;
  flotelle::PluginHost archives;
  flotelle::save_partition_checkpoint(archives.catalog(), prefix + ".chk", partition, checkpoint, partition_runtime);
  auto registered = flotelle::load_partition_checkpoint(archives.catalog(), prefix + ".chk", partition, partition_runtime);
  if (registered.state != local_state || registered.previous_state != local_state || registered.steps != 3)
    return 12;
  std::filesystem::remove(prefix + ".rank" + std::to_string(runtime.rank()) + ".chk");
  flotelle::write_parallel_vtu(prefix, partition, local_state, 4, partition_runtime);
  if (runtime.rank() == 0 &&
      (!std::filesystem::exists(prefix + ".pvtu") || !std::filesystem::exists(prefix + ".rank0.vtu") ||
       !std::filesystem::exists(prefix + ".rank1.vtu")))
    return 7;
  partition_runtime.barrier();
  std::filesystem::remove(prefix + ".rank" + std::to_string(runtime.rank()) + ".pchk");
  std::filesystem::remove(prefix + ".rank" + std::to_string(runtime.rank()) + ".vtu");
  partition_runtime.barrier();
  if (runtime.rank() == 0) {
    std::filesystem::remove(prefix + ".manifest");
    std::filesystem::remove(prefix + ".pvtu");
  }
  if (runtime.rank() == 0)
    std::cout << "MPI tests passed\n";
  return 0;
}
