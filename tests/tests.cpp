// SPDX-License-Identifier: MIT
#include <flotelle/ad.h>
#include <flotelle/adaptation.h>
#include <flotelle/adjoint.h>
#include <flotelle/configuration.h>
#include <flotelle/coupling.h>
#include <flotelle/derivatives.h>
#include <flotelle/diagnostics.h>
#include <flotelle/distributed_dof.h>
#include <flotelle/dof.h>
#include <flotelle/fem.h>
#include <flotelle/field.h>
#include <flotelle/flotelle.h>
#include <flotelle/fvm.h>
#include <flotelle/fsi.h>
#include <flotelle/geometry.h>
#include <flotelle/io.h>
#include <flotelle/kinematics.h>
#include <flotelle/materials.h>
#include <flotelle/memory.h>
#include <flotelle/modules.h>
#include <flotelle/mesh_motion.h>
#include <flotelle/multigrid.h>
#include <flotelle/nonlinear.h>
#include <flotelle/overset.h>
#include <flotelle/parallel.h>
#include <flotelle/reference_elements.h>
#include <flotelle/reaction.h>
#include <flotelle/reverse_ad.h>
#include <flotelle/simulation.h>
#include <flotelle/time.h>
#include <flotelle/transport.h>
#include <fstream>
#include <numbers>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#define CHECK(condition)                                                                                     \
  do {                                                                                                       \
    if (!(condition))                                                                                        \
      throw std::runtime_error("check failed: " #condition);                                                 \
  } while (false)
#include <cmath>
#include <filesystem>
#include <iostream>

using namespace flotelle;
template <class T> concept HasHostLoop = requires(T &backend, std::function<void(Index)> callback) {
  backend.for_each(Index{}, callback);
};
static_assert(HasHostLoop<HostExecution> && !HasHostLoop<ExecutionBackend> && !HasHostLoop<DeviceBackend>);
static bool close(double a, double b, double tol = 1e-9) {
  return std::abs(a - b) <= tol * std::max({1.0, std::abs(a), std::abs(b)});
}
static void test_mesh() {
  auto thin = Mesh::cartesian_3d(2, 2, 1);
  CHECK(thin.dimension == 3);
  CHECK(thin.cells[0].faces.size() == 6);
  for (Index nz : {Index{1}, Index{3}}) {
    Mesh m = Mesh::cartesian(4, 5, nz);
    CHECK(m.cells.size() == 4 * 5 * nz);
    for (auto &c : m.cells)
      CHECK(c.volume > 0 && c.faces.size() == static_cast<Index>(m.dimension * 2));
    for (auto &f : m.faces)
      CHECK(close(norm(f.normal), 1));
  }
}
static void test_wall_distance_metric() {
  Mesh mesh = Mesh::cartesian(4, 4);
  std::vector<std::string> walls{"ymin", "ymax"};
  auto generator = [walls](const Mesh &grid) { return wall_distance(grid, walls); };
  mesh.set_cell_metric(std::string(wall_distance_metric), generator(mesh), generator);
  auto verify = [&](double height) {
    auto distance = mesh.cell_metric(wall_distance_metric);
    CHECK(distance.size() == mesh.cells.size());
    for (Index c = 0; c < mesh.cells.size(); ++c)
      CHECK(close(distance[c], std::min(mesh.cells[c].center[1], height - mesh.cells[c].center[1]), 1e-12));
  };
  verify(1);
  for (auto &point : mesh.points) point.current[1] *= 2;
  mesh.rebuild_geometry();
  verify(2);
  std::vector<Index> owners(mesh.cells.size());
  for (Index c = 0; c < owners.size(); ++c) owners[c] = c < owners.size() / 2 ? 0 : 1;
  auto partition = partition_mesh(mesh, owners, 0, 2, 1);
  auto global = mesh.cell_metric(wall_distance_metric);
  auto local = partition.local.cell_metric(wall_distance_metric);
  CHECK(local.size() == partition.global_cell_ids.size());
  for (Index c = 0; c < local.size(); ++c) CHECK(close(local[c], global[partition.global_cell_ids[c]], 1e-12));
}
static void test_flux() {
  Euler e;
  for (int d : {2, 3}) {
    auto u = e.conservative(1.2, {0.3, -0.1, 0.2}, 1.5, d);
    Vector expected(u.size());
    e.flux(u, {1, 0, 0}, d, expected);
    for (auto kind : {FluxKind::rusanov, FluxKind::roe, FluxKind::hllc, FluxKind::ausm_plus_up}) {
      auto f = numerical_flux(e, kind, u, u, {1, 0, 0}, d);
      for (Index i = 0; i < f.size(); ++i)
        CHECK(close(f[i], expected[i]));
    }
  }
}
static void test_uniform() {
  Euler e;
  for (Index nz : {Index{1}, Index{2}}) {
    Mesh m = Mesh::cartesian(5, 4, nz);
    auto u = e.conservative(1, {0.4, 0.2, 0.1}, 1, m.dimension);
    Vector state(m.cells.size() * u.size()), r(state.size());
    for (Index c = 0; c < m.cells.size(); ++c)
      std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(c * u.size()));
    for (auto flux : {FluxKind::rusanov, FluxKind::roe, FluxKind::hllc, FluxKind::ausm_plus_up}) {
      FvmOptions opt;
      opt.flux = flux;
      opt.reconstruction = Reconstruction::muscl;
      EulerFvm op(m, e, opt);
      op.residual(state, 0, r);
      for (double v : r)
        CHECK(std::abs(v) < 1e-8);
      double t = 0;
      TimeIntegrator(IntegratorKind::ssp_rk3).step(op, state, t, 0.001);
      for (Index c = 0; c < m.cells.size(); ++c)
        for (Index q = 0; q < u.size(); ++q)
          CHECK(close(state[c * u.size() + q], u[q]));
    }
  }
}
static void test_linear() {
  SparseMatrix a;
  a.n = 2;
  a.offsets = {0, 2, 4};
  a.columns = {0, 1, 0, 1};
  a.entries = {4, 1, 1, 3};
  a.validate();
  Vector b = {1, 2};
  IdentityPreconditioner id;
  Jacobi jac(a);
  BlockJacobi block(a, 2);
  ILU0 ilu(a);
  LUSGS lusgs(a);
  for (const Preconditioner *m : std::array<const Preconditioner *, 5>{&id, &jac, &block, &ilu, &lusgs}) {
    for (int method = 0; method < 3; ++method) {
      Vector x(2, 0);
      Index count = 0;
      auto monitor = [&](Index iteration, double residual) {
        CHECK(iteration == ++count && std::isfinite(residual) && residual >= 0);
      };
      SolveInfo info = method == 0   ? cg(a, b, x, *m, 1e-10, 100, monitor)
                       : method == 1 ? gmres(a, b, x, *m, 1e-10, 100, 30, monitor)
                                     : bicgstab(a, b, x, *m, 1e-10, 100, monitor);
      CHECK(info.converged && count == info.iterations);
      CHECK(close(x[0], 1.0 / 11));
      CHECK(close(x[1], 7.0 / 11));
    }
  }
  flotelle_matrix old{2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4, 1, 1, 3}};
  flotelle_multivector rhs{{1, 2}}, x{{0, 0}};
  flotelle_result result;
  flotelle_config config;
  CHECK(flotelle_solve(&old, &x, &rhs, &result, &config) == flotelle_status::success);
  CHECK(close(x.values[0], 1.0 / 11));
}
static void test_restart() {
  auto m = Mesh::cartesian(3, 2);
  Checkpoint c{m, Vector(m.cells.size() * 4, 1.25), 0.125, Vector(m.cells.size() * 4, 0.75), 0.05, 3};
  auto field = std::make_unique<Field<double>>("history", Location::cell, FieldRole::primary, m.cells.size(),
                                               2, 3, DataLayout::soa);
  for (Index level = 0; level < 3; ++level)
    for (Index cell = 0; cell < m.cells.size(); ++cell)
      for (Index component = 0; component < 2; ++component)
        field->value(cell, component, level) = static_cast<double>(100 * level + 10 * cell + component) / 7;
  c.fields.add(std::move(field));
#ifdef FLOTELLE_USE_HDF5
  c.mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  c.mesh.points[0].velocity[1] = 0.3;
  auto archive_path = std::filesystem::temp_directory_path() / "flotelle_portable.h5";
  save_checkpoint(archive_path.string(), c);
  auto portable = load_checkpoint(archive_path.string());
  std::filesystem::remove(archive_path);
  CHECK(portable.state == c.state && portable.previous_state == c.previous_state);
  CHECK(portable.time == c.time && portable.previous_dt == c.previous_dt && portable.steps == c.steps);
  CHECK(portable.mesh.points[0].velocity == c.mesh.points[0].velocity);
  CHECK(portable.mesh.faces.front().periodic_partner == c.mesh.faces.front().periodic_partner);
  CHECK(portable.fields.at("history").layout() == DataLayout::soa);
  for (Index level = 0; level < 3; ++level)
    CHECK(std::ranges::equal(portable.fields.at("history").values(level), c.fields.at("history").values(level)));
#endif
  auto path = std::filesystem::temp_directory_path() / "flotelle_test.chk";
  save_checkpoint(path.string(), c);
  auto loaded = load_checkpoint(path.string());
  std::filesystem::remove(path);
  CHECK(close(loaded.time, c.time));
  CHECK(loaded.mesh.cells.size() == c.mesh.cells.size());
  CHECK(loaded.state == c.state);
  CHECK(loaded.previous_state == c.previous_state);
  CHECK(close(loaded.previous_dt, c.previous_dt));
  CHECK(loaded.steps == c.steps);
  CHECK(loaded.fields.size() == 1);
  const auto &original_field = c.fields.at("history");
  const auto &loaded_field = loaded.fields.at("history");
  CHECK(loaded_field.layout() == DataLayout::soa);
  for (Index level = 0; level < 3; ++level)
    for (Index cell = 0; cell < m.cells.size(); ++cell)
      for (Index component = 0; component < 2; ++component)
        CHECK(loaded_field.value(cell, component, level) == original_field.value(cell, component, level));
}

static void test_transport() {
  auto mesh = Mesh::cartesian(8, 6);
  ScalarBoundary bc;
  bc.kind = ScalarBoundary::Kind::dirichlet;
  bc.spatial_value = [](Vec3 x, double) { return x[0] + 2 * x[1]; };
  std::map<std::string, ScalarBoundary> boundaries = {{"xmin", bc}, {"xmax", bc}, {"ymin", bc}, {"ymax", bc}};
  ScalarTransport transport(mesh, {}, 0.3, {}, boundaries);
  Vector u(mesh.cells.size()), r(u.size());
  for (Index c = 0; c < u.size(); ++c)
    u[c] = mesh.cells[c].center[0] + 2 * mesh.cells[c].center[1];
  transport.residual(u, 0, r);
  for (double value : r)
    CHECK(std::abs(value) < 1e-9);
  double t = 0;
  TimeIntegrator(IntegratorKind::backward_euler).step(transport, u, t, 0.05);
  for (Index c = 0; c < u.size(); ++c)
    CHECK(close(u[c], mesh.cells[c].center[0] + 2 * mesh.cells[c].center[1]));
  auto previous = u;
  TimeIntegrator(IntegratorKind::bdf2).step(transport, u, t, 0.05, &previous);
  CHECK(close(t, 0.1));
}
static void expect_error(const auto &operation);
static void test_reaction_network() {
  ReactionNetwork decay(3, {1, 1}, {{{1, 0}, {0, 1}, 2}});
  Vector initial{1, 0, 0.5, 0.5, 0.2, 0.8}, rate(initial.size());
  decay.residual(initial, 0, rate);
  for (Index cell = 0; cell < 3; ++cell)
    CHECK(close(rate[2 * cell] + rate[2 * cell + 1], 0));
  CHECK(close(decay.stable_step(initial, 0.5), 0.25));
  auto solve = [&](double dt) {
    Vector state = initial;
    double time = 0;
    for (Index step = 0; step < static_cast<Index>(std::round(1 / dt)); ++step)
      TimeIntegrator(IntegratorKind::ssp_rk3).step(decay, state, time, dt);
    CHECK(close(time, 1));
    for (Index cell = 0; cell < 3; ++cell)
      CHECK(close(state[2 * cell] + state[2 * cell + 1], 1, 1e-12));
    return std::abs(state[0] - std::exp(-2));
  };
  CHECK(solve(0.05) < solve(0.1) / 7);
  ReactionNetwork dimer(1, {1, 2}, {{{2, 0}, {0, 1}, 3}});
  Vector dimer_rate(2);
  dimer.residual(Vector{0.5, 0}, 0, dimer_rate);
  CHECK(close(dimer_rate[0], -1.5) && close(dimer_rate[1], 0.75));
  CHECK(close(dimer.stable_step(Vector{0.5, 0}, 0.5), 1.0 / 6));
  expect_error([&] { ReactionNetwork invalid(1, {1, 1}, {{{2, 0}, {0, 1}, 1}}); });
  expect_error([&] { decay.residual(Vector{1, -1, 0, 0, 0, 0}, 0, rate); });
  auto mesh = Mesh::cartesian(6, 4);
  PluginHost host;
  auto network = host.catalog().extension<ReactionModels>().create(
      "mass_action", mesh.cells.size(), {1, 1}, {{{1, 0}, {0, 1}, 2}});
  ReactiveTransport coupled(mesh, network, {}, {0.02, 0.03});
  Vector species_state(coupled.size()), species_rate(coupled.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    species_state[2 * cell] = 0.2 + 0.6 * mesh.cells[cell].center[0];
    species_state[2 * cell + 1] = 0.1;
  }
  auto total = [&](std::span<const double> values) {
    double mass = 0;
    for (Index cell = 0; cell < mesh.cells.size(); ++cell)
      mass += mesh.cells[cell].volume * (values[2 * cell] + values[2 * cell + 1]);
    return mass;
  };
  double initial_mass = total(species_state);
  coupled.residual(species_state, 0, species_rate);
  CHECK(std::abs(total(species_rate)) < 1e-12);
  double time = 0;
  for (Index step = 0; step < 20; ++step)
    TimeIntegrator(IntegratorKind::ssp_rk3).step(coupled, species_state, time, 0.005);
  CHECK(close(total(species_state), initial_mass, 1e-12));
  for (double value : species_state) CHECK(value >= 0);
}
static void test_gmsh() {
  auto path = std::filesystem::temp_directory_path() / "flotelle_test.msh";
  {
    std::ofstream o(path);
    o << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 "
         "0\n$EndNodes\n$Elements\n6\n1 1 2 7 0 1 2\n2 1 2 7 0 2 3\n3 1 2 7 0 3 4\n4 1 2 7 0 4 1\n5 2 2 1 0 "
         "1 2 3\n6 2 2 1 0 1 3 4\n$EndElements\n";
  }
  auto m = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  CHECK(m.cells.size() == 2);
  CHECK(m.faces.size() == 5);
  CHECK(close(m.cells[0].volume + m.cells[1].volume, 1));
  Index interior = 0;
  for (auto &f : m.faces)
    if (f.neighbor)
      ++interior;
    else
      CHECK(f.boundary == "7");
  CHECK(interior == 1);
}
static void test_gmsh_physical_names() {
  auto path = std::filesystem::temp_directory_path() / "flotelle_test_names.msh";
  {
    std::ofstream o(path);
    o << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n1 7 \"outer\"\n2 1 \"fluid\"\n"
         "$EndPhysicalNames\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n"
         "$Elements\n6\n1 1 2 7 0 1 2\n2 1 2 7 0 2 3\n3 1 2 7 0 3 4\n4 1 2 7 0 4 1\n5 2 2 1 0 1 2 3\n"
         "6 2 2 1 0 1 3 4\n$EndElements\n";
  }
  auto m = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  CHECK(m.cells.size() == 2);
  Index outer = 0;
  for (auto &f : m.faces)
    if (!f.neighbor) {
      CHECK(f.boundary == "outer");
      ++outer;
    }
  CHECK(outer == 4);
}
#ifdef FLOTELLE_USE_CGNS
static void test_cgns_mesh() {
  for (int dimension : {2, 3}) {
    auto mesh = dimension == 2 ? Mesh::cartesian(3, 2) : Mesh::cartesian_3d(2, 2, 2);
    auto path = std::filesystem::temp_directory_path() /
                (dimension == 2 ? "flotelle_2d.cgns" : "flotelle_3d.cgns");
    mesh.write_cgns(path.string());
    auto loaded = Mesh::from_cgns(path.string());
    std::filesystem::remove(path);
    CHECK(loaded.dimension == mesh.dimension);
    CHECK(loaded.points.size() == mesh.points.size());
    CHECK(loaded.cells.size() == mesh.cells.size());
    CHECK(loaded.faces.size() == mesh.faces.size());
    for (Index i = 0; i < mesh.cells.size(); ++i) {
      CHECK(loaded.cells[i].type == mesh.cells[i].type);
      CHECK(loaded.cells[i].vertices == mesh.cells[i].vertices);
      CHECK(close(loaded.cells[i].volume, mesh.cells[i].volume));
    }
    std::map<std::string, Index> before, after;
    for (const auto &face : mesh.faces)
      if (!face.neighbor) ++before[face.boundary];
    for (const auto &face : loaded.faces)
      if (!face.neighbor) ++after[face.boundary];
    CHECK(before == after);
  }
}
#endif
static void test_characteristic_boundary() {
  Euler physics;
  double gamma = physics.gas.gamma, sound = std::sqrt(gamma);
  auto fill = [](Vector &state, const Vector &value) {
    for (Index c = 0; c < state.size() / value.size(); ++c)
      std::copy(value.begin(), value.end(), state.begin() + static_cast<std::ptrdiff_t>(c * value.size()));
  };
  // A uniform stream is unchanged by far-field and characteristic boundaries.
  for (Index nz : {Index{1}, Index{2}}) {
    Mesh mesh = Mesh::cartesian(5, 4, nz);
    int d = mesh.dimension;
    for (auto [mach, x, y] :
         std::array<std::array<double, 3>, 3>{{{0.5, 1, 0}, {0.5, 0.6, 0.8}, {2, 0.6, 0.8}}}) {
      auto stream = physics.conservative(1, {x * mach * sound, y * mach * sound, 0}, 1, d);
      for (auto kind : {BoundaryKind::far_field, BoundaryKind::characteristic}) {
        BoundaryCondition bc;
        bc.kind = kind;
        bc.state = stream;
        std::map<std::string, BoundaryCondition> boundaries;
        for (const auto &face : mesh.faces)
          if (!face.neighbor)
            boundaries[face.boundary] = bc;
        FvmOptions options;
        options.reconstruction = Reconstruction::muscl;
        EulerFvm op(mesh, physics, options, boundaries);
        Vector state(mesh.cells.size() * stream.size()), residual(state.size());
        fill(state, stream);
        op.residual(state, 0, residual);
        for (double value : residual)
          CHECK(std::abs(value) < 1e-8);
        double time = 0;
        TimeIntegrator(IntegratorKind::ssp_rk3).step(op, state, time, 0.001);
        for (Index q = 0; q < stream.size(); ++q)
          CHECK(close(state[q], stream[q]));
      }
    }
  }
  // A subsonic boundary blends interior and free stream through the Riemann invariants.
  Mesh strip = Mesh::cartesian(2, 1);
  Vector interior = physics.conservative(1, {0.4 * sound, 0, 0}, 1, 2);
  Vector stream = physics.conservative(1, {0, 0, 0}, 1, 2);
  double boundary_sound = sound * (1 + 0.1 * (gamma - 1));
  double boundary_pressure = std::pow(boundary_sound / sound, 2 * gamma / (gamma - 1));
  auto expected = physics.conservative(gamma * boundary_pressure / (boundary_sound * boundary_sound),
                                       {0.2 * sound, 0, 0}, boundary_pressure, 2);
  auto uniform = numerical_flux(physics, FluxKind::rusanov, interior, interior, {1, 0, 0}, 2);
  auto blended = numerical_flux(physics, FluxKind::rusanov, interior, expected, {1, 0, 0}, 2);
  double separation = 0;
  for (Index q = 0; q < interior.size(); ++q)
    separation += std::abs(blended[q] - uniform[q]);
  CHECK(separation > 1e-3);
  BoundaryCondition far;
  far.kind = BoundaryKind::far_field;
  far.state = stream;
  for (bool inflow : {false, true}) {
    std::map<std::string, BoundaryCondition> boundaries{{inflow ? "xmin" : "xmax", far}};
    EulerFvm op(strip, physics, FvmOptions{}, boundaries);
    Vector state(strip.cells.size() * interior.size()), residual(state.size());
    fill(state, interior);
    op.residual(state, 0, residual);
    // The face flux uses the outward normal; the opposite face carries the uniform flux.
    auto face_flux = numerical_flux(physics, FluxKind::rusanov, interior, expected,
                                    inflow ? Vec3{-1, 0, 0} : Vec3{1, 0, 0}, 2);
    Index cell = inflow ? 0 : 1;
    for (Index q = 0; q < interior.size(); ++q)
      CHECK(close(residual[cell * interior.size() + q],
                  -2.0 * (face_flux[q] + (inflow ? uniform[q] : -uniform[q]))));
  }
  // A supersonic boundary passes the interior state through unchanged.
  Vector supersonic = physics.conservative(1, {2 * sound, 0, 0}, 1, 2);
  std::map<std::string, BoundaryCondition> outgoing{{"xmax", far}};
  EulerFvm op(strip, physics, FvmOptions{}, outgoing);
  Vector state(strip.cells.size() * interior.size()), residual(state.size());
  fill(state, supersonic);
  op.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-8);
  // Robin conditions have no Euler meaning and are rejected.
  bool rejected = false;
  try {
    BoundaryCondition robin;
    robin.kind = BoundaryKind::robin;
    EulerFvm invalid(strip, physics, FvmOptions{}, std::map<std::string, BoundaryCondition>{{"xmax", robin}});
    invalid.residual(state, 0, residual);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}
static void test_boundary_fluxes() {
  auto transport = std::make_shared<ConstantTransport>();
  transport->thermal_conductivity = 0.5;
  IdealGas gas;
  gas.gas_constant = 1;
  NavierStokes physics(gas, transport);
  for (int dimension : {2, 3}) {
    auto mesh = Mesh::cartesian(1, 1, 1, {}, {1, 1, 1}, dimension);
    auto interior = physics.conservative(2, {0.25, -0.5, 0.75}, 4, dimension);
    auto prescribed = physics.conservative(1, {-0.25, 0, 0}, 2, dimension);
    auto uniform = numerical_flux(physics, FluxKind::rusanov, interior, interior, {1, 0, 0}, dimension);
    auto check_face = [&](BoundaryKind kind, const Vector &expected) {
      BoundaryCondition boundary;
      boundary.kind = kind;
      boundary.state = prescribed;
      boundary.pressure = 3;
      boundary.temperature = 2.5;
      Vector residual(interior.size());
      EulerFvm(mesh, physics, {}, {{"xmax", boundary}}).residual(interior, 0, residual);
      auto flux = numerical_flux(physics, FluxKind::rusanov, interior, expected, {1, 0, 0}, dimension);
      for (Index component = 0; component < residual.size(); ++component)
        CHECK(close(residual[component], uniform[component] - flux[component]));
    };
    for (auto kind : {BoundaryKind::extrapolate, BoundaryKind::neumann, BoundaryKind::outlet})
      check_face(kind, interior);
    for (auto kind : {BoundaryKind::inlet, BoundaryKind::dirichlet})
      check_face(kind, prescribed);
    for (auto kind : {BoundaryKind::slip_wall, BoundaryKind::symmetry})
      check_face(kind, physics.conservative(2, {-0.25, -0.5, 0.75}, 4, dimension));
    check_face(BoundaryKind::pressure_outlet, physics.conservative(2, {0.25, -0.5, 0.75}, 3, dimension));
    check_face(BoundaryKind::adiabatic_wall, physics.conservative(2, {-0.25, 0.5, -0.75}, 4, dimension));
    check_face(BoundaryKind::isothermal_wall, physics.conservative(2, {-0.25, 0.5, -0.75}, 6, dimension));

    auto resting = physics.conservative(2, {}, 4, dimension);
    for (auto kind : {BoundaryKind::adiabatic_wall, BoundaryKind::isothermal_wall}) {
      BoundaryCondition wall;
      wall.kind = kind;
      wall.temperature = 2.5;
      FvmOptions options;
      Vector inviscid(resting.size()), viscous(resting.size());
      EulerFvm(mesh, physics, options, {{"xmax", wall}}).residual(resting, 0, inviscid);
      options.viscous = true;
      EulerFvm(mesh, physics, options, {{"xmax", wall}}).residual(resting, 0, viscous);
      CHECK(close(viscous.back() - inviscid.back(), kind == BoundaryKind::isothermal_wall ? 0.5 : 0));
    }
  }
}

static void test_kinematics() {
  Kinematics k;
  k.displacement_gradient[0][0] = 0.1;
  CHECK(close(k.jacobian(), 1.1));
  CHECK(close(k.small_strain()[0][0], 0.1));
  CHECK(close(k.green_lagrange_strain()[0][0], 0.105));
  k.velocity = {2, 3, 4};
  k.local_acceleration = {1, 2, 3};
  k.velocity_gradient[0][1] = 5;
  k.velocity_gradient[2][0] = -2;
  CHECK((k.acceleration() == Vec3{16, 2, -1}));
}

static void test_nonlinear() {
  struct Root final : NonlinearProblem {
    Index size() const override { return 1; }
    void residual(std::span<const double> x, std::span<double> r) const override { r[0] = x[0] * x[0] - 2; }
    void fixed_point(std::span<const double> x, std::span<double> y) const override {
      y[0] = 0.5 * (x[0] + 2 / x[0]);
    }
  } problem;
  Vector x = {1};
  auto n = newton(problem, x);
  CHECK(n.converged && close(x[0], std::sqrt(2.0)));
  x = {1};
  auto p = picard(problem, x);
  CHECK(p.converged && close(x[0], std::sqrt(2.0)));
  for (auto solve : {newton, picard}) {
    x = {1};
    NonlinearOptions options;
    options.max_iterations = 1;
    options.tolerance = 0.3;
    Index calls = 0;
    options.monitor = [&](Index iteration, double residual) {
      CHECK(iteration == ++calls && close(residual, 0.25, 1e-6));
    };
    CHECK(solve(problem, x, options).converged && calls == 1);
  }
}
static void test_matrix_free_preconditioning() {
  struct Diagonal final : LinearOperator {
    Index size() const override { return 32; }
    void apply(std::span<const double> x, std::span<double> y) const override {
      for (Index i = 0; i < size(); ++i)
        y[i] = (i % 2 ? 3 : 1) * x[i];
    }
  } op;
  PluginHost host;
  auto &catalog = host.catalog();
  auto system = capability(Capability::serial) | capability(Capability::matrix_free);
  CHECK(linear_compatibility_issue(catalog, {system}, "gmres", "richardson").empty());
  auto pre = catalog.preconditioners().create_configured("richardson", {{"richardson_damping", "0.5"}},
                                                         op, make_preconditioner_configuration());
  auto solver = catalog.linear_solvers().create("gmres");
  Vector rhs(op.size(), 1), solution(op.size());
  auto info = solver->solve(op, rhs, solution, *pre, 1e-12, 1);
  CHECK(info.converged && info.iterations == 1);
  for (Index i = 0; i < op.size(); ++i)
    CHECK(close(solution[i], i % 2 ? 1. / 3 : 1., 1e-12));
  for (auto bad : {"0", "nan", "-1", "1x"})
    expect_error([&] {
      catalog.preconditioners().create_configured("richardson", {{"richardson_damping", bad}}, op,
                                                  make_preconditioner_configuration());
    });
  bool constructed = false;
  catalog.preconditioners().add("requires_matrix", [&](const LinearOperator &, const Configuration &) {
    constructed = true;
    return std::make_unique<IdentityPreconditioner>();
  }, {capability(Capability::serial), capability(Capability::assembled)});
  expect_error([&] {
    catalog.nonlinear_solvers().create_configured("newton", {{"preconditioner", "requires_matrix"}});
  });
  CHECK(!constructed);
}

static void test_multigrid() {
  auto fine = std::make_shared<SparseMatrix>();
  fine->n = 4;
  fine->offsets = {0, 2, 5, 8, 10};
  fine->columns = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3};
  fine->entries = {2, -1, -1, 2, -1, -1, 2, -1, -1, 2};
  auto coarse = std::make_shared<SparseMatrix>();
  coarse->n = 2;
  coarse->offsets = {0, 2, 4};
  coarse->columns = {0, 1, 0, 1};
  coarse->entries = {1, -0.5, -0.5, 1};
  GridTransfer transfer;
  transfer.restriction = {2, 4, {0, 2, 4}, {0, 1, 2, 3}, {0.5, 0.5, 0.5, 0.5}};
  transfer.prolongation = {4, 2, {0, 1, 2, 3, 4}, {0, 0, 1, 1}, {1, 1, 1, 1}};
  Multigrid multigrid({fine, coarse}, {transfer});
  Vector b = {1, 0, 0, 1}, x(4);
  auto info = gmres(*fine, b, x, multigrid, 1e-10, 20);
  CHECK(info.converged);
  Vector product(4);
  fine->apply(x, product);
  for (Index i = 0; i < 4; ++i)
    CHECK(close(product[i], b[i]));
  AdditiveSchwarz schwarz(*fine, {{0, 1, 2}, {1, 2, 3}});
  std::fill(x.begin(), x.end(), 0);
  auto schwarz_info = gmres(*fine, b, x, schwarz, 1e-10, 20);
  CHECK(schwarz_info.converged);
  fine->apply(x, product);
  for (Index i = 0; i < 4; ++i)
    CHECK(close(product[i], b[i]));

  auto poisson = [](Index nx, Index ny, Index nz) {
    SparseMatrix matrix;
    matrix.n = nx * ny * nz;
    matrix.offsets.push_back(0);
    for (Index k = 0; k < nz; ++k)
      for (Index j = 0; j < ny; ++j)
        for (Index i = 0; i < nx; ++i) {
          std::map<Index, double> row;
          Index cell = (k * ny + j) * nx + i;
          row[cell] = nz == 1 ? 4 : 6;
          if (i > 0)
            row[cell - 1] = -1;
          if (i + 1 < nx)
            row[cell + 1] = -1;
          if (j > 0)
            row[cell - nx] = -1;
          if (j + 1 < ny)
            row[cell + nx] = -1;
          if (nz > 1) {
            if (k > 0)
              row[cell - nx * ny] = -1;
            if (k + 1 < nz)
              row[cell + nx * ny] = -1;
          }
          for (const auto &[column, value] : row) {
            matrix.columns.push_back(column);
            matrix.entries.push_back(value);
          }
          matrix.offsets.push_back(matrix.entries.size());
        }
    matrix.validate();
    return matrix;
  };
  for (auto dimensions : {std::array<Index, 3>{8, 8, 1}, std::array<Index, 3>{4, 4, 4}}) {
    auto matrix = poisson(dimensions[0], dimensions[1], dimensions[2]);
    auto hierarchy = make_cartesian_multigrid(matrix, dimensions[0], dimensions[1], dimensions[2]);
    Vector rhs(matrix.n, 1), solution(matrix.n, 0), result(matrix.n);
    auto convergence = gmres(matrix, rhs, solution, hierarchy, 1e-10, 100);
    CHECK(convergence.converged);
    matrix.apply(solution, result);
    for (Index i = 0; i < result.size(); ++i)
      CHECK(close(result[i], rhs[i], 1e-8));
  }
  {
    auto laplace = poisson(17, 13, 1);
    SparseMatrix coupled;
    coupled.n = 2 * laplace.n;
    coupled.offsets = {0};
    Vector exact(coupled.n), rhs(coupled.n), solution(coupled.n), result(coupled.n);
    for (Index i = 0; i < coupled.n; ++i) {
      exact[i] = std::sin(0.13 * static_cast<double>(i));
      Index node = i / 2;
      std::map<Index, double> row;
      for (Index p = laplace.offsets[node]; p < laplace.offsets[node + 1]; ++p)
        row[2 * laplace.columns[p] + i % 2] = laplace.entries[p];
      row[i ^ 1] = i % 2 ? -0.4 : 0.8;
      for (auto [column, value] : row) {
        coupled.columns.push_back(column);
        coupled.entries.push_back(value);
      }
      coupled.offsets.push_back(coupled.entries.size());
    }
    coupled.apply(exact, rhs);
    PluginHost host;
    auto options = make_preconditioner_configuration();
    options.set("block_size", std::int64_t{2});
    const auto &registry = host.catalog().preconditioners();
    CHECK(registry.metadata("amg").provides & capability(Capability::block));
    auto amg = registry.create("amg", coupled, options);
    CHECK(dynamic_cast<const Multigrid &>(*amg).levels() >= 3);
    auto solved = gmres(coupled, rhs, solution, *amg, 1e-11, 30);
    CHECK(solved.converged);
    coupled.apply(solution, result);
    for (Index i = 0; i < coupled.n; ++i) {
      CHECK(close(solution[i], exact[i], 1e-9));
      CHECK(close(result[i], rhs[i], 1e-9));
    }
    expect_error([&] { make_algebraic_multigrid(coupled, {.block_size = 0}); });
    expect_error([&] { make_algebraic_multigrid(coupled, {.block_size = 3}); });
  }
  for (auto matrix : {poisson(17, 13, 1), poisson(7, 5, 5)}) {
    std::vector<std::map<Index, double>> shuffled(matrix.n);
    auto permute = [&](Index index) { return (index * 23 + 7) % matrix.n; };
    for (Index row = 0; row < matrix.n; ++row)
      for (Index entry = matrix.offsets[row]; entry < matrix.offsets[row + 1]; ++entry)
        shuffled[permute(row)][permute(matrix.columns[entry])] = matrix.entries[entry];
    matrix.offsets = {0};
    matrix.entries.clear();
    matrix.columns.clear();
    for (const auto &row : shuffled) {
      for (const auto &[column, value] : row) {
        matrix.columns.push_back(column);
        matrix.entries.push_back(value);
      }
      matrix.offsets.push_back(matrix.entries.size());
    }
    auto hierarchy = make_algebraic_multigrid(matrix, {.coarse_size = 8});
    CHECK(hierarchy.levels() >= 3);
    Runtime runtime;
    auto partition = partition_sparse_matrix(matrix, std::vector<Index>(matrix.n), 0, 1);
    DistributedAmg distributed(partition, runtime, {.coarse_size = 8});
    CHECK(distributed.levels() >= 3);
    DistributedVector load(partition), iterate(partition);
    std::ranges::fill(load.values(), 1);
    CHECK(distributed_cg(partition, runtime, load, iterate, distributed, 1e-10, 100).converged);
    Vector rhs(matrix.n), solution(matrix.n), result(matrix.n);
    for (Index row = 0; row < matrix.n; ++row)
      rhs[row] = 1 + std::sin(static_cast<double>(row));
    auto plain = gmres(matrix, rhs, solution, IdentityPreconditioner{}, 1e-10, 200);
    std::fill(solution.begin(), solution.end(), 0);
    auto solved = gmres(matrix, rhs, solution, hierarchy, 1e-10, 100);
    CHECK(plain.converged && solved.converged && solved.iterations < plain.iterations);
    matrix.apply(solution, result);
    for (Index row = 0; row < matrix.n; ++row)
      CHECK(close(result[row], rhs[row], 1e-8));
  }
  SparseMatrix diagonal;
  diagonal.n = 3;
  diagonal.offsets = {0, 1, 2, 3};
  diagonal.columns = {0, 1, 2};
  diagonal.entries = {1, 2, 3};
  CHECK(make_algebraic_multigrid(diagonal, {.coarse_size = 1}).levels() == 1);
  CHECK(make_algebraic_multigrid(*fine, {.max_levels = 1, .coarse_size = 1}).levels() == 1);
  bool rejected = false;
  try {
    make_algebraic_multigrid(*fine, {.strength = 1.1});
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}

static void test_couette() {
  auto mesh = Mesh::cartesian(5, 6);
  NavierStokes physics;
  BoundaryCondition bottom, top;
  bottom.kind = BoundaryKind::no_slip_wall;
  top.kind = BoundaryKind::no_slip_wall;
  top.wall_velocity = {1, 0, 0};
  FvmOptions options;
  options.viscous = true;
  options.flux = FluxKind::hllc;
  EulerFvm op(mesh, physics, options, {{"ymin", bottom}, {"ymax", top}});
  Vector state(op.size()), residual(state.size());
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    auto u = physics.conservative(1, {mesh.cells[c].center[1], 0, 0}, 1, 2);
    std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(c * u.size()));
  }
  op.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-7);

  auto transport = std::make_shared<ConstantTransport>();
  transport->dynamic_viscosity = 0.125;
  transport->thermal_conductivity = 0.4;
  NavierStokes constant_physics({}, transport);
  EulerFvm constant_op(mesh, constant_physics, options, {{"ymin", bottom}, {"ymax", top}});
  auto upper = wall_force(constant_op, state, 0, "ymax", {0.5, 0, 0});
  auto lower = wall_force(constant_op, state, 0, "ymin");
  CHECK(close(upper.force[0], -0.125) && close(upper.force[1], 1));
  CHECK(close(upper.moment[2], 0.125));
  CHECK(close(norm(upper.force + lower.force), 0));
  CHECK(close(transport->conductivity(300, 1), 0.4));
  auto skew = Mesh::cartesian(5, 6);
  for (auto &point : skew.points) {
    point.current[0] += 0.25 * point.current[1];
    point.reference = point.current;
  }
  skew.rebuild_geometry();
  EulerFvm skew_operator(skew, physics, options, {{"ymin", bottom}, {"ymax", top}});
  state.assign(skew_operator.size(), 0);
  residual.assign(state.size(), 0);
  for (Index c = 0; c < skew.cells.size(); ++c) {
    auto u = physics.conservative(1, {skew.cells[c].center[1], 0, 0}, 1, 2);
    std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(c * u.size()));
  }
  skew_operator.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-6);
}

static double manufactured_navier_stokes_error(Index n, int dimension) {
  struct ConstantTransport final : TransportModel {
    double viscosity(double) const override { return 0.01; }
    double conductivity(double, double) const override { return 0; }
  };
  struct Manufactured final : NavierStokes {
    Manufactured() : NavierStokes({}, std::make_shared<ConstantTransport>()) {}
    void source(std::span<const double>, Vec3 position, double, int dimension,
                std::span<double> result) const override {
      std::fill(result.begin(), result.end(), 0);
      double sine = std::sin(std::numbers::pi * position[1]);
      double cosine = std::cos(std::numbers::pi * position[1]);
      result[1] = 0.01 * std::numbers::pi * std::numbers::pi * sine;
      result[static_cast<Index>(dimension + 1)] =
          0.01 * std::numbers::pi * std::numbers::pi * (sine * sine - cosine * cosine);
    }
  } physics;
  Mesh mesh = dimension == 2 ? Mesh::cartesian(n, n) : Mesh::cartesian_3d(n, n, n);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  BoundaryCondition periodic, wall;
  periodic.kind = BoundaryKind::periodic;
  wall.kind = BoundaryKind::no_slip_wall;
  std::map<std::string, BoundaryCondition> boundaries = {
      {"xmin", periodic}, {"xmax", periodic}, {"ymin", wall}, {"ymax", wall}};
  if (dimension == 3) {
    mesh.pair_periodic("zmin", "zmax", {0, 0, 1});
    boundaries.emplace("zmin", periodic);
    boundaries.emplace("zmax", periodic);
  }
  FvmOptions options;
  options.flux = FluxKind::hllc;
  options.viscous = true;
  EulerFvm op(mesh, physics, options, boundaries);
  Vector state(op.size()), residual(op.size());
  Index variables = op.variables();
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double velocity = std::sin(std::numbers::pi * mesh.cells[c].center[1]);
    auto value = physics.conservative(1, {velocity, 0, 0}, 1, dimension);
    std::copy(value.begin(), value.end(), state.begin() + static_cast<std::ptrdiff_t>(c * variables));
  }
  op.residual(state, 0, residual);
  double error = 0;
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double momentum = residual[c * variables + 1];
    double energy = residual[c * variables + static_cast<Index>(dimension + 1)];
    error += (momentum * momentum + energy * energy) * mesh.cells[c].volume;
  }
  return std::sqrt(error);
}
static void test_manufactured_navier_stokes() {
  double two_coarse = manufactured_navier_stokes_error(8, 2);
  double two_fine = manufactured_navier_stokes_error(16, 2);
  CHECK(two_fine < two_coarse / 3);
  double three_coarse = manufactured_navier_stokes_error(4, 3);
  double three_fine = manufactured_navier_stokes_error(8, 3);
  CHECK(three_fine < three_coarse / 3);
}

static double poiseuille_momentum_error(Index n, int dimension) {
  struct ConstantTransport final : TransportModel {
    double viscosity(double) const override { return 0.01; }
    double conductivity(double, double) const override { return 0; }
  };
  struct Poiseuille final : NavierStokes {
    Poiseuille() : NavierStokes({}, std::make_shared<ConstantTransport>()) {}
    void source(std::span<const double>, Vec3 position, double, int dimension,
                std::span<double> result) const override {
      std::fill(result.begin(), result.end(), 0);
      double y = position[1];
      result[1] = 0.02;
      result[static_cast<Index>(dimension + 1)] = -0.01 * ((1 - 2 * y) * (1 - 2 * y) - 2 * y * (1 - y));
    }
  } physics;
  Mesh mesh = dimension == 2 ? Mesh::cartesian(n, n) : Mesh::cartesian_3d(n, n, n);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  BoundaryCondition periodic, wall;
  periodic.kind = BoundaryKind::periodic;
  wall.kind = BoundaryKind::no_slip_wall;
  std::map<std::string, BoundaryCondition> boundaries = {
      {"xmin", periodic}, {"xmax", periodic}, {"ymin", wall}, {"ymax", wall}};
  if (dimension == 3) {
    mesh.pair_periodic("zmin", "zmax", {0, 0, 1});
    boundaries.emplace("zmin", periodic);
    boundaries.emplace("zmax", periodic);
  }
  FvmOptions options;
  options.flux = FluxKind::hllc;
  options.viscous = true;
  EulerFvm op(mesh, physics, options, boundaries);
  Vector state(op.size()), residual(op.size());
  Index variables = op.variables();
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double y = mesh.cells[c].center[1];
    auto value = physics.conservative(1, {y * (1 - y), 0, 0}, 1, dimension);
    std::copy(value.begin(), value.end(), state.begin() + static_cast<std::ptrdiff_t>(c * variables));
  }
  op.residual(state, 0, residual);
  double error = 0;
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double momentum = residual[c * variables + 1];
    error += momentum * momentum * mesh.cells[c].volume;
  }
  return std::sqrt(error);
}
static void test_poiseuille() {
  double coarse = poiseuille_momentum_error(8, 2);
  double fine = poiseuille_momentum_error(16, 2);
  CHECK(coarse < 1e-12 && fine < 1e-12);
  double coarse_3d = poiseuille_momentum_error(4, 3);
  double fine_3d = poiseuille_momentum_error(8, 3);
  CHECK(coarse_3d < 1e-12 && fine_3d < 1e-12);
}

static void test_field_and_config() {
  FieldRegistry fields;
  fields.add(std::make_unique<Field<double>>("primary", Location::cell, FieldRole::primary, 3, 2, 2,
                                             DataLayout::soa));
  fields.add(std::make_unique<Field<double>>("derived", Location::cell, FieldRole::derived, 3, 1));
  auto &primary = fields.at("primary");
  primary.value(1, 0) = 2;
  primary.value(1, 1) = 3;
  auto view = primary.view();
  CHECK(close(view(1, 0), 2));
  view.slice(1)[1] = 3.5;
  CHECK(close(primary.value(1, 1), 3.5));
  view.slice(1)[1] = 3;
  const Field<double> &read_only = primary;
  CHECK(close(read_only.view().slice(1)[1], 3));
  primary.touch();
  int evaluations = 0;
  DerivedFieldCache cache;
  cache.register_field("derived", {"primary"}, [&](FieldRegistry &registry) {
    ++evaluations;
    for (Index c = 0; c < 3; ++c)
      registry.at("derived").value(c, 0) =
          registry.at("primary").value(c, 0) + registry.at("primary").value(c, 1);
  });
  CHECK(close(cache.get(fields, "derived").value(1, 0), 5));
  cache.get(fields, "derived");
  CHECK(evaluations == 1);
  primary.value(1, 0) = 4;
  primary.touch();
  CHECK(close(cache.get(fields, "derived").value(1, 0), 7));
  CHECK(evaluations == 2);
  fields.add(std::make_unique<Field<double>>("secondary", Location::cell, FieldRole::derived, 3, 1));
  cache.register_field("secondary", {"derived"}, [](FieldRegistry &registry) {
    for (Index c = 0; c < 3; ++c)
      registry.at("secondary").value(c, 0) = 2 * registry.at("derived").value(c, 0);
  });
  CHECK(close(cache.get(fields, "secondary").value(1, 0), 14));
  primary.value(1, 0) = 6;
  primary.touch();
  CHECK(close(cache.get(fields, "secondary").value(1, 0), 18));
  fields.add(std::make_unique<Field<double>>("cycle_a", Location::cell, FieldRole::derived, 1, 1));
  fields.add(std::make_unique<Field<double>>("cycle_b", Location::cell, FieldRole::derived, 1, 1));
  cache.register_field("cycle_a", {"cycle_b"}, [](FieldRegistry &) {});
  cache.register_field("cycle_b", {"cycle_a"}, [](FieldRegistry &) {});
  bool dependency_cycle_rejected = false;
  try {
    cache.get(fields, "cycle_a");
  } catch (const Error &) {
    dependency_cycle_rejected = true;
  }
  CHECK(dependency_cycle_rejected);
  primary.advance();
  CHECK(close(primary.value(1, 0, 1), 6));
  DofMap dof;
  dof.entities = 3;
  dof.components = 2;
  dof.ordering = {5, 4, 3, 2, 1, 0};
  dof.validate();
  CHECK(dof.index(1, 0) == 3);
  dof.masters.resize(dof.size());
  dof.masters[2] = 1;
  dof.masters[1] = 0;
  dof.fixed_values.resize(dof.size());
  dof.fixed_values[3] = 2.5;
  dof.validate();
  CHECK(dof.index(1, 0) == 5);
  CHECK(close(*dof.fixed_value(1, 1), 2.5));
  dof.masters[0] = 2;
  bool cycle_rejected = false;
  try {
    dof.validate();
  } catch (const Error &) {
    cycle_rejected = true;
  }
  CHECK(cycle_rejected);
  Configuration config;
  config.define("cfl", 0.5,
                [](const ConfigValue &v) { return std::get<double>(v) > 0 && std::get<double>(v) < 1; });
  config.set("cfl", 0.25);
  CHECK(close(config.get<double>("cfl"), 0.25));
  bool rejected = false;
  try {
    config.set("cfl", 2.0);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}
static void test_geometric_conservation() {
  for (int d : {2, 3}) {
    auto start = Mesh::cartesian(4, 3, d == 2 ? 1 : 3);
    double dt = 0.21;
    for (auto &p : start.points) {
      auto [x, y, z] = p.current;
      p.current = {x + 0.06 * y * (x + z), y + 0.11 * x * (1 - y + z), z + 0.07 * x * y * (d == 3)};
      p.velocity = {0.2 * x * y + z, 0.4 * y * z - 0.1 * x * x, d == 3 ? 0.5 * x * y + 0.3 * z : 0};
    }
    start.rebuild_geometry();
    auto mid = start, end = start;
    for (auto &p : mid.points)
      p.current = p.current + (dt / 2) * p.velocity;
    for (auto &p : end.points)
      p.current = p.current + dt * p.velocity;
    mid.rebuild_geometry();
    end.rebuild_geometry();
    Euler gas;
    EulerFvm op(mid, gas);
    auto u = gas.conservative(1.2, {0.2, -0.3, 0.15}, 1, d);
    Vector state, rate(op.size());
    for (Index i = 0; i < mid.cells.size(); ++i)
      state.insert(state.end(), u.begin(), u.end());
    op.residual(state, 0, rate);
    CHECK(magnitude(rate) < 1e-11);
    std::vector<Vec3> force(mid.faces.size());
    op.conservative_rate(state, 0, rate, force, dt);
    for (Index i = 0; i < mid.cells.size(); ++i) {
      double swept = 0;
      for (Index j : mid.cells[i].faces) {
        const auto &f = mid.faces[j];
        swept += (f.owner == i ? 1 : -1) * dt * mesh_flux(mid, f, dt);
      }
      CHECK(close(start.cells[i].volume + swept, end.cells[i].volume, 1e-14));
      for (Index k = 0; k < u.size(); ++k)
        CHECK(close((start.cells[i].volume * u[k] + dt * rate[i * u.size() + k]) / end.cells[i].volume, u[k],
                    1e-12));
    }
  }
}

static void test_mesh_motion() {
  auto m = Mesh::cartesian(2, 2, 2);
  double before = m.cells[0].volume;
  for (auto &point : m.points)
    point.current[0] *= 2;
  m.rebuild_geometry();
  CHECK(close(m.cells[0].volume, 2 * before));
}
static void test_reference_mapping() {
  for (int dimension : {2, 3}) {
    Mesh mesh = dimension == 2 ? Mesh::cartesian(2, 3) : Mesh::cartesian_3d(2, 3, 2);
    for (auto &point : mesh.points) {
      Vec3 x = point.reference;
      point.current = {2 * x[0] + 0.3 * x[1], 3 * x[1], dimension == 3 ? 4 * x[2] : 0};
    }
    mesh.rebuild_geometry();
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      Vec3 local{0.3, 0.4, 0.5};
      Vec3 x = map_cell_coordinate(mesh, cell, local, CoordinateFrame::reference);
      Vec3 current = map_cell_coordinate(mesh, cell, local, CoordinateFrame::current);
      CHECK(close(current[0], 2 * x[0] + 0.3 * x[1]));
      CHECK(close(current[1], 3 * x[1]));
      auto gradient = cell_deformation_gradient(mesh, cell, local);
      CHECK(close(gradient[0][0], 2));
      CHECK(close(gradient[0][1], 0.3));
      CHECK(close(gradient[1][1], 3));
      CHECK(close(gradient[2][2], dimension == 3 ? 4 : 1));
      CHECK(close(determinant(gradient), dimension == 3 ? 24 : 6));
    }
  }
}

static double manufactured_diffusion_error(Index n) {
  auto mesh = Mesh::cartesian(n, n);
  double pi = std::numbers::pi;
  auto exact = [pi](Vec3 x) { return std::sin(pi * x[0]) * std::sin(pi * x[1]); };
  ScalarBoundary wall;
  wall.kind = ScalarBoundary::Kind::dirichlet;
  wall.value = 0;
  ScalarTransport op(mesh, {}, 1, [&](Vec3 x, double) { return 2 * pi * pi * exact(x); },
                     {{"xmin", wall}, {"xmax", wall}, {"ymin", wall}, {"ymax", wall}});
  Vector state(mesh.cells.size()), r(state.size());
  for (Index c = 0; c < state.size(); ++c)
    state[c] = exact(mesh.cells[c].center);
  op.residual(state, 0, r);
  double error = 0;
  for (Index c = 0; c < r.size(); ++c)
    error += r[c] * r[c] * mesh.cells[c].volume;
  return std::sqrt(error);
}
static double advection_error(Index n) {
  auto mesh = Mesh::cartesian(n, 1);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  ScalarBoundary periodic;
  periodic.kind = ScalarBoundary::Kind::periodic;
  ScalarTransport op(mesh, [](Vec3, double) { return Vec3{1, 0, 0}; }, 0, {},
                     {{"xmin", periodic}, {"xmax", periodic}});
  Vector state(mesh.cells.size());
  for (Index c = 0; c < mesh.cells.size(); ++c)
    state[c] = 1 + 0.2 * std::sin(2 * std::numbers::pi * mesh.cells[c].center[0]);
  double time = 0, end = 0.1;
  TimeIntegrator integrator(IntegratorKind::ssp_rk3);
  while (time < end - 1e-12)
    integrator.step(op, state, time, std::min(0.4 / static_cast<double>(n), end - time));
  double squared = 0;
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double exact = 1 + 0.2 * std::sin(2 * std::numbers::pi * (mesh.cells[c].center[0] - end));
    double delta = state[c] - exact;
    squared += delta * delta * mesh.cells[c].volume;
  }
  return std::sqrt(squared);
}
static double dg_wave_error(Index resolution, int dimension) {
  auto mesh = Mesh::cartesian(resolution, resolution, dimension == 3 ? resolution : 1);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  mesh.pair_periodic("ymin", "ymax", {0, 1, 0});
  if (dimension == 3)
    mesh.pair_periodic("zmin", "zmax", {0, 0, 1});
  ScalarBoundary periodic;
  periodic.kind = ScalarBoundary::Kind::periodic;
  Vec3 velocity{1, -0.5, dimension == 3 ? 0.25 : 0};
  ScalarAdvectionDg transport(mesh, velocity, {{"xmin", periodic}, {"xmax", periodic}, {"ymin", periodic},
                                               {"ymax", periodic}, {"zmin", periodic}, {"zmax", periodic}});
  auto wave = [](Vec3 position) {
    return 1 + 0.2 * std::sin(2 * std::numbers::pi * (position[0] - position[1] + position[2]));
  };
  auto state = transport.project(wave);
  auto mass = [&] {
    double total = 0;
    for (Index cell = 0; cell < mesh.cells.size(); ++cell)
      total += mesh.cells[cell].volume * state[cell * transport.modes()];
    return total;
  };
  CHECK(close(mass(), 1, 1e-12));
  double time = 0, end = 0.15;
  TimeIntegrator integrator(IntegratorKind::ssp_rk3);
  double step = transport.stable_step(state, 0.6);
  while (time < end - 1e-12)
    integrator.step(transport, state, time, std::min(step, end - time));
  CHECK(close(mass(), 1, 1e-12));
  double squared = 0;
  GaussQuadrature rule;
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    Index offset = cell * transport.modes();
    squared += integrate_cell(mesh, cell, rule, 5, [&](Vec3 position) {
      double value = state[offset];
      for (Index axis = 0; axis < transport.modes() - 1; ++axis)
        value += 2 * resolution * (position[axis] - mesh.cells[cell].center[axis]) *
                 state[offset + axis + 1];
      double difference = value - wave(position - time * velocity);
      return difference * difference;
    });
  }
  return std::sqrt(squared);
}

static double dg_heat_error(Index resolution, int dimension) {
  auto mesh = Mesh::cartesian(resolution, 2, dimension == 2 ? 1 : 2);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  ScalarBoundary periodic{ScalarBoundary::Kind::periodic};
  ScalarAdvectionDg heat(mesh, {}, {{"xmin", periodic}, {"xmax", periodic}}, 0.1);
  double wave = 2 * std::numbers::pi;
  auto state = heat.project([&](Vec3 point) { return 1 + std::cos(wave * point[0]); });
  double time = 0, end = 0.02, step = heat.stable_step(state, 0.9);
  while (time < end - 1e-14)
    TimeIntegrator(IntegratorKind::ssp_rk3).step(heat, state, time, std::min(step, end - time));
  double squared = 0, mass = 0;
  GaussQuadrature rule;
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    Index offset = cell * heat.modes();
    mass += mesh.cells[cell].volume * state[offset];
    squared += integrate_cell(mesh, cell, rule, 5, [&](Vec3 point) {
      auto delta = point - mesh.cells[cell].center;
      double value = state[offset] + 2 * resolution * delta[0] * state[offset + 1] + 4 * delta[1] * state[offset + 2];
      if (dimension == 3)
        value += 4 * delta[2] * state[offset + 3];
      double error = value - 1 - std::exp(-0.1 * wave * wave * time) * std::cos(wave * point[0]);
      return error * error;
    });
  }
  CHECK(close(mass, 1, 1e-12));
  return std::sqrt(squared);
}

static void test_dg_diffusion() {
  for (int dimension : {2, 3}) {
    double coarse = dg_heat_error(8, dimension), fine = dg_heat_error(16, dimension);
    CHECK(fine < coarse / 3.4);
    auto mesh = Mesh::cartesian(6, 4, dimension == 2 ? 1 : 3);
    auto linear = [](Vec3 point) { return 1 + dot(point, {2, -1, 3}); };
    ScalarBoundary wall{ScalarBoundary::Kind::dirichlet};
    wall.spatial_value = [&](Vec3 point, double) { return linear(point); };
    std::map<std::string, ScalarBoundary> boundaries;
    for (const auto &face : mesh.faces)
      if (!face.neighbor)
        boundaries.emplace(face.boundary, wall);
    ScalarAdvectionDg heat(mesh, {}, boundaries, 0.3);
    auto state = heat.project(linear);
    Vector rate(heat.size());
    heat.residual(state, 0, rate);
    CHECK(magnitude(rate) < 1e-9);
    std::map<std::string, ScalarBoundary> robin_boundaries;
    for (const auto &face : mesh.faces) {
      if (face.neighbor) continue;
      ScalarBoundary robin{ScalarBoundary::Kind::robin};
      robin.robin_alpha = 1.2;
      robin.robin_beta = face.boundary == "xmin" ? 0 : 0.7;
      Vec3 normal = face.normal;
      double alpha = robin.robin_alpha, beta = robin.robin_beta;
      robin.spatial_value = [=](Vec3 point, double) {
        return alpha * linear(point) + beta * dot(Vec3{2, -1, 3}, normal);
      };
      robin_boundaries[face.boundary] = robin;
    }
    ScalarAdvectionDg robin_heat(mesh, {}, robin_boundaries, 0.3);
    robin_heat.residual(state, 0, rate);
    CHECK(magnitude(rate) < 1e-9);
    mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
    ScalarBoundary periodic{ScalarBoundary::Kind::periodic};
    boundaries = {{"xmin", periodic}, {"xmax", periodic}};
    ScalarAdvectionDg insulated(mesh, {}, boundaries, 0.3);
    for (Index entry = 0; entry < state.size(); ++entry)
      state[entry] = std::sin(0.73 * entry);
    insulated.residual(state, 0, rate);
    double energy = 0, mass = 0;
    for (Index entry = 0; entry < state.size(); ++entry) {
      bool mean = entry % heat.modes() == 0;
      energy += state[entry] * rate[entry] * (mean ? 1 : 1.0 / 3);
      if (mean)
        mass += rate[entry];
    }
    CHECK(energy < 0 && std::abs(mass) < 1e-10);
    ScalarAdvectionDg transport(mesh, {1, 0, 0}, boundaries);
    for (Index cell = 0; cell < mesh.cells.size(); ++cell)
      state[cell * heat.modes()] = mesh.cells[cell].center[0] < 0.5 ? 1 : 0;
    auto initial = transport.means(state);
    transport.limit(state);
    CHECK(transport.means(state) == initial);
    ScalarAdvectionDg hooked(mesh, {1, 0, 0}, boundaries);
    hooked.enable_stage_limiter();
    Vector hook_state = state, legacy_state = state;
    double hook_time = 0, legacy_time = 0;
    TimeIntegrator(IntegratorKind::ssp_rk3).step(hooked, hook_state, hook_time, 0.01);
    transport.limited_ssp_rk3(legacy_state, legacy_time, 0.01);
    CHECK(close(hook_time, legacy_time));
    for (Index entry = 0; entry < state.size(); ++entry)
      CHECK(close(hook_state[entry], legacy_state[entry], 1e-12));
    double time = 0;
    for (Index step = 0; step < 20; ++step)
      transport.limited_ssp_rk3(state, time, 0.01);
    auto means = transport.means(state);
    CHECK(close(std::accumulate(means.begin(), means.end(), 0.0), means.size() * 0.5));
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      double excursion = 0;
      for (Index mode = 1; mode < heat.modes(); ++mode)
        excursion += std::abs(state[cell * heat.modes() + mode]);
      CHECK(means[cell] - excursion >= -1e-12 && means[cell] + excursion <= 1 + 1e-12);
    }
  }
}

static void test_scalar_dg() {
  for (int dimension : {2, 3}) {
    auto mesh = Mesh::cartesian(4, 3, dimension == 3 ? 2 : 1);
    for (auto &point : mesh.points)
      point.current[0] *= point.current[0];
    mesh.rebuild_geometry();
    Vec3 velocity{-1, 0.5, dimension == 3 ? -0.25 : 0};
    Vec3 gradient{2, -3, 4};
    ScalarBoundary inflow;
    inflow.kind = ScalarBoundary::Kind::dirichlet;
    inflow.spatial_value = [&](Vec3 position, double time) { return dot(gradient, position - time * velocity); };
    ScalarAdvectionDg transport(mesh, velocity, {{"xmax", inflow}, {"ymin", inflow}, {"zmax", inflow}});
    CHECK(transport.modes() == static_cast<Index>(dimension + 1));
    double time = 0.125;
    auto state = transport.project([&](Vec3 position) { return inflow.spatial_value(position, time); });
    CHECK(close(transport.stable_step(state, 0.3), 0.1 / (17.5 + (dimension == 3 ? 0.5 : 0))));
    Vector residual(state.size());
    transport.residual(state, time, residual);
    auto means = transport.means(state);
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      CHECK(close(means[cell], inflow.spatial_value(mesh.cells[cell].center, time)));
      CHECK(close(residual[cell * transport.modes()], -dot(gradient, velocity)));
      for (Index mode = 1; mode < transport.modes(); ++mode)
        CHECK(std::abs(residual[cell * transport.modes() + mode]) < 1e-10);
    }
    mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
    ScalarBoundary periodic;
    periodic.kind = ScalarBoundary::Kind::periodic;
    ScalarAdvectionDg constant(mesh, {-1, 0, 0}, {{"xmin", periodic}, {"xmax", periodic}});
    constant.residual(constant.project([](Vec3) { return 2.0; }), 0, residual);
    for (double value : residual)
      CHECK(std::abs(value) < 1e-10);
    double coarse = dg_wave_error(8, dimension), fine = dg_wave_error(16, dimension);
    CHECK(fine < coarse / 3.4);
  }
  auto rejected = [](const Mesh &mesh, ScalarBoundary boundary) {
    try {
      ScalarAdvectionDg transport(mesh, {1, 0, 0}, {{"xmin", boundary}});
    } catch (const Error &) {
      return true;
    }
    return false;
  };
  auto mesh = Mesh::cartesian(2, 2);
  CHECK(rejected(mesh, {}));
  CHECK(rejected(mesh, {ScalarBoundary::Kind::periodic}));
  mesh.points.front().current[0] += 0.1;
  mesh.rebuild_geometry();
  CHECK(rejected(mesh, {ScalarBoundary::Kind::dirichlet}));
}

static double manufactured_diffusion_3d_error(Index n) {
  auto mesh = Mesh::cartesian_3d(n, n, n);
  double pi = std::numbers::pi;
  auto exact = [pi](Vec3 x) { return std::sin(pi * x[0]) * std::sin(pi * x[1]) * std::sin(pi * x[2]); };
  ScalarBoundary wall;
  wall.kind = ScalarBoundary::Kind::dirichlet;
  ScalarTransport op(
      mesh, {}, 1, [pi, exact](Vec3 x, double) { return 3 * pi * pi * exact(x); },
      {{"xmin", wall}, {"xmax", wall}, {"ymin", wall}, {"ymax", wall}, {"zmin", wall}, {"zmax", wall}});
  Vector state(mesh.cells.size()), residual(state.size());
  for (Index c = 0; c < state.size(); ++c)
    state[c] = exact(mesh.cells[c].center);
  op.residual(state, 0, residual);
  double error = 0;
  for (Index c = 0; c < state.size(); ++c)
    error += residual[c] * residual[c] * mesh.cells[c].volume;
  return std::sqrt(error);
}
static void test_convergence_and_periodic() {
  CHECK(advection_error(80) < advection_error(40) / 1.8);
  double e8 = manufactured_diffusion_error(8), e16 = manufactured_diffusion_error(16),
         e32 = manufactured_diffusion_error(32);
  CHECK(e16 < e8 / 3.5);
  CHECK(e32 < e16 / 3.5);
  double e3d4 = manufactured_diffusion_3d_error(4);
  double e3d8 = manufactured_diffusion_3d_error(8);
  CHECK(e3d8 < e3d4 / 3.2);
  auto mesh = Mesh::cartesian(4, 3);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  for (auto &face : mesh.faces)
    if (face.boundary == "xmin" || face.boundary == "xmax")
      CHECK(face.periodic_partner.has_value());
  ScalarBoundary periodic;
  periodic.kind = ScalarBoundary::Kind::periodic;
  ScalarTransport advection(mesh, [](Vec3, double) { return Vec3{1, 0, 0}; }, 0, {},
                            {{"xmin", periodic}, {"xmax", periodic}});
  Vector state(mesh.cells.size(), 1), residual(state.size());
  advection.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-12);
}

static void test_time_integrators() {
  struct Decay : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double> u, double, std::span<double> r) const override { r[0] = -2 * u[0]; }
  } decay;
  for (auto kind : {IntegratorKind::explicit_euler, IntegratorKind::rk2, IntegratorKind::ssp_rk3,
                    IntegratorKind::backward_euler, IntegratorKind::bdf2}) {
    Vector u = {1}, previous = {1};
    double t = 0;
    TimeIntegrator(kind).step(decay, u, t, 0.1, &previous);
    double expected = kind == IntegratorKind::explicit_euler   ? 0.8
                      : kind == IntegratorKind::rk2            ? 0.82
                      : kind == IntegratorKind::ssp_rk3        ? 0.8186666666666667
                      : kind == IntegratorKind::backward_euler ? 1 / 1.2
                                                               : 1.0 / (1.0 + 2.0 * 0.1 * 2.0 / 3.0);
    CHECK(close(u[0], expected, 1e-7));
    CHECK(close(t, 0.1));
  }
}
static void test_dirk_order() {
  struct Decay : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double> state, double, std::span<double> out) const override {
      out[0] = -state[0];
    }
  } equation;
  DirkIntegrator integrator(DirkTableau::sdirk2());
  auto error = [&](Index steps) {
    Vector state = {1};
    double time = 0, dt = 1.0 / static_cast<double>(steps);
    for (Index i = 0; i < steps; ++i)
      integrator.advance(equation, state, time, dt);
    CHECK(close(time, 1));
    return std::abs(state[0] - std::exp(-1));
  };
  CHECK(error(10) < error(5) / 3.5);
  bool rejected = false;
  try {
    DirkIntegrator invalid({{{0, 1}, {0, 1}}, {0, 1}, {1, 1}});
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}
static void test_dual_time() {
  struct Decay : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double> state, double, std::span<double> out) const override {
      out[0] = -2 * state[0];
    }
  } equation;
  DualTimeIntegrator integrator(0.05, 1e-11, 1000);
  Vector state = {1};
  double time = 0;
  auto first = integrator.advance(equation, state, time, 0.1);
  CHECK(first.iterations > 0);
  CHECK(close(state[0], 1 / 1.2, 1e-9));
  Vector previous = {1};
  integrator.advance(equation, state, time, 0.1, &previous, 0.1);
  CHECK(close(state[0], (2 * (1 / 1.2) - 0.5) / 1.7, 1e-9));
  CHECK(close(time, 0.2));
}
static void test_multirate() {
  struct Decay : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double> state, double, std::span<double> out) const override {
      out[0] = -state[0];
    }
  } equation;
  struct EulerStep : TimeStepper {
    void advance(const SpatialOperator &op, Vector &state, double &time, double dt) const override {
      TimeIntegrator(IntegratorKind::explicit_euler).step(op, state, time, dt);
    }
  } stepper;
  Vector slow = {1}, fast = {1};
  double slow_time = 0, fast_time = 0;
  std::array<MultirateZone, 2> zones = {
      {{equation, slow, slow_time, stepper, 1}, {equation, fast, fast_time, stepper, 4}}};
  std::vector<Index> order;
  MultirateIntegrator integrator;
  integrator.advance(zones, 0.4, [&](Index zone, double) { order.push_back(zone); });
  CHECK(close(slow[0], 0.6));
  CHECK(close(fast[0], std::pow(0.9, 4)));
  CHECK(close(slow_time, 0.4) && close(fast_time, 0.4));
  CHECK(order == std::vector<Index>({1, 1, 1, 0, 1}));
  struct FailStep : TimeStepper {
    void advance(const SpatialOperator &, Vector &, double &, double) const override {
      throw Error("deliberate step failure");
    }
  } fail;
  std::array<MultirateZone, 2> failing = {
      {{equation, slow, slow_time, stepper, 1}, {equation, fast, fast_time, fail, 1}}};
  bool rejected = false;
  try {
    integrator.advance(failing, 0.1);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
  CHECK(close(slow[0], 0.6) && close(slow_time, 0.4));
  CHECK(close(fast[0], std::pow(0.9, 4)) && close(fast_time, 0.4));
}
static void test_strong_multirate() {
  struct Stationary : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double>, double, std::span<double> out) const override { out[0] = 0; }
  } equation;
  struct Step : TimeStepper {
    void advance(const SpatialOperator &op, Vector &state, double &time, double dt) const override {
      TimeIntegrator(IntegratorKind::ssp_rk3).step(op, state, time, dt);
    }
  } stepper;
  MultirateIntegrator integrator;
  auto oscillator = [](Index zone, double, std::span<const Vector> states, std::span<double> rate) {
    rate[0] += zone == 0 ? states[1][0] : -states[0][0];
  };
  auto solve = [&](Index steps) {
    Vector position{1}, velocity{0};
    double slow = 0, fast = 0;
    std::array<MultirateZone, 2> zones{{{equation, position, slow, stepper, 2},
                                        {equation, velocity, fast, stepper, 5}}};
    NonlinearOptions options;
    options.max_iterations = 1;
    auto failed = integrator.advance_coupled(zones, 0.5, oscillator, options);
    CHECK(!failed.converged && slow == 0 && fast == 0 && position[0] == 1 && velocity[0] == 0);
    options.max_iterations = 50;
    options.damping = 0.8;
    options.tolerance = 1e-12;
    for (Index step = 0; step < steps; ++step) {
      Index calls = 0;
      options.monitor = [&](Index iteration, double) { CHECK(iteration == ++calls); };
      auto info = integrator.advance_coupled(zones, 1.0 / steps, oscillator, options);
      CHECK(info.converged && calls == info.iterations && calls > 1 && slow == fast);
    }
    CHECK(close(slow, 1));
    return std::hypot(position[0] - std::cos(1.0), velocity[0] + std::sin(1.0));
  };
  double coarse = solve(4), fine = solve(8);
  CHECK(fine < coarse / 3.8 && fine < 1e-3);
}

static void test_reference_elements() {
  LinearReferenceBasis basis;
  CentroidQuadrature quadrature;
  for (auto type : {CellType::triangle, CellType::quadrilateral, CellType::tetrahedron, CellType::hexahedron,
                    CellType::prism, CellType::pyramid}) {
    auto points = quadrature.points(type, 1);
    auto weights = quadrature.weights(type, 1);
    CHECK(points.size() == 1 && weights.size() == 1);
    Vector values(basis.size(type, 1));
    basis.evaluate(type, 1, points.front(), values);
    double sum = 0;
    for (double value : values)
      sum += value;
    CHECK(close(sum, 1));
    auto shapes = evaluate_shape_functions(type, points.front());
    Vec3 derivative_sum{};
    for (const auto &shape : shapes)
      derivative_sum = derivative_sum + shape.derivative;
    CHECK(norm(derivative_sum) < 1e-12);
  }
  CHECK(close(quadrature.weights(CellType::triangle, 1)[0], 0.5));
  CHECK(close(quadrature.weights(CellType::tetrahedron, 1)[0], 1.0 / 6));
  CHECK(close(quadrature.weights(CellType::pyramid, 1)[0], 1.0 / 3));
  for (auto mesh : {Mesh::cartesian(3, 4), Mesh::cartesian_3d(2, 3, 4)}) {
    double volume = 0, first_moment = 0;
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      volume += integrate_cell(mesh, cell, quadrature, 1, [](Vec3) { return 1.0; });
      first_moment += integrate_cell(mesh, cell, quadrature, 1, [](Vec3 x) { return x[0]; });
    }
    CHECK(close(volume, 1));
    CHECK(close(first_moment, 0.5));
  }
  bool rejected = false;
  try {
    basis.size(CellType::triangle, 2);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}
static void test_gauss_quadrature() {
  GaussQuadrature rule;
  for (int degree = 1; degree <= 15; ++degree) {
    for (auto type : {CellType::triangle, CellType::quadrilateral, CellType::tetrahedron,
                      CellType::hexahedron, CellType::prism, CellType::pyramid}) {
      auto points = rule.points(type, degree);
      auto weights = rule.weights(type, degree);
      CHECK(points.size() == weights.size());
      double moment = 0;
      for (Index point = 0; point < points.size(); ++point) {
        CHECK(weights[point] > 0);
        auto position = points[point];
        double axis = type == CellType::pyramid ? position[2] : position[0];
        moment += weights[point] * std::pow(axis, degree);
      }
      double exact = 1.0 / (degree + 1);
      if (type == CellType::triangle || type == CellType::prism || type == CellType::tetrahedron)
        exact /= degree + 2;
      if (type == CellType::tetrahedron)
        exact /= degree + 3;
      if (type == CellType::pyramid)
        exact *= 2.0 / ((degree + 2) * (degree + 3));
      CHECK(close(moment, exact, 1e-13));
    }
  }
  for (auto mesh : {Mesh::cartesian(3, 2), Mesh::cartesian_3d(3, 2, 2)}) {
    QuadratureLayout points(mesh, rule, 5);
    for (auto layout : {DataLayout::aos, DataLayout::soa}) {
      auto values = points.field("history", 2, 2, layout);
      double integral = 0;
      for (Index cell = 0; cell < points.cells(); ++cell) {
        auto local = points.points(cell);
        for (Index point = 0; point < local.size(); ++point) {
          auto position = local[point].position;
          values.value(points.index(cell, point), 1, 1) = std::pow(position[0], 3) * position[1] * position[1];
        }
        integral += points.integrate(values, cell, 1, 1);
        CHECK(points.integrate(values, cell, 1, 0) == 0);
      }
      CHECK(close(integral, 1.0 / 12, 1e-13));
    }
  }
  bool rejected = false;
  try {
    rule.weights(CellType::triangle, 16);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}
static void test_constrained_and_distributed_dofs() {
  SparseMatrix natural;
  natural.n = 3;
  natural.offsets = {0, 2, 5, 7};
  natural.columns = {0, 1, 0, 1, 2, 1, 2};
  natural.entries = {2, -1, -1, 2, -1, -1, 2};
  DofMap map;
  map.location = Location::vertex;
  map.entities = 3;
  map.components = 1;
  map.ordering = {2, 0, 1};
  map.masters.resize(3);
  map.masters[2] = 0;
  map.fixed_values.resize(3);
  map.fixed_values[1] = 1;
  auto [matrix, rhs] = constrain_system(natural, Vector(3, 0), map);
  Vector algebraic = {1, 0, 0.5}, product(3);
  matrix.apply(algebraic, product);
  for (Index i = 0; i < rhs.size(); ++i)
    CHECK(close(product[i], rhs[i]));
  auto expanded = expand_dof_solution(algebraic, map);
  CHECK(close(expanded[0], 0.5) && close(expanded[1], 1) && close(expanded[2], 0.5));
  MixedDofMap mixed;
  Index displacement_block = mixed.add("displacement", DofMap{Location::vertex, 3, 2, 1});
  Index pressure_block = mixed.add("pressure", DofMap{Location::cell, 2, 1, 1});
  CHECK(mixed.blocks() == 2 && mixed.size() == 8);
  CHECK(mixed.index(displacement_block, 2, 1) == 5);
  CHECK(mixed.index(pressure_block, 1, 0) == 7);
  CHECK(mixed.at("pressure").location == Location::cell);

  auto mesh = Mesh::cartesian(4, 2);
  std::vector<Index> owners(mesh.cells.size());
  for (Index c = 0; c < mesh.cells.size(); ++c)
    owners[c] = mesh.cells[c].center[0] < 0.5 ? 0 : 1;
  DofMap global;
  global.location = Location::cell;
  global.entities = mesh.cells.size();
  global.components = 2;
  global.per_component = 2;
  auto part = partition_mesh(mesh, owners, 0, 2, 4);
  auto distributed = distribute_cell_dofs(global, part);
  CHECK(distributed.size() == part.global_cell_ids.size() * 4);
  CHECK(distributed.owned_size() == part.owned_cells * 4);
  CHECK(distributed.global_index(0, 1, 1) == global.index(part.global_cell_ids[0], 1, 1));
  CHECK(distributed.halo.components == 4);
  CHECK(!distributed.halo.peers.empty());
}
static void test_mixed_assembly() {
  MixedDofMap fields;
  DofMap primary{Location::vertex, 2, 1, 2};
  primary.ordering = {2, 3, 1, 0};
  primary.fixed_values.resize(4);
  primary.fixed_values[0] = 2;
  primary.masters.resize(4);
  primary.masters[2] = 0;
  fields.add("primary", primary);
  fields.add("secondary", {Location::face, 1, 1});
  FieldDof fixed{0, 1}, first{0, 0, 0, 1}, second{0, 1, 0, 1}, face{1, 0};
  std::vector<MatrixContribution> entries{{first, first, 2}, {first, fixed, 1}, {first, face, 2},
                                           {first, face, -1}, {second, second, 4}, {face, face, 3},
                                           {face, second, -1}, {fixed, first, -8}};
  std::vector<LoadContribution> loads{{first, 7}, {second, 8}, {face, 7}, {fixed, 1}};
  Runtime runtime;
  std::vector<Index> owners(5, 0);
  auto system = assemble_distributed_system(fields, owners, entries, loads, runtime);
  CHECK(system.matrix.owned_rows == 5 && system.matrix.halo.peers.empty());
  CHECK((system.matrix.local.offsets == std::vector<Index>{0, 1, 2, 3, 5, 7}));
  CHECK((system.matrix.local.entries == Vector{4, 1, 1, 2, 1, -1, 3}));
  CHECK(std::ranges::equal(system.rhs.values(), Vector{8, 0, 2, 5, 7}));
  DistributedVector solution(system.matrix);
  IdentityPreconditioner identity;
  auto limited = distributed_gmres(system.matrix, runtime, system.rhs, solution, identity, 1e-12, 1, 1);
  CHECK(!limited.converged && limited.iterations == 1);
  auto info = distributed_gmres(system.matrix, runtime, system.rhs, solution, identity, 1e-12, 100, 3);
  CHECK(info.converged && info.residual < 1e-10);
  auto natural = expand_dof_solution(solution.values().first(4), primary);
  CHECK(close(natural[0], 2) && close(natural[1], 1) && close(natural[2], 2) && close(natural[3], 2));
  CHECK(close(solution.values()[4], 3));
}
static void test_generic_multifield_driver() {
  FieldRegistry fields;
  fields.add(std::make_unique<Field<double>>("velocity", Location::vertex, FieldRole::primary, 1, 2, 2,
                                             DataLayout::soa));
  fields.add(std::make_unique<Field<double>>("pressure", Location::cell, FieldRole::primary, 1, 1, 2));
  fields.at("velocity").value(0, 0) = 1;
  fields.at("velocity").value(0, 1) = 2;
  fields.at("pressure").value(0, 0) = 3;
  BlockSpatialOperator op;
  op.add_block(2, [](std::span<const double> state, double, std::span<double> result) {
    result[0] = -state[0] + state[2];
    result[1] = -state[1];
  });
  op.add_block(
      1, [](std::span<const double> state, double, std::span<double> result) { result[0] = -state[2]; });
  struct EulerStep : TimeStepper {
    void advance(const SpatialOperator &operator_ref, Vector &state, double &time,
                 double step) const override {
      TimeIntegrator(IntegratorKind::explicit_euler).step(operator_ref, state, time, step);
    }
  } stepper;
  std::array<std::string, 2> names = {"velocity", "pressure"};
  double time = 0;
  advance_fields(op, stepper, fields, names, time, 0.1);
  CHECK(close(time, 0.1));
  CHECK(close(fields.at("velocity").value(0, 0), 1.2));
  CHECK(close(fields.at("velocity").value(0, 1), 1.8));
  CHECK(close(fields.at("pressure").value(0, 0), 2.7));
  CHECK(fields.at("velocity").version() == 1);
  struct FailStep : TimeStepper {
    void advance(const SpatialOperator &, Vector &, double &, double) const override {
      throw Error("deliberate failure");
    }
  } fail;
  bool rejected = false;
  try {
    advance_fields(op, fail, fields, names, time, 0.1);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected && close(time, 0.1));
  CHECK(close(fields.at("velocity").value(0, 0), 1.2));

  MaterialTable materials(3);
  Index air = materials.add(std::make_shared<IdealGas>());
  IdealGas other_gas;
  other_gas.gamma = 1.3;
  Index other = materials.add(std::make_shared<IdealGas>(other_gas));
  materials.assign(0, air);
  materials.assign(1, other);
  materials.assign(2, air);
  materials.validate();
  CHECK(close(materials.as<IdealGas>(1).gamma, 1.3));
  CHECK(materials.material_at(2) == air);
}
static void test_variable_bdf2() {
  struct Decay : SpatialOperator {
    Index size() const override { return 1; }
    void residual(std::span<const double> u, double, std::span<double> r) const override { r[0] = -u[0]; }
  } decay;
  Vector state = {1};
  double time = 0;
  TimeIntegrator(IntegratorKind::backward_euler).step(decay, state, time, 0.1);
  Vector previous = {1};
  TimeIntegrator(IntegratorKind::bdf2).step(decay, state, time, 0.2, &previous, 0.1);
  double ratio = 2, a0 = (1 + 2 * ratio) / (1 + ratio), a1 = 1 + ratio, a2 = ratio * ratio / (1 + ratio);
  CHECK(close(state[0], (a1 * (1 / 1.1) - a2) / (a0 + 0.2)));
}
static void test_sod_conservation(Reconstruction method = Reconstruction::first_order) {
  auto mesh = Mesh::cartesian(80, 1);
  Euler physics;
  for (auto flux : {FluxKind::rusanov, FluxKind::hllc, FluxKind::roe, FluxKind::ausm_plus_up}) {
    FvmOptions options;
    options.flux = flux;
    options.reconstruction = method;
    EulerFvm op(mesh, physics, options);
    Vector state(op.size());
    for (Index c = 0; c < mesh.cells.size(); ++c) {
      bool left = mesh.cells[c].center[0] < 0.5;
      auto u = physics.conservative(left ? 1.0 : 0.125, {0, 0, 0}, left ? 1.0 : 0.1, 2);
      std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(c * u.size()));
    }
    Vector initial = volume_integral(mesh, state, op.variables());
    double t = 0;
    for (int step = 0; step < 25; ++step) {
      TimeIntegrator(IntegratorKind::ssp_rk3).step(op, state, t, op.stable_step(state, 0.15));
      check_physical(mesh, physics, state);
    }
    Vector final = volume_integral(mesh, state, op.variables());
    CHECK(std::abs(final[0] - initial[0]) < 1e-5);
    CHECK(std::abs(final[3] - initial[3]) < 1e-5);
  }
}
static void test_tetra_mesh() {
  auto path = std::filesystem::temp_directory_path() / "flotelle_tet.msh";
  {
    std::ofstream o(path);
    o << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 "
         "1\n$EndNodes\n$Elements\n1\n1 4 2 1 0 1 2 3 4\n$EndElements\n";
  }
  auto mesh = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  CHECK(mesh.dimension == 3);
  CHECK(mesh.faces.size() == 4);
  CHECK(close(mesh.cells[0].volume, 1.0 / 6.0));
}

static void test_local_and_steady() {
  auto mesh = Mesh::cartesian(2, 1);
  Euler physics;
  EulerFvm op(mesh, physics);
  Vector state(op.size());
  auto left = physics.conservative(1, {0, 0, 0}, 1, 2), right = physics.conservative(0.9, {0, 0, 0}, 1, 2);
  std::copy(left.begin(), left.end(), state.begin());
  std::copy(right.begin(), right.end(), state.begin() + 4);
  Vector residual(state.size());
  op.residual(state, 0, residual);
  auto local = op.local_steps(state, 0.1);
  Vector expected = state;
  for (Index c = 0; c < 2; ++c)
    for (Index q = 0; q < 4; ++q)
      expected[c * 4 + q] += local[c] * residual[c * 4 + q];
  double time = 0;
  TimeIntegrator(IntegratorKind::local_time).step(op, state, time, 0.1);
  for (Index i = 0; i < state.size(); ++i)
    CHECK(close(state[i], expected[i]));
  CHECK(close(time, 0));
  Vector uniform(op.size());
  for (Index c = 0; c < 2; ++c)
    std::copy(left.begin(), left.end(), uniform.begin() + static_cast<std::ptrdiff_t>(c * 4));
  auto info = solve_steady(op, uniform, 0.1, 1e-10, 10);
  CHECK(info.converged);
  CHECK(info.iterations == 0);

  struct CustomLocal : SpatialOperator, LocalTimeStep {
    Index size() const override { return 2; }
    void residual(std::span<const double> input, double, std::span<double> output) const override {
      output[0] = -input[0];
      output[1] = -2 * input[1];
    }
    void local_update(std::span<double> input, std::span<const double> rate, double cfl) const override {
      input[0] += cfl * rate[0];
      input[1] += 0.5 * cfl * rate[1];
    }
  } custom;
  Vector custom_state = {1, 2};
  double custom_time = 0;
  TimeIntegrator(IntegratorKind::local_time).step(custom, custom_state, custom_time, 0.1);
  CHECK(close(custom_state[0], 0.9));
  CHECK(close(custom_state[1], 1.8));
  CHECK(close(custom_time, 0));
}

static void expect_error(const auto &operation) {
  try {
    operation();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error("expected flotelle::Error");
}

static void test_overset() {
  for (int dimension : {2, 3}) {
    auto background = Mesh::cartesian(16, 7, dimension == 2 ? 1 : 5);
    auto patch = Mesh::cartesian(16, 7, dimension == 2 ? 1 : 5, {0.25, 0, 0}, {0.75, 1, 1});
    double displacement = 0;
    CartesianOverset connection(patch, [](const Cell &cell) {
      return std::abs(cell.center[0] - 0.5) < 0.0625 ? OversetRole::hole : OversetRole::active;
    }, [&](const Cell &cell) {
      return std::abs(cell.center[0] - displacement - 0.5) > 0.21 ? OversetRole::fringe : OversetRole::active;
    });
    std::array grids{&background, &patch};
    Field<> primary("q", Location::cell, FieldRole::primary, background.cells.size(), 2, 2);
    Field<> secondary("q", Location::cell, FieldRole::primary, patch.cells.size(), 2, 2, DataLayout::soa);
    std::array fields{&primary, &secondary};
    auto exact = [](Vec3 point) { return 1 + dot(point, {2, -1, 3}); };
    for (double shift : {0.0, 0.013}) {
      displacement = shift;
      for (auto &point : patch.points)
        point.current[0] = point.reference[0] + shift;
      patch.rebuild_geometry();
      connection.update(background);
      for (Index grid : {0u, 1u}) {
        CHECK(std::cmp_equal(std::ranges::count(connection.roles(grid), OversetRole::fringe),
                             grids[grid]->cells.size() / 8));
        for (Index cell = 0; cell < grids[grid]->cells.size(); ++cell)
          for (Index level : {0u, 1u})
            for (Index component : {0u, 1u})
              fields[grid]->value(cell, component, level) = connection.roles(grid)[cell] == OversetRole::active
                ? exact(grids[grid]->cells[cell].center) + component + 2 * level : -7;
      }
      auto a = primary, b = secondary;
      std::array<Vector, 2> weights;
      std::array trial{&a, &b};
      auto integral = [&] {
        double sum = 0;
        for (Index g : {0u, 1u})
          for (Index i = 0; i < weights[g].size(); ++i)
            sum += weights[g][i] * trial[g]->value(i, 1, 1);
        return sum;
      };
      for (Index g : {0u, 1u})
        for (Index i = 0; i < grids[g]->cells.size(); ++i) {
          weights[g].push_back(connection.roles(g)[i] == OversetRole::hole ? 0 : grids[g]->cells[i].volume);
          trial[g]->value(i, 0) = 5;
        }
      double before = integral();
      connection.synchronize_conservative(a, b, {weights[0], weights[1]});
      CHECK(close(before, integral(), 1e-12));
      for (auto *field : trial)
        for (Index i = 0; i < field->entities(); ++i)
          CHECK(close(field->value(i, 0), 5, 1e-13));
      auto version = a.version();
      double saved = weights[1].back();
      auto other_version = b.version();
      weights[1].back() = -1;
      expect_error([&] { connection.synchronize_conservative(a, b, {weights[0], weights[1]}); });
      weights[1].back() = saved;
      CHECK(b.version() == other_version);
      CHECK(a.version() == version && close(before, integral(), 1e-12));
      connection.synchronize(primary, secondary);
      for (Index grid : {0u, 1u})
        for (Index cell = 0; cell < grids[grid]->cells.size(); ++cell)
          for (Index level : {0u, 1u})
            for (Index component : {0u, 1u}) {
              double expected = connection.roles(grid)[cell] == OversetRole::hole ? -7 :
                exact(grids[grid]->cells[cell].center) + component + 2 * level;
              CHECK(close(fields[grid]->value(cell, component, level), expected));
            }
    }
    auto velocity = [](Vec3, double) { return Vec3{1, 0, 0}; };
    auto source = [](Vec3, double) { return 2.0; };
    ScalarTransport outer(background, velocity, 0, source), inner(patch, velocity, 0, source);
    OversetOperator coupled(connection, outer, inner, 1);
    Vector state(coupled.size(), 3);
    for (Index cell = 0; cell < background.cells.size(); ++cell)
      if (connection.roles(0)[cell] == OversetRole::hole)
        state[cell] = -7;
    double time = 0;
    TimeIntegrator(IntegratorKind::ssp_rk3).step(coupled, state, time, 0.01);
    for (Index cell = 0; cell < state.size(); ++cell) {
      bool hole = cell < background.cells.size() && connection.roles(0)[cell] == OversetRole::hole;
      CHECK(close(state[cell], hole ? -7 : 3.02));
    }
    for (auto &point : patch.points)
      point.current[0] += 2;
    patch.rebuild_geometry();
    expect_error([&] { connection.update(background); });
    expect_error([&] { connection.synchronize(primary, secondary); });
    expect_error([&] { connection.roles(0); });
  }
}

static void test_adaptation() {
  auto uneven = Mesh::cartesian(7, 5);
  auto owners = balanced_owners(uneven, 6);
  CHECK(owners == balanced_owners(uneven, 6));
  for (Index rank = 0; rank < 6; ++rank) {
    auto count = std::ranges::count(owners, rank);
    CHECK(count == 5 || count == 6);
  }
  expect_error([&] { balanced_owners(uneven, 36); });
  expect_error([&] { balanced_owners(uneven, 2, Vector(35, 0)); });
  for (int dimension : {2, 3}) {
    Mesh mesh = Mesh::cartesian(4, 2, 1, {}, {1, 1, 1}, dimension);
    mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
    for (auto &cell : mesh.cells)
      cell.zone = 17;
    Field<> values("q", Location::cell, FieldRole::primary, 8, 3, 2, DataLayout::soa);
    Field<> other("q2", Location::cell, FieldRole::primary, 8, 1);
    std::array fields{&values, &other};
    for (Index cell = 0; cell < 8; ++cell) {
      other.value(cell, 0) = 11;
      for (Index time = 0; time < 2; ++time)
        for (Index component = 0; component < 3; ++component)
          values.value(cell, component, time) = cell + 2 * time + component;
    }
    int pass = 0;
    CartesianAmr amr(mesh, [&](Index cell, Index) {
      if (pass >= 2)
        return AdaptMark::coarsen;
      return cell == static_cast<Index>(pass) ? AdaptMark::refine : AdaptMark::keep;
    });
    auto check = [&] {
      mesh.validate();
      CHECK(other.entities() == mesh.cells.size() && values.entities() == mesh.cells.size());
      for (Index time = 0; time < 2; ++time)
        for (Index component = 0; component < 3; ++component) {
          double integral = 0;
          for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
            CHECK(mesh.cells[cell].zone == 17 && close(other.value(cell, 0), 11));
            integral += mesh.cells[cell].volume * values.value(cell, component, time);
          }
          CHECK(close(integral, 3.5 + 2 * time + component));
        }
      for (const auto &face : mesh.faces) {
        if (face.boundary == "xmin" || face.boundary == "xmax") {
          CHECK(face.periodic_partner.has_value());
          const auto &partner = mesh.faces[*face.periodic_partner];
          CHECK(close(face.area, partner.area) && close(norm(face.center - partner.center), 1));
        }
      }
      Euler physics;
      auto uniform = physics.conservative(1, {0.2, 0.3, 0.1}, 1, dimension);
      Vector state, residual(mesh.cells.size() * uniform.size());
      for (Index cell = 0; cell < mesh.cells.size(); ++cell)
        state.insert(state.end(), uniform.begin(), uniform.end());
      EulerFvm(mesh, physics).residual(state, 0, residual);
      for (double value : residual)
        CHECK(std::abs(value) < 1e-10);
    };
    std::array duplicate{&values, &values};
    expect_error([&] { amr.adapt(mesh, duplicate); });
    CHECK(mesh.cells.size() == 8 && values.version() == 0);
    for (; pass < 4; ++pass) {
      amr.adapt(mesh, fields);
      CHECK(values.version() == static_cast<Index>(pass + 1));
      LinearElasticity elastic;
      elastic.young = 10;
      elastic.poisson = 0;
      ElasticityFem bar(mesh, elastic, 1, {}, {{"xmax", [](const Face &) { return Vec3{1, 0, 0}; }}});
      auto dofs = bar.constraints({{"xmin", [](Vec3, Index c) { return c == 0 ? 0.2 : 0.; }}});
      CHECK(dofs.interpolation.empty() == (pass == 3));
      CHECK(bar.constraints({}).interpolation == dofs.interpolation);
      if (!dofs.interpolation.empty()) {
        auto bad = dofs;
        Index slave = bad.interpolation.begin()->first;
        bad.interpolation[slave] = {{slave, 1}};
        expect_error([&] { bar.static_system(bad); });
      }
      auto [matrix, rhs] = bar.static_system(dofs);
      Vector algebraic(matrix.n);
      CHECK(cg(matrix, rhs, algebraic, Jacobi(matrix), 1e-12, 1000).converged);
      auto displacement = expand_dof_solution(algebraic, dofs);
      for (Index i = 0; i < displacement.size(); ++i)
        CHECK(close(displacement[i], i % dimension ? 0 : 0.2 + 0.1 * mesh.points[i / dimension].current[0],
                    1e-10));
      if (pass == 0) {
        CHECK(mesh.cells.size() == 8 + 2 * ((1u << dimension) - 1));
        values.value(0, 0) += 1;
        values.value(1, 0) -= 1;
      }
      if (pass == 1) {
        CHECK(amr.level(1) == 2);
        Checkpoint checkpoint;
        checkpoint.mesh = mesh;
        checkpoint.amr = amr.snapshot();
        auto verify_restart = [&](const std::string &extension) {
          auto path = std::filesystem::temp_directory_path() / ("flotelle_amr" + extension);
          save_checkpoint(path.string(), checkpoint);
          auto loaded = load_checkpoint(path.string());
          std::filesystem::remove(path);
          CHECK(loaded.amr.has_value());
          CHECK(ElasticityFem(loaded.mesh, elastic, 1).constraints({}).interpolation == dofs.interpolation);
          auto resumed = CartesianAmr::restore(loaded.mesh, *loaded.amr,
              [](Index, Index) { return AdaptMark::coarsen; });
          for (Index leaf = 0; leaf < mesh.cells.size(); ++leaf)
            CHECK(resumed.level(leaf) == amr.level(leaf));
          auto adapted = loaded.mesh;
          resumed.adapt(adapted);
          CHECK(adapted.cells.size() < mesh.cells.size());
          adapted.validate();
        };
        verify_restart(".chk");
#ifdef FLOTELLE_USE_HDF5
        verify_restart(".h5");
#endif
        auto bad = *checkpoint.amr;
        bad.paths.front().push_back(Index{1} << dimension);
        expect_error([&] { CartesianAmr::restore(mesh, bad, [](Index, Index) { return AdaptMark::keep; }); });
      }
      for (const auto &face : mesh.faces)
        if (face.neighbor) {
          Index left = amr.level(face.owner), right = amr.level(*face.neighbor);
          CHECK(std::max(left, right) <= std::min(left, right) + 1);
        }
      check();
    }
    CHECK(mesh.cells.size() == 8 && close(values.value(0, 0), 0));
    std::array<Vector, 3> lines{{{0, 0.1, 0.7, 1}, {0, 0.4, 1}, {0, 0.2, 1}}};
    auto old_topology = mesh.topology_token();
    remesh_cartesian(mesh, lines, fields);
    CHECK(old_topology.stale());
    CHECK(mesh.cells.size() == (dimension == 2 ? 6 : 12));
    check();
    lines[0][1] = 0.8;
    expect_error([&] { remesh_cartesian(mesh, lines, fields); });
    check();
  }
}

static void test_material_models() {
  VanDerWaalsGas gas;
  gas.gas_constant = 2;
  gas.heat_capacity = 4;
  gas.attraction = 0.5;
  gas.excluded_volume = 0.125;
  const EquationOfState &eos = gas;
  CHECK(close(eos.temperature(2, 11), 3));
  CHECK(close(eos.pressure(2, 11), 14));
  expect_error([&] { eos.temperature(2, -1); });
  expect_error([&] { eos.pressure(8, 11); });
  expect_error([&] { eos.pressure(0, 11); });
  Euler real(std::make_shared<VanDerWaalsGas>(gas));
  for (Index depth : {1u, 2u}) {
    auto mesh = Mesh::cartesian(4, 2, depth);
    auto single = real.conservative(2, {0.25, 0, 0}, 14, mesh.dimension);
    CHECK(close(single.back(), 22.0625));
    CHECK(close(real.temperature(single, mesh.dimension), 3));
    CHECK(close(real.sound_speed(single, mesh.dimension), std::sqrt(14.0)));
    CHECK(close(real.pressure(single, mesh.dimension), 14));
    {
      auto one = Mesh::cartesian(1, 1, 1, {}, {1, 1, 1}, mesh.dimension);
      BoundaryCondition wall{BoundaryKind::isothermal_wall};
      wall.temperature = 2.5;
      Vector rate(single.size());
      EulerFvm(one, real, {}, {{"xmax", wall}}).residual(single, 0, rate);
      double ghost_pressure = gas.pressure(2, gas.energy_at_temperature(2, 2));
      auto ghost = real.conservative(2, {-0.25, 0, 0}, ghost_pressure, mesh.dimension);
      auto inner_flux = numerical_flux(real, FluxKind::rusanov, single, single, {1, 0, 0}, mesh.dimension);
      auto wall_flux = numerical_flux(real, FluxKind::rusanov, single, ghost, {1, 0, 0}, mesh.dimension);
      for (Index component = 0; component < rate.size(); ++component)
        CHECK(close(rate[component], inner_flux[component] - wall_flux[component]));
    }
    Vector state;
    for (Index cell = 0; cell < mesh.cells.size(); ++cell)
      state.insert(state.end(), single.begin(), single.end());
    BoundaryCondition outlet{BoundaryKind::pressure_outlet};
    outlet.pressure = 14;
    for (auto flux : {FluxKind::hllc, FluxKind::rusanov}) {
      FvmOptions options;
      options.flux = flux;
      EulerFvm op(mesh, real, options, {{"xmax", outlet}});
      Vector rate(state.size());
      op.residual(state, 0, rate);
      CHECK(magnitude(rate) < 1e-11);
      auto wave = state;
      wave[single.size() - 1] += 0.5;
      double time = 0;
      TimeIntegrator(IntegratorKind::ssp_rk3).step(op, wave, time, op.stable_step(wave, 0.1));
      CHECK(wave[2 * single.size() - 1] > single.back());
      check_physical(mesh, real, wave);
    }
    expect_error([&] { numerical_flux(real, FluxKind::roe, single, single, {1, 0, 0}, mesh.dimension); });
    for (auto kind : {BoundaryKind::characteristic, BoundaryKind::far_field}) {
      BoundaryCondition condition{kind};
      condition.state = single;
      EulerFvm uniform(mesh, real, {}, {{"xmin", condition}, {"xmax", condition}});
      Vector rate(state.size());
      uniform.residual(state, 0, rate);
      CHECK(magnitude(rate) < 1e-11);
      condition.state = real.conservative(2.02, {0.24, 0.01, 0}, 14.1, mesh.dimension);
      EulerFvm perturbed(mesh, real, {}, {{"xmin", condition}, {"xmax", condition}});
      perturbed.residual(state, 0, rate);
      check_finite(rate);
    }
    single.front() = 8;
    CHECK(!real.admissible(single, mesh.dimension));
  }

  NeoHookean hyperelastic;
  hyperelastic.shear = 3;
  hyperelastic.lambda = 4;
  Tensor3 rotation = {{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
  CHECK(close(hyperelastic.energy_density(rotation), 0));
  for (auto row : hyperelastic.first_piola(rotation))
    CHECK(close(norm(row), 0));
  Tensor3 deformation = {{{1.2, 0.3, 0}, {-0.1, 1, 0.2}, {0, 0.1, 0.9}}};
  auto piola = hyperelastic.first_piola(deformation);
  for (Index row = 0; row < 3; ++row)
    for (Index column = 0; column < 3; ++column) {
      auto plus = deformation, minus = deformation;
      plus[row][column] += 1e-6;
      minus[row][column] -= 1e-6;
      double derivative = (hyperelastic.energy_density(plus) - hyperelastic.energy_density(minus)) / 2e-6;
      CHECK(close(piola[row][column], derivative, 1e-8));
    }
  rotation[2][2] = -1;
  expect_error([&] { hyperelastic.first_piola(rotation); });

  MaterialHistory history(2);
  J2Plasticity plastic;
  plastic.shear = 2;
  plastic.bulk = 5;
  plastic.hardening = 2;
  Vector stress(6), strain = {1, 0, 0, 0, 0, 0};
  plastic.stress(strain, stress, history.begin_trial(0));
  CHECK(close(stress[0] - stress[1], 1.75));
  CHECK(close(stress[0] + stress[1] + stress[2], 15));
  CHECK(history.at(0).internal_variables.empty());
  history.rollback();
  history.commit();
  CHECK(history.at(0).internal_variables.empty());
  plastic.stress(strain, stress, history.begin_trial(0));
  history.commit();
  CHECK(close(history.at(0).internal_variables[6], 0.375));
  plastic.stress(Vector{2, 0, 0, 0, 0, 0}, stress, history.begin_trial(0));
  strain[0] = 0.9;
  plastic.stress(strain, stress, history.begin_trial(0));
  CHECK(close(stress[0] - stress[1], 1.35));
  history.commit();
  CHECK(close(history.at(0).internal_variables[6], 0.375));
  Vector plane(3);
  plastic.stress(Vector{0, 0, 0.1}, plane, history.begin_trial(1));
  CHECK(close(plane[2], 0.4));
  history.rollback();
  CHECK(history.at(1).internal_variables.empty());
  ConstitutiveState invalid{{1}};
  expect_error([&] { plastic.stress(strain, stress, invalid); });

  MaxwellSolid maxwell;
  maxwell.shear = 4;
  maxwell.bulk = 3;
  maxwell.relaxation_time = 2;
  auto held = identity_tensor();
  held[0][1] = held[1][0] = 0.25;
  for (double time : {1.0, 2.0}) {
    auto response = maxwell.advance(held, 1, history.begin_trial(1));
    CHECK(close(response[0][0], 9));
    CHECK(close(response[0][1], 2 * std::exp(-time / 2)));
    history.commit();
  }
  ConstitutiveState fresh;
  auto relaxed = maxwell.advance(held, 80, fresh);
  CHECK(close(relaxed[1][0] / std::exp(-40.0), 2));
  expect_error([&] { maxwell.advance(held, 0, fresh); });
  expect_error([&] { maxwell.advance(held, 1, invalid); });
  held[0][1] = 0;
  auto saved = fresh.internal_variables;
  expect_error([&] { maxwell.advance(held, 1, fresh); });
  CHECK(fresh.internal_variables == saved);
}

static void test_material_and_memory() {
#ifdef _OPENMP
  OpenMpBackend backend;
  std::array<int, 101> visits{}, workers{};
  backend.for_each(visits.size(), [&](Index index) {
    ++visits[index];
    workers[index] = omp_get_thread_num();
  });
  for (int count : visits)
    CHECK(count == 1);
  if (!omp_get_dynamic() && omp_get_max_threads() > 1 && omp_get_thread_limit() > 1)
    CHECK(*std::max_element(workers.begin(), workers.end()) > 0);
  for (int dimension : {2, 3}) {
    auto mesh = Mesh::cartesian(10, 6, dimension == 2 ? 1 : 4);
    NavierStokes physics;
    for (auto &point : mesh.points)
      point.velocity = 0.02 * point.current;
    FvmOptions options;
    options.viscous = true;
    options.reconstruction = Reconstruction::muscl;
    EulerFvm serial(mesh, physics, options);
    options.backend = std::make_shared<OpenMpBackend>();
    EulerFvm parallel(mesh, physics, options);
    Vector state, expected(serial.size()), result(serial.size());
    for (const auto &cell : mesh.cells) {
      auto local = physics.conservative(1 + cell.center[0], 0.2 * cell.center, 2, dimension);
      state.insert(state.end(), local.begin(), local.end());
    }
    serial.residual(state, 0, expected);
    parallel.residual(state, 0, result);
    CHECK(result == expected);
    std::vector<Vec3> flux(mesh.faces.size()), reference(mesh.faces.size());
    serial.conservative_rate(state, 0, expected, reference);
    parallel.conservative_rate(state, 0, result, flux);
    CHECK(result == expected && flux == reference);
    options.viscous = false;
    options.reconstruction = Reconstruction::first_order;
    state[0] = -1;
    expect_error([&] { EulerFvm(mesh, physics, options).residual(state, 0, result); });
  }
#endif
  IdealGas gas;
  CHECK(close(gas.pressure(2, 3), 2.4));
  CHECK(close(gas.temperature(2, gas.cv() * 300), 300));
  NewtonianFluid fluid;
  fluid.viscosity = 2;
  ConstitutiveState internal;
  std::array<double, 3> strain = {1, 0, 0}, stress = {};
  fluid.stress(strain, stress, internal);
  CHECK(close(stress[0], 8.0 / 3.0));
  CHECK(close(stress[1], -4.0 / 3.0));
  LinearElasticity solid;
  solid.young = 10;
  solid.poisson = 0;
  solid.stress(strain, stress, internal);
  CHECK(close(stress[0], 10));
  CHECK(close(stress[1], 0));
  AlignedBuffer<double> memory(8);
  CHECK(reinterpret_cast<std::uintptr_t>(memory.view().data()) % 64 == 0);
  memory[0] = 42;
  auto moved = std::move(memory);
  CHECK(close(moved[0], 42));
}

static void test_periodic_euler_conservation() {
  auto mesh = Mesh::cartesian(7, 5);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  mesh.pair_periodic("ymin", "ymax", {0, 1, 0});
  BoundaryCondition periodic;
  periodic.kind = BoundaryKind::periodic;
  std::map<std::string, BoundaryCondition> boundaries = {
      {"xmin", periodic}, {"xmax", periodic}, {"ymin", periodic}, {"ymax", periodic}};
  Euler physics;
  FvmOptions options;
  options.reconstruction = Reconstruction::muscl;
  options.flux = FluxKind::hllc;
  EulerFvm op(mesh, physics, options, boundaries);
  Vector state(op.size()), residual(op.size());
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    auto x = mesh.cells[c].center;
    auto u = physics.conservative(1 + 0.1 * std::sin(2 * std::numbers::pi * x[0]), {0.2, 0.1, 0}, 1, 2);
    std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(4 * c));
  }
  op.residual(state, 0, residual);
  auto rate = volume_integral(mesh, residual, 4);
  for (double value : rate)
    CHECK(std::abs(value) < 1e-10);
}

static double contact_wave_error(Index resolution, Index axis, double speed, const std::string &method) {
  auto mesh = Mesh::cartesian(axis == 0 ? resolution : 1, axis == 1 ? resolution : 1,
                              axis == 2 ? resolution : 1);
  Vec3 translation{}, velocity{};
  translation[axis] = 1;
  velocity[axis] = speed;
  std::string direction(1, "xyz"[axis]);
  auto lower = direction + "min", upper = direction + "max";
  mesh.pair_periodic(lower, upper, translation);
  BoundaryCondition periodic;
  periodic.kind = BoundaryKind::periodic;
  std::map<std::string, BoundaryCondition> boundaries{{lower, periodic}, {upper, periodic}};
  Euler gas;
  PluginHost host;
  auto config = make_fvm_configuration();
  config.set("reconstruction", method);
  config.set("flux", std::string("hllc"));
  auto op = host.catalog().discretizations().create("euler_fvm",
      DiscretizationContext{mesh, &gas, config, FvmBoundarySpecification{boundaries}});
  Index components = gas.variables(mesh.dimension);
  Vector state(op->size()), rate(op->size()), exact(resolution);
  double frequency = 2 * std::numbers::pi;
  double half = std::numbers::pi / resolution;
  double amplitude = 0.2 * std::sin(half) / half;
  for (Index cell = 0; cell < resolution; ++cell) {
    double phase = frequency * mesh.cells[cell].center[axis] + 0.17;
    auto value = gas.conservative(1 + amplitude * std::sin(phase), velocity, 1, mesh.dimension);
    std::copy(value.begin(), value.end(), state.begin() + cell * components);
    exact[cell] = -speed * frequency * amplitude * std::cos(phase);
  }
  op->residual(state, 0, rate);
  CHECK(magnitude(volume_integral(mesh, rate, components)) < 1e-12);
  double error = 0;
  for (Index cell = 0; cell < resolution; ++cell)
    error += std::abs(rate[cell * components] - exact[cell]);
  return error / resolution;
}

static void test_five_point_reconstruction() {
  for (auto name : {"weno5", "teno5"})
    for (Index axis = 0; axis < 3; ++axis)
      for (double speed : {-0.5, 0.5}) {
        double coarse = contact_wave_error(32, axis, speed, name);
        double fine = contact_wave_error(64, axis, speed, name);
        CHECK(fine < coarse / 26 && fine < 1e-7);
      }
  auto mesh = Mesh::cartesian(8, 6);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  mesh.pair_periodic("ymin", "ymax", {0, 1, 0});
  BoundaryCondition periodic;
  periodic.kind = BoundaryKind::periodic;
  NavierStokes gas;
  FvmOptions options;
  options.viscous = true;
  Vector state;
  for (const auto &cell : mesh.cells) {
    auto position = cell.center;
    auto value = gas.conservative(1 + position[0], {position[1], -position[0], 0}, 1 + position[1], 2);
    state.insert(state.end(), value.begin(), value.end());
  }
  for (auto method : {Reconstruction::muscl, Reconstruction::weno5, Reconstruction::teno5}) {
    options.reconstruction = method;
    EulerFvm op(mesh, gas, options, {{"xmin", periodic}, {"xmax", periodic},
                                     {"ymin", periodic}, {"ymax", periodic}});
    Vector rate(op.size());
    op.residual(state, 0, rate);
    CHECK(magnitude(volume_integral(mesh, rate, 4)) < 1e-11);
  }
  expect_error([&] { EulerFvm op(mesh, gas, options, {{"xmin", periodic}}); });
  mesh.points.front().current[0] -= 0.01;
  mesh.rebuild_geometry();
  expect_error([&] { EulerFvm op(mesh, gas, options); });
  test_sod_conservation(Reconstruction::weno5);
  test_sod_conservation(Reconstruction::teno5);
}

static double vortex_error(Index n) {
  Mesh mesh = Mesh::cartesian(n, n, 1, {-5, -5, 0}, {5, 5, 0});
  mesh.pair_periodic("xmin", "xmax", {10, 0, 0});
  mesh.pair_periodic("ymin", "ymax", {0, 10, 0});
  BoundaryCondition periodic;
  periodic.kind = BoundaryKind::periodic;
  Euler physics;
  FvmOptions options;
  options.reconstruction = Reconstruction::muscl;
  options.limiter = LimiterKind::venkatakrishnan;
  options.flux = FluxKind::hllc;
  EulerFvm op(mesh, physics, options,
              {{"xmin", periodic}, {"xmax", periodic}, {"ymin", periodic}, {"ymax", periodic}});
  auto exact = [&](Vec3 point, double time) {
    double x = point[0] - time, y = point[1] - time, beta = 2.0, pi = std::numbers::pi,
           gamma = physics.gas.gamma;
    double exponential = std::exp(0.5 * (1 - x * x - y * y));
    double factor = 1 - (gamma - 1) * beta * beta * exponential * exponential / (8 * gamma * pi * pi);
    double density = std::pow(factor, 1 / (gamma - 1));
    double pressure = std::pow(density, gamma);
    return physics.conservative(
        density, {1 - beta * y * exponential / (2 * pi), 1 + beta * x * exponential / (2 * pi), 0}, pressure,
        2);
  };
  Vector state(op.size());
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    auto u = exact(mesh.cells[c].center, 0);
    std::copy(u.begin(), u.end(), state.begin() + static_cast<std::ptrdiff_t>(c * 4));
  }
  double time = 0, target = 0.1;
  TimeIntegrator integrator(IntegratorKind::ssp_rk3);
  while (time < target - 1e-12)
    integrator.step(op, state, time, std::min(op.stable_step(state, 0.25), target - time));
  double error = 0;
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    auto u = exact(mesh.cells[c].center, target);
    double delta = state[c * 4] - u[0];
    error += delta * delta * mesh.cells[c].volume;
  }
  return std::sqrt(error);
}
static void test_vortex_convergence() {
  double coarse = vortex_error(20), fine = vortex_error(40);
  CHECK(fine < 0.7 * coarse);
}

static void test_unstructured_reconstruction() {
  for (auto method : {Reconstruction::weno, Reconstruction::teno}) {
    for (Index depth : {1u, 4u}) {
      auto mesh = Mesh::cartesian(6, 4, depth);
      for (auto &point : mesh.points)
        point.current[0] += 0.15 * point.current[1] + 0.07 * point.current[2];
      mesh.rebuild_geometry();
      UnstructuredReconstruction reconstruction(mesh, method);
      Vector linear, jump, state;
      Euler gas;
      auto exact = [](Vec3 point) { return 1 + dot(point, {1, -0.4, 0.6}); };
      for (const auto &cell : mesh.cells) {
        linear.push_back(exact(cell.center));
        jump.push_back(cell.center[1] < 0.5 ? 1 : 2);
        auto values = gas.conservative(jump.back(), {}, 1, mesh.dimension);
        state.insert(state.end(), values.begin(), values.end());
      }
      double error = 0, crossing = 0;
      for (const auto &face : mesh.faces) {
        auto value = reconstruction.reconstruct(mesh, linear, 1, face.owner, face, 0);
        error = std::max(error, std::abs(value[0] - exact(face.center)));
        if (face.neighbor && jump[face.owner] != jump[*face.neighbor])
          for (Index cell : {face.owner, *face.neighbor}) {
            auto trace = reconstruction.reconstruct(mesh, jump, 1, cell, face, 0);
            crossing = std::max(crossing, std::abs(trace[0] - jump[cell]));
          }
      }
      CHECK(error < 1e-12 && crossing < 1e-12);
      FvmOptions options;
      options.reconstruction = method;
      EulerFvm op(mesh, gas, options);
      Vector rate(state.size());
      op.residual(state, 0, rate);
      check_finite(rate);
      double mass = 0;
      for (Index cell = 0; cell < mesh.cells.size(); ++cell)
        mass += mesh.cells[cell].volume * rate[cell * op.variables()];
      CHECK(std::abs(mass) < 1e-12);
    }
    auto isolated = Mesh::cartesian(1, 1);
    UnstructuredReconstruction fallback(isolated, method);
    CHECK(fallback.reconstruct(isolated, Vector{3}, 1, 0, isolated.faces.front(), 0) == Vector{3});
    for (int dimension : {2, 3}) {
      auto mesh = Mesh::cartesian(8, 4, dimension == 2 ? 1 : 3);
      mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
      UnstructuredReconstruction periodic(mesh, method);
      Vector values;
      for (const auto &cell : mesh.cells) {
        double x = cell.center[0];
        values.push_back(x > 0.5 ? x - 1 : x);
      }
      for (const auto &face : mesh.faces)
        if (face.boundary == "xmin")
          CHECK(close(periodic.reconstruct(mesh, values, 1, face.owner, face, 0)[0], 0, 1e-10));
    }
    for (int dimension : {2, 3}) {
      auto mesh = Mesh::cartesian(6, 4, dimension == 2 ? 1 : 3);
      mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
      UnstructuredReconstruction moving(mesh, method);
      Euler gas;
      FvmOptions options;
      options.reconstruction = method;
      EulerFvm moving_operator(mesh, gas, options);
      Vector scalar, state;
      for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
        scalar.push_back(std::sin(0.7 * static_cast<double>(cell)) + 0.1 * mesh.cells[cell].center[1]);
        auto conservative = gas.conservative(1 + 0.1 * scalar.back(), {}, 1, dimension);
        state.insert(state.end(), conservative.begin(), conservative.end());
      }
      for (auto &point : mesh.points) {
        const Vec3 old = point.current;
        point.current[0] += 0.17 * old[1] + 0.04 * old[2];
        point.current[1] += 0.08 * old[0];
      }
      mesh.rebuild_geometry();
      UnstructuredReconstruction fresh(mesh, method);
      for (const auto &face : mesh.faces) {
        Index owner = face.owner;
        auto updated = moving.reconstruct(mesh, scalar, 1, owner, face, 0);
        auto reference = fresh.reconstruct(mesh, scalar, 1, owner, face, 0);
        CHECK(close(updated[0], reference[0], 1e-13));
        if (face.neighbor) {
          Index neighbor = *face.neighbor;
          updated = moving.reconstruct(mesh, scalar, 1, neighbor, face, 0);
          reference = fresh.reconstruct(mesh, scalar, 1, neighbor, face, 0);
          CHECK(close(updated[0], reference[0], 1e-13));
        }
      }
      EulerFvm fresh_operator(mesh, gas, options);
      Vector updated_rate(state.size()), reference_rate(state.size());
      moving_operator.residual(state, 0, updated_rate);
      fresh_operator.residual(state, 0, reference_rate);
      for (Index i = 0; i < state.size(); ++i)
        CHECK(close(updated_rate[i], reference_rate[i], 1e-12));
    }
  }
}
static void test_curved_elements() {
  for (bool volume : {false, true}) {
    QuadraticSimplex element{volume ? CellType::tetrahedron : CellType::triangle, {}};
    std::vector<Vec3> points{{}, {1, 0, 0}, {0, 1, 0}};
    if (volume)
      points.push_back({0, 0, 1});
    points.push_back({0.5, 0, 0});
    points.push_back({0.5, 0.5, 0});
    points.push_back({0, 0.5, 0});
    if (volume) {
      points.push_back({0, 0, 0.5});
      points.push_back({0.5, 0, 0.5});
      points.push_back({0, 0.5, 0.5});
    }
    Vector coordinates;
    for (auto point : points) {
      Vec3 current = point;
      current[1] *= 1 + 0.4 * point[0];
      element.nodes.push_back({point, current, {}});
      coordinates.push_back(current[1]);
    }
    Vec3 local{0.2, 0.3, volume ? 0.1 : 0};
    CHECK(close(element.map(local)[1], 0.324));
    CHECK(close(element.map(local, CoordinateFrame::reference)[1], 0.3));
    CHECK(close(determinant(element.jacobian(local)), 1.08));
    double measure = element.integrate([](Vec3) { return 1; });
    CHECK(close(measure, volume ? 1.1 / 6 : 0.5 + 0.4 / 6, 1e-13));
    auto path = (std::filesystem::temp_directory_path() / "flotelle_curved.msh").string();
    {
      std::ofstream out(path);
      out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" << points.size() << '\n';
      Index index = 0;
      for (auto &p : element.nodes)
        out << ++index << ' ' << p.current[0] << ' ' << p.current[1] << ' ' << p.current[2] << '\n';
      out << "$EndNodes\n$Elements\n1\n1 " << (volume ? "11 2 4 1 1 2 3 4 5 6 7 8 10 9" : "9 2 4 1 1 2 3 4 5 6")
          << "\n$EndElements\n";
    }
    auto curved = Mesh::from_gmsh(path);
    curved.faces.back().boundary = "curved patch";
    PluginHost formats;
    formats.catalog().mesh_formats().create("gmsh")->write(path, curved);
    auto mesh = Mesh::from_gmsh(path);
    CHECK(mesh.faces.back().boundary == "curved patch");
    CHECK(close(SimplexElement(mesh, 0, 2).evaluate(coordinates, local), 0.324, 1e-13));
    CHECK(close(SimplexElement(mesh, 0, 1).evaluate(std::span(coordinates).first(volume ? 4 : 3), local), 0.3));
    CHECK(close(mesh.cells.at(0).volume, measure, 1e-13));
    CHECK(close(map_cell_coordinate(mesh, 0, local, CoordinateFrame::current)[1], 0.324));
    CHECK(close(determinant(cell_jacobian(mesh, 0, local, CoordinateFrame::current)), 1.08));
    CHECK(close(integrate_cell(mesh, 0, GaussQuadrature{}, 5, [](Vec3) { return 1; }), measure, 1e-13));
    Vec3 balance{};
    double moment = 0;
    bool curved_normal = false;
    for (auto &f : mesh.faces) {
      double area = 0;
      for (auto q : simplex_face_quadrature(mesh, f, 0, 13)) {
        CHECK(close(norm(q.normal), 1));
        curved_normal |= norm(q.normal - f.normal) > 1e-3;
        balance = balance + q.weight * q.normal;
        moment += q.weight * dot(q.normal, q.position);
        area += q.weight;
      }
      CHECK(close(f.area, area));
    }
    CHECK(curved_normal && norm(balance) < 1e-12 && close(moment, mesh.dimension * measure, 1e-12));
    Checkpoint snapshot;
    snapshot.mesh = mesh;
    snapshot.state = coordinates;
    auto verify = [&](const ExternalArchiveFormat &archive) {
      archive.write(path, snapshot);
      auto restored = archive.read(path);
      CHECK(restored.mesh.cells[0].vertices == mesh.cells[0].vertices);
      SimplexDiffusionFem fem(restored.mesh, 2);
      Vector rate(fem.size());
      fem.stiffness().apply(restored.state, rate);
      CHECK(close(inner(restored.state, rate), 2 * measure, 1e-12));
      auto expected = element.diffusion_matrix(2);
      for (Index i = 0; i < fem.size(); ++i) CHECK(close(inner(expected[i], coordinates), rate[i], 1e-12));
      CHECK(close(std::accumulate(fem.lumped_mass().begin(), fem.lumped_mass().end(), 0.), measure));
    };
    verify(NativeArchive{});
#ifdef FLOTELLE_USE_HDF5
    verify(Hdf5Archive{});
#endif
    std::filesystem::remove(path);
    auto stiffness = element.diffusion_matrix(2);
    double energy = 0;
    for (Index row = 0; row < points.size(); ++row) {
      CHECK(std::abs(std::accumulate(stiffness[row].begin(), stiffness[row].end(), 0.0)) < 1e-12);
      energy += coordinates[row] * inner(stiffness[row], coordinates);
    }
    CHECK(close(energy, 2 * measure, 1e-12));
    for (auto &node : element.nodes)
      node.current[0] *= -1;
    expect_error([&] { element.diffusion_matrix(1); });
  }
}
static void test_global_adjoint() {
  for (Index depth : {1u, 2u}) {
    auto mesh = Mesh::cartesian(3, 2, depth);
    mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
    for (auto &point : mesh.points)
      point.velocity = 0.03 * point.current;
    Euler gas;
    EulerResidual spatial{mesh, {{"xmin", {BoundaryKind::periodic}}, {"xmax", {BoundaryKind::periodic}},
                                 {"ymin", {BoundaryKind::slip_wall}},
                                 {"ymax", {BoundaryKind::inlet, gas.conservative(1, {}, 1, mesh.dimension)}}}};
    Vector initial, parameters{1.4};
    for (const auto &cell : mesh.cells) {
      auto values = gas.conservative(1 + 0.2 * cell.center[0], {0.3, -0.1, 0.2},
                                     1.1 + 0.2 * cell.center[1] + 0.1 * cell.center[2], mesh.dimension);
      initial.insert(initial.end(), values.begin(), values.end());
    }
    const Index count = initial.size();
    Vector expected(count), direction(count), weights(count), transpose(count);
    EulerFvm(mesh, gas, {}, spatial.boundaries).residual(initial, 0, expected);
    ResidualTape tape(spatial, initial, parameters);
    auto recorded = tape.values();
    for (Index index = 0; index < count; ++index) {
      CHECK(close(recorded[index], expected[index], 1e-13));
      direction[index] = std::sin(index + 0.2);
      weights[index] = std::cos(index + 0.4);
    }
    auto tangent = directional_residual(spatial, initial, parameters, direction, Vector{0.2});
    tape.apply(weights, transpose);
    CHECK(close(inner(weights, tangent), inner(direction, transpose) + 0.2 * tape.parameter_action(weights)[0], 1e-12));
    const double epsilon = 1e-6;
    auto shifted = [&](double change) {
      Vector values = initial, result(count);
      for (Index index = 0; index < count; ++index)
        values[index] += change * direction[index];
      Euler shifted_gas;
      shifted_gas.gas.gamma += 0.2 * change;
      EulerFvm(mesh, shifted_gas, {}, spatial.boundaries).residual(values, 0, result);
      return result;
    };
    auto plus = shifted(epsilon), minus = shifted(-epsilon);
    for (Index index = 0; index < count; ++index)
      CHECK(close(tangent[index], (plus[index] - minus[index]) / (2 * epsilon), 2e-8));
    const double step = 0.015;
    auto equation = [&](auto state, auto parameter) {
      auto result = spatial(state, parameter);
      for (Index index = 0; index < count; ++index)
        result[index] = state[index] - initial[index] - step * result[index];
      return result;
    };
    auto advance = [&](double gamma) {
      Euler model;
      model.gas.gamma = gamma;
      EulerFvm op(mesh, model, {}, spatial.boundaries);
      Vector state = initial, rate(count);
      for (Index iteration = 0; iteration < 40; ++iteration) {
        op.residual(state, 0, rate);
        for (Index index = 0; index < count; ++index)
          state[index] = initial[index] + step * rate[index];
      }
      return state;
    };
    auto cost = [](auto state, auto parameter) { return state[2] * state[2] + 0.01 * parameter[0]; };
    auto solution = advance(1.4);
    ResidualTape implicit(equation, solution, parameters);
    CHECK(magnitude(implicit.values()) < 1e-12);
    auto adjoint = implicit.solve(cost, 1e-13);
    CHECK(adjoint.solve.converged);
    double difference = (cost(advance(1.4 + epsilon), Vector{1.4 + epsilon}) -
                         cost(advance(1.4 - epsilon), Vector{1.4 - epsilon})) / (2 * epsilon);
    CHECK(close(adjoint.gradient[0], difference, 1e-10));
    EulerPreconditioner preconditioner(spatial, solution, 1.4, step, true);
    auto accelerated = implicit.solve(cost, 1e-13, 100, preconditioner);
    CHECK(accelerated.solve.converged && accelerated.solve.iterations < adjoint.solve.iterations);
    CHECK(close(accelerated.gradient[0], difference, 1e-10));
    expect_error([&] { EulerPreconditioner invalid(spatial, solution, 1.4, 0); });
    CHECK(implicit.solve(cost, 1e-14, 1).gradient.empty());
    CHECK(implicit.solve([](auto, auto) { return 2.0; }).gradient == Vector{0});
    expect_error([&] { tape.apply({}, transpose); });
    expect_error([&] { ResidualTape invalid(spatial, initial, Vector{1}); });
  }
}
static void test_forward_ad() {
  Euler physics;
  for (int dimension : {2, 3}) {
    auto state = physics.conservative(1.2, {0.3, -0.2, 0.1}, 1.3, dimension);
    auto jacobian = euler_flux_jacobian(state, physics.gas.gamma, {1, 0, 0}, dimension);
    auto reverse = euler_flux_reverse_jacobian(state, physics.gas.gamma, {1, 0, 0}, dimension);
    Vector baseline(state.size());
    physics.flux(state, {1, 0, 0}, dimension, baseline);
    for (Index column = 0; column < state.size(); ++column) {
      auto perturbed = state;
      perturbed[column] += 1e-7;
      Vector flux(state.size());
      physics.flux(perturbed, {1, 0, 0}, dimension, flux);
      for (Index row = 0; row < state.size(); ++row)
        CHECK(close(jacobian[row][column], (flux[row] - baseline[row]) / 1e-7, 1e-6));
      for (Index row = 0; row < state.size(); ++row)
        CHECK(close(reverse[row][column], jacobian[row][column], 1e-12));
    }
  }
}

static void test_mixed_3d_cells() {
  struct Shape {
    int element;
    std::string nodes;
    Index count;
    double volume;
  };
  const std::array<Shape, 3> shapes = {
      {{5, "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n", 8, 1},
       {6, "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 1 0 1\n6 0 1 1\n", 6, 0.5},
       {7, "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0.5 0.5 1\n", 5, 1.0 / 3.0}}};
  for (const auto &shape : shapes) {
    auto path = std::filesystem::temp_directory_path() / "flotelle_shape.msh";
    {
      std::ofstream o(path);
      o << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"
        << shape.count << "\n"
        << shape.nodes << "$EndNodes\n$Elements\n1\n1 " << shape.element << " 2 1 0";
      for (Index i = 1; i <= shape.count; ++i)
        o << ' ' << i;
      o << "\n$EndElements\n";
    }
    auto mesh = Mesh::from_gmsh(path.string());
    std::filesystem::remove(path);
    CHECK(mesh.cells.size() == 1);
    CHECK(close(mesh.cells[0].volume, shape.volume));
    CHECK(close(integrate_cell(mesh, 0, CentroidQuadrature{}, 1, [](Vec3) { return 1; }), shape.volume));
    CHECK(close(integrate_cell(mesh, 0, GaussQuadrature{}, 4, [](Vec3) { return 1; }), shape.volume));
    if (shape.element == 7) {
      auto second = integrate_cell(mesh, 0, GaussQuadrature{}, 2, [](Vec3 point) { return point[2] * point[2]; });
      CHECK(close(second, 1.0 / 30));
    }
  }
}

static void test_polyhedral_mesh_and_output() {
  auto source = Mesh::cartesian_3d(2, 1, 1);
  std::vector<Vec3> vertices;
  for (const auto &point : source.points)
    vertices.push_back(point.current);
  std::vector<std::vector<std::vector<Index>>> loops;
  for (const auto &cell : source.cells) {
    std::vector<std::vector<Index>> cell_loops;
    for (Index fi : cell.faces)
      cell_loops.push_back(source.faces[fi].vertices);
    loops.push_back(std::move(cell_loops));
  }
  auto mesh = Mesh::from_polyhedra(vertices, loops);
  CHECK(mesh.cells.size() == 2);
  CHECK(mesh.faces.size() == 11);
  CHECK(mesh.neighbors[0] == std::vector<Index>{1});
  CHECK(mesh.neighbors[1] == std::vector<Index>{0});
  CHECK(close(mesh.cells[0].volume, 0.5));
  CHECK(close(mesh.cells[1].volume, 0.5));
  auto path = std::filesystem::temp_directory_path() / "flotelle_poly.vtu";
  write_vtu(path.string(), mesh, Vector{1, 2}, 1);
  std::ifstream in(path);
  std::string xml((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::filesystem::remove(path);
  CHECK(xml.find("Name=\"faces\"") != std::string::npos);
  CHECK(xml.find("Name=\"faceoffsets\"") != std::string::npos);
  CHECK(xml.find("42 42 ") != std::string::npos);
}

static void test_field_serialization() {
  FieldRegistry fields;
  for (auto layout : {DataLayout::aos, DataLayout::soa}) {
    auto field = std::make_unique<Field<double>>(layout == DataLayout::aos ? "aos" : "soa", Location::face,
                                                 FieldRole::auxiliary, 3, 4, 3, layout);
    for (Index level = 0; level < 3; ++level)
      for (Index entity = 0; entity < 3; ++entity)
        for (Index component = 0; component < 4; ++component)
          field->value(entity, component, level) =
              static_cast<double>(100 * level + 10 * entity + component) / 7;
    fields.add(std::move(field));
  }
  auto path = std::filesystem::temp_directory_path() / "flotelle_fields.dat";
  save_fields(path.string(), fields);
  auto loaded = load_fields(path.string());
  std::filesystem::remove(path);
  CHECK(loaded.size() == fields.size());
  for (const auto &[name, pointer] : fields.all()) {
    const auto &restored = loaded.at(name);
    CHECK(restored.layout() == pointer->layout());
    CHECK(restored.role() == pointer->role());
    CHECK(restored.location() == pointer->location());
    for (Index level = 0; level < pointer->time_levels(); ++level)
      for (Index entity = 0; entity < pointer->entities(); ++entity)
        for (Index component = 0; component < pointer->components(); ++component)
          CHECK(close(restored.value(entity, component, level), pointer->value(entity, component, level)));
  }
}

static void test_multifield_vtu() {
  auto mesh = Mesh::cartesian(2, 1);
  FieldRegistry fields;
  auto point = std::make_unique<Field<double>>("point&velocity", Location::vertex, FieldRole::primary,
                                               mesh.points.size(), 2, 2, DataLayout::soa);
  for (Index entity = 0; entity < point->entities(); ++entity) {
    point->value(entity, 0, 1) = static_cast<double>(2 * entity);
    point->value(entity, 1, 1) = static_cast<double>(2 * entity + 1);
  }
  fields.add(std::move(point));
  auto cell = std::make_unique<Field<double>>("pressure", Location::cell, FieldRole::derived,
                                              mesh.cells.size(), 1, 2);
  cell->value(0, 0, 1) = 11;
  cell->value(1, 0, 1) = 12;
  fields.add(std::move(cell));
  auto face = std::make_unique<Field<double>>("face_flux", Location::face, FieldRole::auxiliary,
                                              mesh.faces.size(), 1, 2);
  face->value(0, 0, 1) = 7;
  fields.add(std::move(face));
  auto path = std::filesystem::temp_directory_path() / "flotelle_fields.vtu";
  write_vtu(path.string(), mesh, fields, 1);
  std::ifstream input(path);
  std::string xml((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  std::filesystem::remove(path);
  CHECK(xml.find("<PointData>") != std::string::npos);
  CHECK(xml.find("Name=\"point&amp;velocity\"") != std::string::npos);
  CHECK(xml.find("0 1 2 3 4 5 ") != std::string::npos);
  CHECK(xml.find("<CellData>") != std::string::npos);
  CHECK(xml.find("11 12 ") != std::string::npos);
  CHECK(xml.find("<FieldData>") != std::string::npos);
  CHECK(xml.find("Name=\"face_flux\"") != std::string::npos);
  bool rejected = false;
  auto invalid = std::make_unique<Field<double>>("invalid", Location::cell, FieldRole::auxiliary, 3, 1);
  fields.add(std::move(invalid));
  try {
    write_vtu(path.string(), mesh, fields);
  } catch (const Error &) {
    rejected = true;
  }
  CHECK(rejected);
}

static void test_field_derivatives() {
  for (int dimension : {2, 3}) {
    Mesh mesh = dimension == 2 ? Mesh::cartesian(5, 5) : Mesh::cartesian_3d(4, 4, 4);
    Field<double> field("quadratic", Location::cell, FieldRole::primary, mesh.cells.size(), 2);
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      Vec3 x = mesh.cells[cell].center;
      double value = 1 + 2 * x[0] - 3 * x[1] + 2 * x[0] * x[0] + 5 * x[0] * x[1] + 3 * x[1] * x[1];
      if (dimension == 3)
        value += 7 * x[2] + 4 * x[2] * x[2] + 9 * x[0] * x[2] + 10 * x[1] * x[2];
      field.value(cell, 0) = value;
      field.value(cell, 1) = 2 * value;
    }
    auto derivatives = reconstruct_cell_derivatives(mesh, field);
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      Vec3 x = mesh.cells[cell].center;
      for (Index component = 0; component < 2; ++component) {
        double scale = component == 0 ? 1 : 2;
        const auto &gradient = derivatives.gradient(cell, component);
        const auto &hessian = derivatives.hessian(cell, component);
        CHECK(close(gradient[0], scale * (2 + 4 * x[0] + 5 * x[1] + (dimension == 3 ? 9 * x[2] : 0)), 1e-8));
        CHECK(
            close(gradient[1], scale * (-3 + 5 * x[0] + 6 * x[1] + (dimension == 3 ? 10 * x[2] : 0)), 1e-8));
        CHECK(close(hessian[0][0], scale * 4, 1e-8));
        CHECK(close(hessian[0][1], scale * 5, 1e-8));
        CHECK(close(hessian[1][1], scale * 6, 1e-8));
        if (dimension == 3) {
          CHECK(close(gradient[2], scale * (7 + 9 * x[0] + 10 * x[1] + 8 * x[2]), 1e-8));
          CHECK(close(hessian[0][2], scale * 9, 1e-8));
          CHECK(close(hessian[1][2], scale * 10, 1e-8));
          CHECK(close(hessian[2][2], scale * 8, 1e-8));
        }
      }
    }
  }
}

static void test_nonorthogonal_diffusion_and_robin() {
  auto skew = Mesh::cartesian(8, 6);
  for (auto &point : skew.points) {
    point.current[0] += 0.3 * point.current[1];
    point.reference = point.current;
  }
  skew.rebuild_geometry();
  ScalarBoundary exact;
  exact.kind = ScalarBoundary::Kind::dirichlet;
  exact.spatial_value = [](Vec3 x, double) { return x[0] + 2 * x[1]; };
  ScalarTransport diffusion(skew, {}, 1, {},
                            {{"xmin", exact}, {"xmax", exact}, {"ymin", exact}, {"ymax", exact}});
  Vector state(skew.cells.size()), residual(state.size());
  for (Index c = 0; c < state.size(); ++c)
    state[c] = exact.spatial_value(skew.cells[c].center, 0);
  diffusion.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-10);

  auto mesh = Mesh::cartesian(8, 4);
  ScalarBoundary robin;
  robin.kind = ScalarBoundary::Kind::robin;
  robin.robin_alpha = 1;
  robin.robin_beta = 0.5;
  ScalarBoundary left = robin, right = robin;
  left.value = -0.5;
  right.value = 1.5;
  ScalarTransport robin_problem(mesh, {}, 1, {}, {{"xmin", left}, {"xmax", right}});
  state.assign(mesh.cells.size(), 0);
  residual.assign(mesh.cells.size(), 0);
  for (Index c = 0; c < state.size(); ++c)
    state[c] = mesh.cells[c].center[0];
  robin_problem.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-10);
}

static void test_laplacian_mesh_motion() {
  auto mesh = Mesh::cartesian(4, 4);
  LaplacianMeshMotion motion([](Vec3 x, double time) { return Vec3{0.2 * time * x[0], 0, 0}; }, 250);
  motion.move(mesh, 0.5);
  for (const auto &point : mesh.points) {
    CHECK(close(point.current[0], 1.1 * point.reference[0], 1e-8));
    CHECK(close(point.velocity[0], 0.2 * point.reference[0], 1e-8));
  }
  for (const auto &cell : mesh.cells)
    CHECK(close(cell.volume, 1.1 / 16));
  motion.move(mesh, 1);
  for (const auto &point : mesh.points)
    CHECK(close(point.current[0], 1.2 * point.reference[0], 1e-8));

  Euler physics;
  EulerFvm euler(mesh, physics);
  auto uniform = physics.conservative(1.1, {0.3, -0.1, 0}, 1.2, 2);
  Vector state(euler.size()), rate(state.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell)
    std::copy(uniform.begin(), uniform.end(), state.begin() + static_cast<std::ptrdiff_t>(4 * cell));
  euler.residual(state, 1, rate);
  for (double value : rate)
    CHECK(std::abs(value) < 1e-10);

  ScalarTransport transport(mesh, [](Vec3, double) { return Vec3{0.3, -0.1, 0}; }, 0);
  Vector scalar(mesh.cells.size(), 2.5), scalar_rate(scalar.size());
  transport.residual(scalar, 1, scalar_rate);
  for (double value : scalar_rate)
    CHECK(std::abs(value) < 1e-10);
}

static Mesh triangle_grid(Index n, bool quadratic) {
  auto path = std::filesystem::temp_directory_path() / "flotelle_triangles.msh";
  Index stride = quadratic ? 2 : 1, width = stride * n + 1;
  std::ofstream out(path);
  out.precision(17);
  out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" << width * width << '\n';
  double h = 1. / static_cast<double>(width - 1);
  for (Index j = 0; j < width; ++j)
    for (Index i = 0; i < width; ++i)
      out << 1 + j * width + i << ' ' << static_cast<double>(i) * h << ' ' << static_cast<double>(j) * h
          << " 0\n";
  out << "$EndNodes\n$Elements\n" << 2 * n * n << '\n';
  Index id = 0;
  auto triangle = [&](Index a, Index b, Index c) {
    out << ++id << (quadratic ? " 9 0 " : " 2 0 ") << a << ' ' << b << ' ' << c;
    if (quadratic)
      out << ' ' << (a + b) / 2 << ' ' << (b + c) / 2 << ' ' << (c + a) / 2;
    out << '\n';
  };
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < n; ++i) {
      Index a = 1 + stride * (j * width + i), d = a + stride * width;
      triangle(a, a + stride, d + stride);
      triangle(a, d + stride, d);
    }
  out << "$EndElements\n";
  out.close();
  auto m = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  return m;
}

static Mesh skew_triangles() {
  auto m = triangle_grid(3, false);
  m.points[5].current = m.points[5].current + Vec3{.09, -.04, 0};
  m.rebuild_geometry();
  for (auto &f : m.faces)
    if (!f.neighbor)
      f.boundary = close(f.center[0], 0)   ? "xmin"
                   : close(f.center[0], 1) ? "xmax"
                   : close(f.center[1], 0) ? "ymin"
                                           : "ymax";
  return m;
}
static void test_p_transfer() {
  auto mesh = skew_triangles();
  std::vector<int> orders(mesh.cells.size(), 1);
  for (Index c = 1; c < orders.size(); c += 2)
    orders[c] = 2;
  SimplexLayout mixed(mesh, orders), low(mesh, std::vector<int>(orders.size(), 1)),
      high(mesh, std::vector<int>(orders.size(), 2));
  ScalarBoundary inflow{ScalarBoundary::Kind::dirichlet};
  inflow.spatial_value = [](Vec3 x, double) { return 1 + x[1]; };
  ScalarAdvectionDg op(mesh, orders, [](Vec3) { return ScalarAdvectionDg::Coefficients{{1, 0, 0}, 0}; },
                       {{"xmin", inflow}});
  auto state = op.project([](Vec3 x) { return 1 + x[0] + x[1]; });
  Vector rate(op.size());
  op.residual(state, 0, rate);
  CHECK(op.size() == mixed.size() && mixed.size() == 81);
  expect_error([&] { op.modes(); });
  for (Index i = 0; i < op.size(); ++i)
    CHECK(close(rate[i], -1, 1e-11));
  for (auto storage : {DataLayout::aos, DataLayout::soa}) {
    auto field = mixed.field("solution", FieldRole::primary, 2, 2, storage);
    Index next = 0;
    for (Index c = 0; c < orders.size(); ++c) {
      CHECK(op.offset(c) == next && op.modes(c) == mixed.element(c).size());
      for (Index j = 0; j < op.modes(c); ++j) {
        CHECK(mixed.index(c, j) == next);
        for (Index d = 0; d < 2; ++d)
          for (Index t = 0; t < 2; ++t)
            field.value(next, d, t) = state[next] + static_cast<double>(2 * t + d);
        ++next;
      }
    }
    auto raised = high.transfer(mixed, field);
    auto reduced = low.transfer(high, raised);
    auto restored = mixed.transfer(low, reduced);
    for (Index t = 0; t < 2; ++t)
      for (Index i = 0; i < field.values(t).size(); ++i)
        CHECK(close(field.values(t)[i], restored.values(t)[i], 1e-12));
  }
  auto square = high.field("square", FieldRole::primary);
  for (Index c = 0; c < orders.size(); ++c)
    for (Index i = 0; i < 6; ++i) {
      auto x = high.element(c).nodes()[i];
      square.value(high.index(c, i), 0) = x[0] * x[0];
    }
  auto linear = low.transfer(high, square);
  for (Index c = 0; c < orders.size(); ++c) {
    auto u = linear.values().subspan(low.index(c), 3);
    CHECK(close((u[0] + u[1] + u[2]) / 3, 1. / 6, 1e-12));
    CHECK(close(u[1] - u[0], .8, 1e-12));
  }
  expect_error([&] { mixed.index(0, 3); });
  mesh.rebuild_geometry();
  expect_error([&] { low.transfer(high, square); });
}

static void test_simplex_dg() {
  auto mesh = skew_triangles();
  auto polynomial = [](Vec3 x) { return x[0] * x[0] + x[1]; };
  ScalarBoundary wall{ScalarBoundary::Kind::dirichlet};
  wall.spatial_value = [&](Vec3 x, double) { return polynomial(x); };
  auto coefficients = [](Vec3 x) { return ScalarAdvectionDg::Coefficients{{x[0], 0, 0}, 1 + x[0]}; };
  ScalarAdvectionDg dg(mesh, 2, coefficients,
                       {{"xmin", wall}, {"xmax", wall}, {"ymin", wall}, {"ymax", wall}});
  auto u = dg.project(polynomial),
       expected = dg.project([](Vec3 x) { return 2 + 4 * x[0] - 3 * x[0] * x[0] - x[1]; });
  Vector r(u.size());
  dg.residual(u, 0, r);
  for (Index i = 0; i < u.size(); ++i)
    CHECK(close(r[i], expected[i], 1e-9));
  auto path = (std::filesystem::temp_directory_path() / "flotelle_skew.msh").string();
  mesh.write_gmsh(path);
  PluginHost host;
  CaseParameters options{{"mesh", path},    {"case", "advection"},  {"discretization", "scalar_dg"},
                         {"dg_order", "2"}, {"integrator", "bdf2"}, {"dt", "0.001"},
                         {"steps", "4"}};
  auto full = run_case(host.catalog(), options);
  auto configured = options;
  configured["preconditioner"] = "richardson";
  configured["richardson_damping"] = "0.8";
  auto conditioned = run_case(host.catalog(), configured);
  CHECK(conditioned.state.size() == full.state.size());
  for (Index i = 0; i < full.state.size(); ++i)
    CHECK(close(conditioned.state[i], full.state[i], 1e-9));
  options["steps"] = "2";
  auto half = run_case(host.catalog(), options);
  CHECK(half.state.size() == mesh.cells.size() * 6 && half.previous_state.size() == half.state.size() &&
        half.state != half.previous_state);
  options["restart"] = path + ".chk";
  save_checkpoint(options.at("restart"), half);
  auto resumed = run_case(host.catalog(), options);
  CHECK(resumed.state == full.state && resumed.previous_state == full.previous_state &&
        resumed.previous_dt == full.previous_dt && resumed.time == full.time);
  options["dg_order"] = "1";
  expect_error([&] { run_case(host.catalog(), options); });
  std::filesystem::remove(path);
  std::filesystem::remove(options.at("restart"));
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  expect_error([&] { dg.residual(u, 0, r); });
  ScalarBoundary periodic{ScalarBoundary::Kind::periodic};
  auto periodic_rate = [&] {
    ScalarAdvectionDg op(mesh, 2,
                         [](Vec3 x) { return ScalarAdvectionDg::Coefficients{{1 + x[1], 0, 0}, .01}; },
                         {{"xmin", periodic}, {"xmax", periodic}});
    Vector rate(u.size());
    op.residual(u, 0, rate);
    auto avg = op.means(rate);
    double mass = 0;
    for (Index c = 0; c < avg.size(); ++c)
      mass += avg[c] * mesh.cells[c].volume;
    CHECK(std::abs(mass) < 1e-12);
    auto constant = op.project([](Vec3) { return 1.; });
    Vector zero(u.size());
    op.residual(constant, 0, zero);
    CHECK(magnitude(zero) < 1e-10);
    mesh.points[0].velocity[0] = 1;
    expect_error([&] { op.residual(u, 0, zero); });
    mesh.points[0].velocity = {};
    return rate;
  };
  auto first = periodic_rate();
  for (auto &f : mesh.faces)
    if (f.boundary == "xmax")
      std::ranges::reverse(f.vertices);
  mesh.rebuild_geometry();
  auto second = periodic_rate();
  for (Index i = 0; i < first.size(); ++i)
    CHECK(close(first[i], second[i], 1e-11));
}

static void test_high_order_simplex() {
  constexpr double pi = std::numbers::pi;
  auto exact = [](Vec3 x) { return std::sin(pi * x[0]) * std::sin(pi * x[1]); };
  double previous = 0;
  for (Index n : {4, 8, 16}) {
    auto mesh = triangle_grid(n, true);
    SimplexDiffusionFem fem(mesh, 1, [&](Vec3 x) { return 2 * pi * pi * exact(x); });
    auto [matrix, rhs] = fem.dirichlet_system({{"unmarked", exact}});
    Vector solution(fem.size());
    CHECK(cg(matrix, rhs, solution, Jacobi(matrix), 1e-12, 500).converged);
    double error = 0;
    auto values = [&](Index cell) {
      Vector result;
      for (auto i : mesh.cells[cell].vertices)
        result.push_back(solution[i]);
      return result;
    };
    for (Index c = 0; c < mesh.cells.size(); ++c) {
      SimplexElement e(mesh, c, 2);
      auto u = values(c);
      e.integrate(7, [&](const IntegrationPoint &q) {
        double diff = e.evaluate(u, q.reference) - exact(q.position);
        error += q.weight * diff * diff;
      });
    }
    error = std::sqrt(error);
    std::cout << "P2 L2 error " << n << ' ' << error << '\n';
    if (previous)
      CHECK(std::log2(previous / error) > 2.8);
    previous = error;
    bool permuted = false;
    for (auto f : mesh.faces)
      if (f.neighbor) {
        SimplexElement a(mesh, f.owner, 2), b(mesh, *f.neighbor, 2);
        for (int flip = 0; flip < 2; ++flip) {
          auto left = a.trace_nodes(f), right = b.trace_nodes(f);
          permuted |= left != right;
          CHECK(left.size() == 3 && right.size() == 3);
          for (Index i = 0; i < 3; ++i)
            CHECK(mesh.cells[f.owner].vertices[left[i]] == mesh.cells[*f.neighbor].vertices[right[i]]);
          auto l = a.face_points(f, 5), r = b.face_points(f, 5);
          CHECK(l.size() == r.size() && !l.empty());
          for (Index i = 0; i < l.size(); ++i) {
            CHECK(norm(l[i].position - r[i].position) < 1e-13 && norm(l[i].normal + r[i].normal) < 1e-13);
            CHECK(close(a.evaluate(values(f.owner), l[i].reference),
                        b.evaluate(values(*f.neighbor), r[i].reference), 1e-12));
          }
          std::ranges::reverse(f.vertices);
        }
      }
    CHECK(permuted);
  }
  auto mesh = triangle_grid(1, false);
  SimplexElement e(mesh, 0, 2);
  Vector u;
  for (auto x : e.nodes())
    u.push_back(x[0] * x[1]);
  CHECK(close(e.evaluate(u, {.25, .5, 0}), .125));
  mesh.rebuild_geometry();
  try {
    e.evaluate(u, {});
    CHECK(false);
  } catch (const Error &) {
  }
}

static void test_p1_fem() {
  auto path = std::filesystem::temp_directory_path() / "flotelle_fem.msh";
  {
    std::ofstream out(path);
    out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n9\n";
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i)
        out << 1 + j * 3 + i << ' ' << 0.5 * static_cast<double>(i) << ' ' << 0.5 * static_cast<double>(j)
            << " 0\n";
    out << "$EndNodes\n$Elements\n8\n";
    Index id = 1;
    for (Index j = 0; j < 2; ++j)
      for (Index i = 0; i < 2; ++i) {
        Index a = 1 + j * 3 + i, b = a + 1, d = a + 3, c = d + 1;
        out << id++ << " 2 0 " << a << ' ' << b << ' ' << c << '\n';
        out << id++ << " 2 0 " << a << ' ' << c << ' ' << d << '\n';
      }
    out << "$EndElements\n";
  }
  auto mesh = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  P1DiffusionFem fem(mesh, 2);
  auto exact = [](Vec3 x) { return x[0] + 2 * x[1]; };
  auto [matrix, rhs] = fem.dirichlet_system({{"unmarked", exact}});
  Vector solution(mesh.points.size(), 0);
  Jacobi preconditioner(matrix);
  auto info = cg(matrix, rhs, solution, preconditioner, 1e-12, 100);
  CHECK(info.converged);
  for (Index vertex = 0; vertex < solution.size(); ++vertex)
    CHECK(close(solution[vertex], exact(mesh.points[vertex].current)));
  Vector residual(solution.size());
  fem.residual(solution, 0, residual);
  CHECK(std::abs(residual[4]) < 1e-10);

  path = std::filesystem::temp_directory_path() / "flotelle_fem_3d.msh";
  {
    std::ofstream out(path);
    out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n"
           "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 0.25 0.25 0.25\n"
           "$EndNodes\n$Elements\n4\n"
           "1 4 0 5 2 3 4\n2 4 0 1 5 3 4\n3 4 0 1 2 5 4\n4 4 0 1 2 3 5\n"
           "$EndElements\n";
  }
  auto tetra = Mesh::from_gmsh(path.string());
  std::filesystem::remove(path);
  P1DiffusionFem fem3d(tetra, 1);
  auto exact3d = [](Vec3 x) { return x[0] + 2 * x[1] - x[2]; };
  auto [matrix3d, rhs3d] = fem3d.dirichlet_system({{"unmarked", exact3d}});
  Vector solution3d(tetra.points.size(), 0);
  Jacobi preconditioner3d(matrix3d);
  auto info3d = cg(matrix3d, rhs3d, solution3d, preconditioner3d, 1e-12, 100);
  CHECK(info3d.converged);
  for (Index vertex = 0; vertex < solution3d.size(); ++vertex)
    CHECK(close(solution3d[vertex], exact3d(tetra.points[vertex].current)));
}

static void test_elasticity() {
  LinearElasticity material;
  material.young = 10;
  material.poisson = 0.25;
  for (auto mesh : {Mesh::cartesian(6, 4), Mesh::cartesian_3d(4, 3, 2)}) {
    Index dimension = static_cast<Index>(mesh.dimension);
    ElasticityFem solid(mesh, material, 2, {}, {{"xmax", [](const Face &) { return Vec3{1, 0, 0}; }}});
    auto roller = [](Index fixed_axis) {
      return [fixed_axis](Vec3, Index axis) -> std::optional<double> {
        if (axis == fixed_axis)
          return 0;
        return {};
      };
    };
    std::map<std::string, ElasticityFem::Displacement> conditions{{"xmin", roller(0)}, {"ymin", roller(1)}};
    if (dimension == 3)
      conditions.emplace("zmin", roller(2));
    auto [matrix, load] = solid.static_system(solid.constraints(conditions));
    Vector displacement(matrix.n);
    auto solved = cg(matrix, load, displacement, Jacobi(matrix), 1e-12, 500);
    CHECK(solved.converged);
    double longitudinal = dimension == 2 ? 0.09375 : 0.1;
    double transverse = dimension == 2 ? -0.03125 : -0.025;
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex)
      for (Index axis = 0; axis < dimension; ++axis)
        CHECK(close(displacement[vertex * dimension + axis],
                    (axis == 0 ? longitudinal : transverse) * mesh.points[vertex].current[axis]));
    auto stress = solid.stress(displacement);
    for (Index point = 0; point < stress.entities(); ++point)
      for (Index component = 0; component < stress.components(); ++component)
        CHECK(close(stress.value(point, component), component == 0 ? 1 : 0));
    Vector state(solid.size()), rate(solid.size());
    std::copy(displacement.begin(), displacement.end(), state.begin());
    CHECK(close(solid.energy(state), -0.5 * longitudinal));
    solid.residual(state, 0, rate);
    Vec3 resultant{};
    for (Index row = 0; row < matrix.n; ++row)
      resultant[row % dimension] += rate[matrix.n + row] * solid.lumped_mass()[row / dimension];
    CHECK(close(norm(resultant - Vec3{1, 0, 0}), 0));
    ElasticityFem free_body(mesh, material, 2);
    std::fill(state.begin(), state.end(), 0);
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex) {
      state[vertex * dimension] = -mesh.points[vertex].current[1];
      state[vertex * dimension + 1] = mesh.points[vertex].current[0];
      state[matrix.n + vertex * dimension] = 3;
    }
    free_body.residual(state, 0, rate);
    CHECK(close(free_body.energy(state), 9));
    for (Index row = 0; row < matrix.n; ++row) {
      CHECK(close(rate[row], state[matrix.n + row]));
      CHECK(close(rate[matrix.n + row], 0));
    }
  }
}

static void test_nonlinear_solid() {
  NeoHookean rubber;
  rubber.shear = 2;
  rubber.lambda = 3;
  double stretch = 1.25;
  double traction = 2 * (stretch - 1 / stretch) + 3 * std::log(stretch) / stretch;
  auto axial = [](Vec3 position, Index axis) -> std::optional<double> {
    if (axis != 0 || position[0] == 0)
      return 0;
    return {};
  };
  for (auto mesh : {Mesh::cartesian(2, 1), Mesh::cartesian_3d(2, 1, 1)}) {
    Index dimension = static_cast<Index>(mesh.dimension);
    NonlinearSolidFem solid(mesh, rubber, {}, {{"xmax", [=](const Face &) { return Vec3{traction, 0, 0}; }}});
    auto dofs = solid.constraints({{"ymin", axial}, {"ymax", axial}});
    dofs.ordering.resize(solid.size());
    dofs.masters.resize(solid.size());
    std::map<double, Index> sections;
    for (Index row = 0; row < solid.size(); ++row) {
      dofs.ordering[row] = solid.size() - row - 1;
      if (row % dimension == 0) {
        auto [root, inserted] = sections.emplace(mesh.points[row / dimension].current[0], row);
        if (!inserted)
          dofs.masters[row] = root->second;
      }
    }
    Vector displacement(solid.size());
    CHECK(solid.solve(dofs, displacement, 1).converged);
    for (Index row = 0; row < solid.size(); ++row)
      CHECK(close(displacement[row], row % dimension == 0 ? 0.25 * mesh.points[row / dimension].current[0] : 0));
    auto stress = solid.trial_stress(displacement, 1);
    CHECK(stress.name() == "first_piola" && stress.entities() == solid.quadrature().size());
    for (Index point = 0; point < stress.entities(); ++point) {
      CHECK(close(stress.value(point, 0), traction));
      CHECK(close(stress.value(point, 4), 3 * std::log(stretch)));
    }
    auto force = solid.internal_force(displacement, 1);
    Vec3 resultant{};
    double reaction = 0;
    for (Index row = 0; row < solid.size(); ++row) {
      resultant[row % dimension] += force[row];
      if (row % dimension == 0 && mesh.points[row / dimension].current[0] == 0)
        reaction += force[row];
    }
    CHECK(close(norm(resultant), 0) && close(reaction, -traction));
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex) {
      auto position = mesh.points[vertex].current;
      displacement[dimension * vertex] = -position[1] - position[0];
      displacement[dimension * vertex + 1] = position[0] - position[1];
    }
    CHECK(close(magnitude(solid.internal_force(displacement, 1)), 0));
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex) {
      displacement[dimension * vertex] = -2 * mesh.points[vertex].current[0];
      displacement[dimension * vertex + 1] = 0;
    }
    expect_error([&] { solid.internal_force(displacement, 1); });
  }

  auto mesh = Mesh::cartesian(2, 1);
  J2Plasticity metal;
  metal.shear = 2;
  metal.bulk = 5;
  metal.hardening = 2;
  NonlinearSolidFem plastic(mesh, metal, {}, {{"xmax", [](const Face &) { return Vec3{37.0 / 6, 0, 0}; }}});
  auto dofs = plastic.constraints({{"ymin", axial}, {"ymax", axial}});
  Vector displacement(plastic.size());
  CHECK(plastic.solve(dofs, displacement, 1).converged);
  for (Index point = 0; point < plastic.quadrature().size(); ++point)
    CHECK(close(plastic.history().at(point).internal_variables[6], 0.375));
  auto original = displacement;
  auto history = plastic.history().at(0).internal_variables;
  NonlinearOptions limited;
  limited.max_iterations = 1;
  limited.damping = 0.5;
  CHECK(!plastic.solve(dofs, displacement, 1, 2, limited).converged);
  CHECK(displacement == original && plastic.history().at(0).internal_variables == history);
  expect_error([&] { plastic.solve(dofs, displacement, 0); });
  CHECK(displacement == original && plastic.history().at(0).internal_variables == history);
  CHECK(plastic.solve(dofs, displacement, 1, 0.9).converged);
  CHECK(close(plastic.history().at(0).internal_variables[6], 0.375));
  for (Index vertex = 0; vertex < mesh.points.size(); ++vertex)
    CHECK(close(displacement[2 * vertex], (1 - 3.7 / 46) * mesh.points[vertex].current[0]));

  NonlinearSolidFem viscous(mesh, MaxwellSolid{});
  auto shear = [](Vec3 position, Index axis) { return axis == 0 ? 0.2 * position[1] : 0.0; };
  auto held = viscous.constraints({{"ymin", shear}, {"ymax", shear}});
  CHECK(viscous.solve(held, displacement, 1).converged);
  auto trial = viscous.trial_stress(displacement, 1);
  CHECK(close(trial.value(0, 1), 0.2 * std::exp(-2.0)));
  CHECK(close(viscous.history().at(0).internal_variables[1], -0.1 * std::expm1(-1.0)));
  CHECK(viscous.solve(held, displacement, 1).converged);
  CHECK(close(viscous.history().at(0).internal_variables[1], -0.1 * std::expm1(-2.0)));
}

static double vibration_error(Index steps) {
  auto mesh = Mesh::cartesian(1, 1);
  J2Plasticity elastic;
  elastic.bulk = 2.0 / 3;
  NonlinearSolidFem bar(mesh, elastic);
  auto support = [](Vec3 position, Index axis) -> std::optional<double> {
    if (axis != 0 || position[0] == 0)
      return 0;
    return {};
  };
  auto dofs = bar.constraints({{"xmin", support}, {"xmax", support}});
  Vector state(bar.dynamic_size());
  for (Index row = 0; row < bar.size(); ++row)
    if (!dofs.fixed_values[row])
      state[row] = 0.1;
  double step = 1.0 / static_cast<double>(steps);
  for (Index iteration = 0; iteration < steps; ++iteration)
    CHECK(bar.backward_euler_step(dofs, state, step).converged);
  double error = 0;
  for (Index row = 0; row < bar.size(); ++row)
    if (!dofs.fixed_values[row]) {
      double position_error = state[row] - 0.1 * std::cos(2.0);
      double speed_error = state[row + bar.size()] + 0.2 * std::sin(2.0);
      error += position_error * position_error + speed_error * speed_error;
    }
  return std::sqrt(error);
}

static void test_nonlinear_dynamics() {
  double coarse = vibration_error(20), fine = vibration_error(40);
  CHECK(fine < coarse / 1.85 && fine < 0.015);
  for (const auto &mesh : {Mesh::cartesian(1, 1), Mesh::cartesian_3d(1, 1, 1)}) {
    Index dimension = static_cast<Index>(mesh.dimension);
    NonlinearSolidFem free_body(mesh, NeoHookean{}, [](Vec3) { return Vec3{4, -2, 1}; }, {}, 2, 2);
    auto unconstrained = free_body.constraints({});
    Vector state(free_body.dynamic_size());
    Vec3 expected_speed{}, expected_position{}, acceleration{2, -1, 0.5};
    for (double step : {0.1, 0.2, 0.05}) {
      CHECK(free_body.backward_euler_step(unconstrained, state, step).converged);
      expected_speed = expected_speed + step * acceleration;
      expected_position = expected_position + step * expected_speed;
      for (Index row = 0; row < free_body.size(); ++row) {
        CHECK(close(state[row], expected_position[row % dimension]));
        CHECK(close(state[row + free_body.size()], expected_speed[row % dimension]));
      }
    }

    double stretch = 1.1, step = 0.25;
    double traction = stretch + (std::log(stretch) - 1) / stretch + (stretch - 1) / (step * step);
    auto pull = [traction](const Face &) { return Vec3{traction, 0, 0}; };
    NonlinearSolidFem bar(mesh, NeoHookean{}, {}, {{"xmax", pull}}, 2, 2);
    auto support = [](Vec3 position, Index axis) -> std::optional<double> {
      if (axis != 0)
        return 0;
      if (position[0] == 0)
        return 0.125;
      return {};
    };
    auto dofs = bar.constraints({{"xmin", support}, {"xmax", support}});
    dofs.masters.resize(bar.size());
    dofs.ordering.resize(bar.size());
    std::optional<Index> master;
    std::fill(state.begin(), state.end(), 0);
    for (Index row = 0; row < bar.size(); ++row) {
      dofs.ordering[row] = bar.size() - row - 1;
      if (row % dimension == 0) {
        state[row] = 0.125;
        if (!dofs.fixed_values[row]) {
          if (master)
            dofs.masters[row] = *master;
          else
            master = row;
        }
      }
    }
    auto info = bar.backward_euler_step(dofs, state, step);
    CHECK(info.converged && info.iterations > 0);
    for (Index row = 0; row < bar.size(); ++row) {
      bool moving = !dofs.fixed_values[row];
      CHECK(close(state[row], moving ? 0.225 : *dofs.fixed_values[row]));
      CHECK(close(state[bar.size() + row], moving ? 0.4 : 0));
    }
    auto invalid = state;
    invalid[bar.size() + *master] = 0;
    expect_error([&] { bar.backward_euler_step(dofs, invalid, step); });
    invalid = state;
    invalid[bar.size() + 1] = 1;
    expect_error([&] { bar.backward_euler_step(dofs, invalid, step); });
    expect_error([&] { bar.backward_euler_step(dofs, state, 0); });
    expect_error([&] { bar.backward_euler_step(dofs, std::span(state).first(bar.size()), step); });
    expect_error([&] { NonlinearSolidFem bad(mesh, NeoHookean{}, {}, {}, 2, -1); });
  }
}

static void test_dynamic_history() {
  auto mesh = Mesh::cartesian(2, 1);
  auto support = [](Vec3 position, Index axis) -> std::optional<double> {
    if (position[0] == 0 || axis != 0)
      return 0;
    return {};
  };
  std::map<std::string, SolidFem::Traction> loads{{"xmax", [](const Face &) { return Vec3{5, 0, 0}; }}};
  for (NonlinearSolidFem::Model model : std::array<NonlinearSolidFem::Model, 2>{std::make_shared<J2Plasticity>(), std::make_shared<MaxwellSolid>()}) {
    NonlinearSolidFem solid(mesh, model, {}, loads);
    auto dofs = solid.constraints({{"ymin", support}, {"ymax", support}});
    Vector state(solid.dynamic_size());
    CHECK(solid.backward_euler_step(dofs, state, 0.4).converged);
    auto last = solid.quadrature().size() - 1;
    CHECK(magnitude(solid.history().at(last).internal_variables) > 1e-6);
    Checkpoint checkpoint{mesh, state, 0.4};
    auto field = solid.history_field();
    checkpoint.fields.add(std::make_unique<Field<double>>(field));
    auto path = std::filesystem::temp_directory_path() / "flotelle_dynamic.chk";
    save_checkpoint(path.string(), checkpoint);
    auto saved = load_checkpoint(path.string());
    std::filesystem::remove(path);
    NonlinearSolidFem restarted(saved.mesh, model, {}, loads);
    restarted.restore_history(saved.fields.at(field.name()));
    NonlinearOptions limited;
    limited.damping = 0.5;
    limited.max_iterations = 1;
    CHECK(!solid.backward_euler_step(dofs, state, 0.2, 3, limited).converged);
    limited.monitor = [](Index, double) { throw Error("cancelled solid step"); };
    expect_error([&] { solid.backward_euler_step(dofs, state, 0.2, 3, limited); });
    CHECK(state == saved.state);
    for (Index point = 0; point < field.entities(); ++point)
      CHECK(solid.history().at(point).internal_variables == restarted.history().at(point).internal_variables);
    auto old = state;
    CHECK(solid.backward_euler_step(dofs, state, 0.1, 0.25).converged);
    CHECK(restarted.backward_euler_step(dofs, saved.state, 0.1, 0.25).converged);
    CHECK(state == saved.state);
    for (Index point = 0; point < field.entities(); ++point)
      CHECK(solid.history().at(point).internal_variables == restarted.history().at(point).internal_variables);
    NonlinearSolidFem reference(mesh, model, {}, loads);
    reference.restore_history(field);
    auto force = reference.internal_force(std::span(state).first(solid.size()), 0.1);
    for (Index row = 0; row < solid.size(); ++row) {
      double speed = state[solid.size() + row];
      CHECK(close(state[row], old[row] + 0.1 * speed));
      if (!dofs.fixed_values[row]) {
        double inertia = solid.lumped_mass()[row / 2] * (speed - old[solid.size() + row]) / 0.1;
        CHECK(close(inertia + force[row], 0.25 * solid.load()[row]));
      }
    }
  }
}

static void test_solid_restart() {
  for (NonlinearSolidFem::Model model : std::array<NonlinearSolidFem::Model, 2>{std::make_shared<J2Plasticity>(), std::make_shared<MaxwellSolid>()}) {
    auto mesh = Mesh::cartesian(3, 1);
    NonlinearSolidFem solid(mesh, model);
    auto impose = [](double scale) {
      return [scale](Vec3 position, Index axis) {
        return axis == 0 ? scale * position[0] * position[1] : 0.0;
      };
    };
    Vector displacement(solid.size());
    auto loaded = solid.constraints({{"ymin", impose(1)}, {"ymax", impose(1)}});
    CHECK(solid.solve(loaded, displacement, 0.25).converged);
    Checkpoint checkpoint{mesh, displacement, 0.25};
    auto field = solid.history_field();
    checkpoint.fields.add(std::make_unique<Field<double>>(field));
    auto path = std::filesystem::temp_directory_path() / "flotelle_solid.chk";
    save_checkpoint(path.string(), checkpoint);
    auto saved = load_checkpoint(path.string());
    std::filesystem::remove(path);
    NonlinearSolidFem restarted(saved.mesh, model);
    restarted.restore_history(saved.fields.at(field.name()));
    auto last = field.entities() - 1;
    field.value(0, 0) += 1;
    field.value(last, 1) = std::numeric_limits<double>::quiet_NaN();
    expect_error([&] { restarted.restore_history(field); });
    auto different = Mesh::cartesian(1, 3);
    NonlinearSolidFem wrong_mesh(different, model);
    expect_error([&] { wrong_mesh.restore_history(saved.fields.at(field.name())); });
    auto refined = Mesh::cartesian(5, 2);
    NonlinearSolidFem projected(refined, model, {}, {}, 4);
    projected.project_history(solid);
    auto migrated = projected.history_field();
    auto original = solid.history_field();
    for (Index component = 0; component < original.components() - 4; ++component) {
      double before = 0, after = 0;
      for (Index cell = 0; cell < mesh.cells.size(); ++cell)
        before += solid.quadrature().integrate(original, cell, component);
      for (Index cell = 0; cell < refined.cells.size(); ++cell)
        after += projected.quadrature().integrate(migrated, cell, component);
      CHECK(close(before, after, 1e-11));
    }
    NonlinearSolidFem incompatible(mesh, dynamic_cast<const J2Plasticity *>(model.get())
      ? NonlinearSolidFem::Model{std::make_shared<MaxwellSolid>()} : std::make_shared<J2Plasticity>());
    expect_error([&] { projected.project_history(incompatible); });
    auto unchanged = projected.history_field();
    CHECK(std::ranges::equal(migrated.values(), unchanged.values()));
    auto unloaded = solid.constraints({{"ymin", impose(0.2)}, {"ymax", impose(0.2)}});
    CHECK(solid.solve(unloaded, displacement, 0.5).converged);
    CHECK(restarted.solve(unloaded, saved.state, 0.5).converged);
    CHECK(saved.state == displacement);
    for (Index point = 0; point < field.entities(); ++point)
      CHECK(solid.history().at(point).internal_variables == restarted.history().at(point).internal_variables);
    CHECK(solid.internal_force(displacement, 0.1) == restarted.internal_force(saved.state, 0.1));
  }
}

static double elasticity_error(Index resolution) {
  auto mesh = Mesh::cartesian(resolution, resolution);
  LinearElasticity material;
  material.young = 2;
  material.poisson = 0;
  auto exact = [](Vec3 position) {
    return std::sin(std::numbers::pi * position[0]) * std::sin(std::numbers::pi * position[1]);
  };
  auto body = [&](Vec3 position) {
    double pi = std::numbers::pi;
    return Vec3{3 * pi * pi * exact(position), -pi * pi * std::cos(pi * position[0]) * std::cos(pi * position[1]), 0};
  };
  ElasticityFem solid(mesh, material, 1, body);
  auto zero = [](Vec3, Index) { return 0.0; };
  auto fixed = solid.constraints({{"xmin", zero}, {"xmax", zero}, {"ymin", zero}, {"ymax", zero}});
  auto [matrix, load] = solid.static_system(fixed);
  Vector solution(matrix.n);
  CHECK(cg(matrix, load, solution, Jacobi(matrix), 1e-12, 500).converged);
  double error = 0;
  for (Index cell = 0; cell < mesh.cells.size(); ++cell)
    for (const auto &point : solid.quadrature().points(cell)) {
      auto shapes = evaluate_shape_functions(mesh.cells[cell].type, point.reference);
      Vec3 value{};
      for (Index basis = 0; basis < shapes.size(); ++basis)
        for (Index axis = 0; axis < 2; ++axis)
          value[axis] += shapes[basis].value * solution[2 * mesh.cells[cell].vertices[basis] + axis];
      value[0] -= exact(point.position);
      error += point.weight * dot(value, value);
    }
  return std::sqrt(error);
}

static void test_coupling_monitor() {
  struct Exchange : CouplingExchange {
    double value;
    explicit Exchange(double x) : value(x) {}
    double transfer(Zone &, Zone &) override { return value; }
  };
  Zone first, second;
  Exchange ab(0.3), ba(0.2);
  auto result = partitioned_coupling(first, second, ab, ba, 0.1, 3);
  CHECK(!result.converged);
  CHECK(result.iterations == 3);
  CHECK(close(result.residual, 0.3));
  PluginHost host;
  auto algorithm = host.catalog().coupling_algorithms().create("partitioned");
  CHECK(algorithm->advance(first, second, ab, ba, 0.4, 3).converged);

  auto fluid_mesh = Mesh::cartesian(4, 4);
  auto solid_mesh = Mesh::cartesian(2, 2, 1, {1, 0, 0}, {2, 1, 1});
  FsiCoupler fsi(fluid_mesh, "xmax", solid_mesh, "xmin");
  Field<double> fluid_displacement("fluid_d", Location::face, FieldRole::primary, fluid_mesh.faces.size(), 1);
  Field<double> fluid_traction("fluid_t", Location::face, FieldRole::auxiliary, fluid_mesh.faces.size(), 1);
  Field<double> solid_displacement("solid_d", Location::face, FieldRole::primary, solid_mesh.faces.size(), 1);
  Field<double> solid_traction("solid_t", Location::face, FieldRole::auxiliary, solid_mesh.faces.size(), 1);
  auto fluid_solver = [](const Field<double> &displacement, Field<double> &traction) {
    for (Index face = 0; face < traction.entities(); ++face)
      traction.value(face, 0) = 1 - 0.5 * displacement.value(face, 0);
  };
  auto solid_solver = [](const Field<double> &traction, Field<double> &displacement) {
    for (Index face = 0; face < displacement.entities(); ++face)
      displacement.value(face, 0) = 0.25 * traction.value(face, 0);
  };
  auto coupling = fsi.iterate(fluid_displacement, fluid_traction, solid_displacement, solid_traction,
                              fluid_solver, solid_solver, 0.8, 1e-10, 100);
  CHECK(coupling.converged);
  CHECK(coupling.residual < 1e-10);
  for (Index face = 0; face < fluid_mesh.faces.size(); ++face)
    if (fluid_mesh.faces[face].boundary == "xmax")
      CHECK(close(fluid_displacement.value(face, 0), 2.0 / 9.0, 1e-9));
  Field<double> solid_velocity("solid_v", Location::face, FieldRole::auxiliary, solid_mesh.faces.size(), 1);
  Field<double> fluid_velocity("fluid_v", Location::face, FieldRole::auxiliary, fluid_mesh.faces.size(), 1);
  for (Index face = 0; face < solid_mesh.faces.size(); ++face)
    if (solid_mesh.faces[face].boundary == "xmin")
      solid_velocity.value(face, 0) = 3;
  fsi.transfer_velocity(solid_velocity, fluid_velocity);
  for (Index face = 0; face < fluid_mesh.faces.size(); ++face)
    if (fluid_mesh.faces[face].boundary == "xmax")
      CHECK(close(fluid_velocity.value(face, 0), 3));
}

static void test_deforming_fsi() {
  for (int dimension : {2, 3}) {
    auto chamber = Mesh::cartesian(3, 4, 1, {}, {1, 1, 1}, dimension);
    auto structure = Mesh::cartesian(2, 4, 1, {1, 0, 0}, {2, 1, 1}, dimension);
    LinearElasticity material;
    material.young = 40;
    ElasticityFem solid(structure, material, 2);
    auto fixed = [](Vec3, Index) { return 0.0; };
    auto supports = solid.constraints({{"xmax", fixed}, {"ymin", fixed}, {"ymax", fixed}});
    if (dimension == 3)
      for (Index vertex = 0; vertex < structure.points.size(); ++vertex)
        supports.fixed_values[3 * vertex + 2] = 0;
    Euler gas;
    Vector state, motion(solid.size());
    for (const auto &cell : chamber.cells) {
      auto local = gas.conservative(1, {}, 1 + cell.center[1], dimension);
      state.insert(state.end(), local.begin(), local.end());
    }
    double time = 0;
    PlanarFsiOptions controls{"xmax", "xmin"};
    auto advance = [&] { return advance_deforming_fsi(chamber, gas, state, solid, supports, motion, time, 0.01, controls); };
    auto initial = volume_integral(chamber, state, gas.variables(dimension));
    for (Index step = 0; step < 4; ++step) {
      auto info = advance();
      CHECK(info.converged && info.iterations > 1);
      auto totals = volume_integral(chamber, state, gas.variables(dimension));
      CHECK(close(initial[0], totals[0], 1e-12));
      CHECK(close(initial.back(), totals.back() + solid.energy(motion), 1e-10));
    }
    double peak = 0;
    for (const auto &point : chamber.points)
      if (point.reference[0] == 1) {
        if (point.reference[1] == 0 || point.reference[1] == 1)
          CHECK(point.current == point.reference);
        peak = std::max(peak, point.current[0] - 1);
      }
    CHECK(peak > 1e-4);
    auto previous = state, before = motion;
    controls.max_iterations = 1;
    CHECK(!advance().converged);
    CHECK(state == previous && before == motion && close(time, 0.04));
    controls.solid_boundary = "absent";
    expect_error(advance);
  }
}
static void test_planar_fsi() {
  Euler gas;
  LinearElasticity material;
  material.young = 30;
  material.poisson = 0.2;
  for (int dimension : {2, 3}) {
    bool right = dimension == 2;
    auto chamber = Mesh::cartesian(4, 3, 1, {}, {1, 1, 1}, dimension);
    double offset = right ? 1 : -1;
    auto structure = Mesh::cartesian(2, 2, 1, {offset, 0, 0}, {offset + 1, 1, 1}, dimension);
    ElasticityFem solid(structure, material, 2);
    auto fixed = [](Vec3, Index) { return 0.0; };
    auto supports = solid.constraints({{right ? "xmax" : "xmin", fixed}});
    Vector state, motion(solid.size());
    for (const auto &cell : chamber.cells) {
      auto initial = gas.conservative(1, {}, 1 + 0.1 * cell.center[1], dimension);
      state.insert(state.end(), initial.begin(), initial.end());
    }
    double time = 0, dt = 0.01;
    auto variables = gas.variables(dimension);
    auto totals = volume_integral(chamber, state, variables);
    PlanarFsiOptions controls{right ? "xmax" : "xmin", right ? "xmin" : "xmax"};
    auto step = [&] { return advance_planar_fsi(chamber, gas, state, solid, supports, motion, time, dt, controls); };
    for (Index iteration = 0; iteration < 8; ++iteration) {
      auto result = step();
      CHECK(result.converged && result.iterations > 1 && result.residual <= controls.tolerance);
      CHECK(close(time, (iteration + 1) * dt));
      auto current = volume_integral(chamber, state, variables);
      CHECK(close(current[0], totals[0], 1e-12));
      CHECK(close(current.back() + solid.energy(motion), totals.back(), 1e-11));
      CHECK(solid.energy(motion) > 0 && current.back() < totals.back());
      double interface_position = right ? 1 : 0;
      for (Index vertex = 0; vertex < structure.points.size(); ++vertex)
        if (structure.points[vertex].reference[0] == interface_position) {
          double displacement = motion[dimension * vertex];
          CHECK(offset * displacement > 0);
          for (const auto &point : chamber.points)
            if (point.reference[0] == interface_position)
              CHECK(close(point.current[0], interface_position + displacement));
        }
    }
    auto before = chamber;
    auto previous = state, previous_motion = motion;
    double previous_time = time;
    controls.max_iterations = 1;
    CHECK(!step().converged);
    controls.solid_boundary = "absent";
    expect_error(step);
    CHECK(previous == state && previous_motion == motion && previous_time == time);
    for (Index vertex = 0; vertex < chamber.points.size(); ++vertex) {
      CHECK(before.points[vertex].current == chamber.points[vertex].current);
      CHECK(before.points[vertex].velocity == chamber.points[vertex].velocity);
    }
  }
}

static void test_convex_projection() {
  for (int dimension : {2, 3}) {
    auto shear = [](Mesh &mesh) {
      for (auto &point : mesh.points) {
        point.current[0] += 0.3 * point.current[1] + 0.2 * point.current[2];
        point.current[1] += 0.15 * point.current[2];
        point.reference = point.current;
      }
      mesh.rebuild_geometry();
    };
    auto source = Mesh::cartesian(3, 2, dimension == 2 ? 1 : 2);
    auto target = Mesh::cartesian(4, 3, dimension == 2 ? 1 : 3);
    Field<> data("q", Location::cell, FieldRole::primary, source.cells.size(), 2, 2, DataLayout::soa);
    Field<> reference("q", Location::cell, FieldRole::primary, target.cells.size(), 2, 2);
    auto result = reference;
    for (Index cell = 0; cell < source.cells.size(); ++cell)
      for (Index time : {0u, 1u}) {
        data.value(cell, 0, time) = 3;
        data.value(cell, 1, time) = std::sin(cell + 2 * time);
      }
    ConservativeCartesianTransfer(source, target).apply(data, reference);
    shear(source);
    shear(target);
    ConservativeCellTransfer(source, target).apply(data, result);
    auto mesh = source;
    auto first = data, second = data;
    second.values(1).back() = std::numeric_limits<double>::infinity();
    std::array fields{&first, &second};
    auto token = mesh.geometry_token();
    expect_error([&] { remesh_conservative(mesh, target, fields); });
    CHECK(!token.stale() && first.version() == 0 && second.version() == 0);
    second = data;
    remesh_conservative(mesh, target, fields);
    CHECK(token.stale());
    for (Index t : {0u, 1u}) {
      double old_sum = 0, new_sum = 0;
      for (Index i = 0; i < source.cells.size(); ++i)
        old_sum += source.cells[i].volume * data.value(i, 1, t);
      for (Index i = 0; i < mesh.cells.size(); ++i) {
        CHECK(close(first.value(i, 0, t), 3, 1e-12));
        new_sum += mesh.cells[i].volume * second.value(i, 1, t);
      }
      CHECK(close(old_sum, new_sum, 1e-12));
    }
    for (Index time : {0u, 1u})
      for (Index entry = 0; entry < reference.values().size(); ++entry)
        CHECK(close(reference.values(time)[entry], result.values(time)[entry], 1e-11));
    Field<> traction("load", Location::face, FieldRole::primary, source.faces.size(), 1);
    Field<> mapped("load", Location::face, FieldRole::primary, target.faces.size(), 1);
    double expected = 0, actual = 0;
    for (Index index = 0; index < source.faces.size(); ++index)
      if (source.faces[index].boundary == "xmax") {
        traction.value(index, 0) = 1 + index;
        expected += source.faces[index].area * traction.value(index, 0);
      }
    PluginHost host;
    auto projection = host.catalog().transfers().create_configured("conservative_interface",
        {{"source_boundary", "xmax"}, {"target_boundary", "xmax"}}, source, target);
    projection->apply(traction, mapped);
    for (Index index = 0; index < target.faces.size(); ++index)
      actual += target.faces[index].area * mapped.value(index, 0);
    CHECK(close(actual, expected, 1e-11));
    for (Mesh *grid : {&source, &target}) {
      for (auto &p : grid->points)
        p.current[0] += 0.13 * p.current[1];
      grid->rebuild_geometry();
    }
    auto old_version = mapped.version();
    expect_error([&] { projection->apply(traction, mapped); });
    CHECK(mapped.version() == old_version);
    ConservativeInterfaceTransfer moving(source, "xmax", target, "xmax");
    moving.apply(traction, mapped);
    expected = actual = 0;
    for (Index i = 0; i < source.faces.size(); ++i)
      expected += source.faces[i].area * traction.value(i, 0);
    for (Index i = 0; i < target.faces.size(); ++i)
      actual += target.faces[i].area * mapped.value(i, 0);
    CHECK(close(expected, actual, 1e-11));
    expect_error([&] { ConservativeInterfaceTransfer(source, "xmin", target, "xmax"); });
    for (auto &point : target.points)
      point.current[0] += 0.01;
    target.rebuild_geometry();
    expect_error([&] { ConservativeCellTransfer projection(source, target); });
  }
}

static void test_conservative_transfer() {
  auto source = Mesh::cartesian(4, 2);
  auto target = Mesh::cartesian(2, 1);
  Field<double> input("source", Location::cell, FieldRole::primary, source.cells.size(), 2, 2,
                      DataLayout::soa);
  Field<double> output("target", Location::cell, FieldRole::auxiliary, target.cells.size(), 2, 2);
  for (Index level = 0; level < 2; ++level)
    for (Index c = 0; c < source.cells.size(); ++c)
      for (Index q = 0; q < 2; ++q)
        input.value(c, q, level) = static_cast<double>(c + 1 + 10 * q + 100 * level);
  ConservativeCartesianTransfer transfer(source, target);
  transfer.apply(input, output);
  for (Index level = 0; level < 2; ++level)
    for (Index q = 0; q < 2; ++q) {
      double source_integral = 0, target_integral = 0;
      for (Index c = 0; c < source.cells.size(); ++c)
        source_integral += input.value(c, q, level) * source.cells[c].volume;
      for (Index c = 0; c < target.cells.size(); ++c)
        target_integral += output.value(c, q, level) * target.cells[c].volume;
      CHECK(close(source_integral, target_integral));
    }
  auto source3d = Mesh::cartesian_3d(2, 1, 1);
  auto target3d = Mesh::cartesian_3d(1, 1, 1);
  Field<double> input3d("source3d", Location::cell, FieldRole::primary, 2, 1);
  Field<double> output3d("target3d", Location::cell, FieldRole::primary, 1, 1);
  input3d.value(0, 0) = 2;
  input3d.value(1, 0) = 4;
  ConservativeCartesianTransfer(source3d, target3d).apply(input3d, output3d);
  CHECK(close(output3d.value(0, 0), 3));

  auto fluid = Mesh::cartesian(4, 4);
  auto solid = Mesh::cartesian(2, 2, 1, {1, 0, 0}, {2, 1, 1});
  Field<double> traction("traction", Location::face, FieldRole::auxiliary, fluid.faces.size(), 2, 2,
                         DataLayout::soa);
  Field<double> transferred("transferred", Location::face, FieldRole::auxiliary, solid.faces.size(), 2, 2);
  for (Index face = 0; face < fluid.faces.size(); ++face)
    if (fluid.faces[face].boundary == "xmax")
      for (Index level = 0; level < 2; ++level) {
        traction.value(face, 0, level) = fluid.faces[face].center[1] + 10 * level;
        traction.value(face, 1, level) = 2 * fluid.faces[face].center[1];
      }
  ConservativeInterfaceTransfer(fluid, "xmax", solid, "xmin").apply(traction, transferred);
  for (Index level = 0; level < 2; ++level) {
    double source_force = 0, target_force = 0;
    for (Index face = 0; face < fluid.faces.size(); ++face)
      if (fluid.faces[face].boundary == "xmax")
        source_force += traction.value(face, 0, level) * fluid.faces[face].area;
    for (Index face = 0; face < solid.faces.size(); ++face)
      if (solid.faces[face].boundary == "xmin") {
        target_force += transferred.value(face, 0, level) * solid.faces[face].area;
        CHECK(close(transferred.value(face, 0, level), solid.faces[face].center[1] + 10 * level));
      }
    CHECK(close(source_force, target_force));
  }
  auto fluid3d = Mesh::cartesian_3d(1, 2, 2);
  auto solid3d = Mesh::cartesian_3d(1, 1, 1, {1, 0, 0}, {2, 1, 1});
  Field<double> face_source("face_source", Location::face, FieldRole::auxiliary, fluid3d.faces.size(), 1);
  Field<double> face_target("face_target", Location::face, FieldRole::auxiliary, solid3d.faces.size(), 1);
  for (Index face = 0; face < fluid3d.faces.size(); ++face)
    if (fluid3d.faces[face].boundary == "xmax")
      face_source.value(face, 0) = fluid3d.faces[face].center[1] + fluid3d.faces[face].center[2];
  ConservativeInterfaceTransfer(fluid3d, "xmax", solid3d, "xmin").apply(face_source, face_target);
  for (Index face = 0; face < solid3d.faces.size(); ++face)
    if (solid3d.faces[face].boundary == "xmin")
      CHECK(close(face_target.value(face, 0), 1));
}

static void test_fvm_extension_points() {
  struct Flux final : EulerNumericalFlux {
    mutable Index calls = 0;
    Vector evaluate(const Euler &physics, std::span<const double> left, std::span<const double> right,
                    Vec3 normal, int dimension, double mesh_speed) const override {
      ++calls;
      return numerical_flux(physics, FluxKind::rusanov, left, right, normal, dimension, mesh_speed);
    }
  };
  struct Boundary final : BoundaryOperator {
    mutable Index calls = 0;
    void state(const Face &, std::span<const double> interior, double,
               std::span<double> exterior) const override {
      ++calls;
      std::copy(interior.begin(), interior.end(), exterior.begin());
    }
  };
  struct Reconstruction final : FaceReconstruction {
    mutable Index calls = 0;
    Vector reconstruct(const Mesh &, std::span<const double> state, Index components, Index cell,
                       const Face &, double, std::span<const Vec3>) const override {
      ++calls;
      Vector value(state.begin() + static_cast<std::ptrdiff_t>(cell * components),
                   state.begin() + static_cast<std::ptrdiff_t>((cell + 1) * components));
      value[0] = -1;
      return value;
    }
  };
  struct Preserve final : PositivityPreserver {
    mutable Index calls = 0;
    void enforce(std::span<const double> average, std::span<double> reconstructed) const override {
      ++calls;
      if (reconstructed[0] <= 0)
        std::copy(average.begin(), average.end(), reconstructed.begin());
    }
  };
  auto mesh = Mesh::cartesian(3, 2);
  Euler physics;
  auto custom_flux = std::make_shared<Flux>();
  auto custom_boundary = std::make_shared<Boundary>();
  auto custom_reconstruction = std::make_shared<Reconstruction>();
  auto preserver = std::make_shared<Preserve>();
  FvmOptions options;
  options.custom_flux = custom_flux;
  options.custom_reconstruction = custom_reconstruction;
  options.positivity_preserver = preserver;
  EulerFvm op(mesh, physics, options, {}, {{"xmin", custom_boundary}});
  auto primitive = physics.conservative(1, {0.2, 0, 0}, 1, 2);
  Vector state(op.size()), residual(state.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell)
    std::copy(primitive.begin(), primitive.end(), state.begin() + static_cast<std::ptrdiff_t>(4 * cell));
  op.residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-10);
  CHECK(custom_flux->calls == mesh.faces.size());
  CHECK(custom_boundary->calls == 2);
  CHECK(custom_reconstruction->calls > mesh.faces.size());
  CHECK(preserver->calls == custom_reconstruction->calls);
  PluginHost host;
  ModuleMetadata boundary_options;
  boundary_options.config_validators["boundary_mode"] = [](std::string_view mode) { return mode == "copy"; };
  host.catalog().boundaries().add_configured("test_boundary", [](const CaseParameters &settings, const Physics &) {
    CHECK(settings.at("boundary_mode") == "copy");
    return std::make_unique<Boundary>();
  }, boundary_options);
  host.catalog().positivity().add("test_preserver", [](const Physics &, int) { return std::make_unique<Preserve>(); });
  host.catalog().reconstructions().add("test_trace", [](const ReconstructionContext &) {
    return std::make_unique<Reconstruction>();
  });
  CaseParameters settings{{"case", "uniform"}, {"steps", "1"}, {"bc.xmin", "test_boundary"},
                          {"boundary_mode", "copy"}, {"reconstruction", "test_trace"}, {"positivity", "test_preserver"}};
  CHECK(run_case(host.catalog(), settings).steps == 1);
  settings["boundary_mode"] = "bad";
  expect_error([&] { run_case(host.catalog(), settings); });
  settings.erase("bc.xmin");
  settings["boundary_mode"] = "copy";
  expect_error([&] { run_case(host.catalog(), settings); });
}
static void test_mesh_revision() {
  auto mesh = Mesh::cartesian(4, 2), target = mesh;
  auto topology = mesh.topology_token();
  QuadratureLayout layout(mesh, GaussQuadrature{}, 2);
  ConservativeCellTransfer cells(mesh, target);
  ConservativeInterfaceTransfer faces(mesh, "xmin", target, "xmin");
  Field<> in("q", Location::cell, FieldRole::primary, 8, 1), out = in;
  Field<> fin("f", Location::face, FieldRole::primary, mesh.faces.size(), 1), fout = fin;
  mesh.points[1].current[0] += 0.01;
  mesh.rebuild_geometry();
  CHECK(!topology.stale());
  expect_error([&] { layout.points(0); });
  expect_error([&] { cells.apply(in, out); });
  expect_error([&] { faces.apply(fin, fout); });
  CHECK(!out.version() && !fout.version());
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  CHECK(topology.stale());
  QuadratureLayout before(target, GaussQuadrature{}, 2);
  target = Mesh::cartesian(2, 4);
  expect_error([&] { before.size(); });
}
static void test_runner_contracts() {
  struct Decay : SimulationCase {
    Index size() const override { return 1; }
    Vector initial_state() const override { return {1}; }
    void residual(std::span<const double> state, double, std::span<double> rate) const override {
      rate[0] = -state[0];
    }
    FieldRegistry output(std::span<const double>, double) const override { return {}; }
  } problem;
  struct FailedStep : TimeStepper {
    void advance(const SpatialOperator &, Vector &state, double &time, double dt) const override {
      time += dt;
      state[0] = -1;
      throw Error("trial failed");
    }
  } failed;
  auto rejects = [](auto action, std::string_view reason) {
    try { action(); } catch (const Error &error) {
      CHECK(std::string_view(error.what()).find(reason) != std::string_view::npos);
      return;
    }
    CHECK(false);
  };
  PluginHost host;
  auto &catalog = host.catalog();
  catalog.cases().add("decay", [](Mesh &, const CaseParameters &, bool) { return std::make_unique<Decay>(); });
  auto stepper = catalog.time_steppers().create("bdf2");
  const auto &history = catalog.time_steppers().metadata("bdf2");
  Checkpoint checkpoint;
  checkpoint.state = {1};
  advance_case(checkpoint, problem, *stepper, history, 1, 1, 0.1);
  CHECK(close(checkpoint.state[0], 1 / 1.1));
  auto first = checkpoint.state;
  rejects([&] { advance_case(checkpoint, problem, failed, history, 1, 1, 0.2); }, "trial failed");
  CHECK(checkpoint.state == first && checkpoint.previous_state == Vector{1});
  CHECK(checkpoint.steps == 1 && checkpoint.time == 0.1 && checkpoint.previous_dt == 0.1);
  advance_case(checkpoint, problem, *stepper, history, 1, 1, 0.2);
  CHECK(close(checkpoint.state[0], (3 * first[0] - 4.0 / 3) / (5.0 / 3 + 0.2)));
  checkpoint.previous_state.clear();
  rejects([&] { advance_case(checkpoint, problem, *stepper, history, 0, 1, 0.1); }, "history");
  auto invalid = [&](CaseParameters config, std::string_view reason) {
    config["steps"] = "0";
    rejects([&] { run_case(catalog, config); }, reason);
  };
  invalid({{"case", "decay"}}, "stable_step");
  int constructions = 0;
  catalog.cases().add("guarded", [&](Mesh &, const CaseParameters &, bool) {
    ++constructions;
    return std::make_unique<Decay>();
  });
  CaseParameters setup{{"case", "guarded"}, {"dt", "0.1"}, {"steps", "1"}};
  auto live = run_case(catalog, setup);
  auto saved = live.state;
  auto archive = catalog.archives().create(catalog.archive_format("guard.chk"));
  archive->write("guard.chk", live);
  setup["restart"] = "guard.chk";
  auto candidate = archive->read("guard.chk");
  candidate.previous_state.clear();
  archive->write("guard.chk", candidate);
  rejects([&] { live = run_case(catalog, setup); }, "restart history");
  candidate.identity["state_layout"] = "different";
  archive->write("guard.chk", candidate);
  rejects([&] { live = run_case(catalog, setup); }, "state_layout");
  candidate.identity.clear();
  archive->write("guard.chk", candidate);
  rejects([&] { live = run_case(catalog, setup); }, "missing restart identity");
  CHECK(constructions == 1 && live.state == saved && live.steps == 1 && live.time == 0.1);
  std::remove("guard.chk");
  invalid({{"case", "sod"}, {"discretization", "scalar_dg"}}, "layout");
  invalid({{"case", "advection"}, {"discretization", "scalar_dg"}, {"dg_limiter", "vertex"},
           {"integrator", "rk2"}}, "stage_callback");
  invalid({{"case", "diffusion"}, {"integrator", "local_time"}}, "local_step");
  invalid({{"case", "sod"}, {"integrator", "local_time"}, {"dt", "1"}}, "CFL");
  invalid({{"case", "sod"}, {"eos", "van_der_waals"}, {"flux", "roe"}}, "calorically_perfect");
  invalid({{"case", "sod"}, {"integrator", "bdf2"}, {"linear_solver", "cg"}}, "spd");
  invalid({{"case", "sod"}, {"integrator", "bdf2"}, {"preconditioner", "jacobi"}}, "assembled");
  invalid({{"case", "sod"}, {"linear_solver", "cg"}}, "unknown option");
  CHECK(run_case(catalog, {{"case", "uniform"}, {"eos", "van_der_waals"}, {"steps", "1"}}).steps == 1);
  for (auto method : {"backward_euler", "bdf2", "sdirk2"}) {
    auto result = run_case(catalog, {{"case", "decay"}, {"integrator", method}, {"dt", "0.01"},
                                     {"nonlinear_solver", "picard"}, {"steps", "2"}});
    CHECK(close(result.state[0], std::exp(-0.02), 2e-4));
  }
  auto serial = capability(Capability::serial), assembled = capability(Capability::assembled);
  auto variable = capability(Capability::variable_preconditioner);
  catalog.preconditioners().add("changing", [](const LinearOperator &, const Configuration &) {
    return std::make_unique<IdentityPreconditioner>();
  }, {serial | variable, assembled});
  auto issue = [&](CapabilitySet capabilities, const char *solver, const char *conditioner) {
    return linear_compatibility_issue(catalog, {capabilities}, solver, conditioner);
  };
  CHECK(issue(serial | assembled, "cg", "jacobi").find("spd") != std::string::npos);
  CHECK(issue(serial | assembled | capability(Capability::spd), "cg", "jacobi").empty());
  CHECK(!issue(serial | capability(Capability::matrix_free), "gmres", "jacobi").empty());
  CHECK(!issue(assembled | capability(Capability::distributed), "gmres", "jacobi").empty());
  CHECK(!issue(assembled | capability(Capability::device), "gmres", "jacobi").empty());
  CHECK(!issue(serial | assembled, "bicgstab", "changing").empty());
  CHECK(issue(serial | assembled, "gmres", "changing").empty());
}
static void test_extension_axes() {
  PluginHost host;
  auto &catalog = host.catalog();
  ModuleMetadata offered{capability(Capability::serial)}, required{0, capability(Capability::serial)};
  required.needs_tags.insert("test.feature");
  CHECK(compatibility_issue(offered, required).find("test.feature") != std::string::npos);
  offered.provides_tags = required.needs_tags;
  CHECK(compatibility_issue(offered, required).empty());
  required.needs |= capability(Capability::device);
  CHECK(!compatibility_issue(offered, required).empty());
  for (auto tag : {"bad", "test.", ".bad", "test..bad", "test.foo bar"}) {
    offered.provides_tags = {tag};
    expect_error([&] { catalog.physics().add("bad", [] { return std::make_unique<Euler>(); }, offered); });
    CHECK(!catalog.physics().contains("bad"));
  }
  CHECK(catalog.physics().describe("navier_stokes", {}).provides & capability(Capability::viscous));
  ModuleMetadata gradient;
  gradient.config_defaults["test_mode"] = "basic";
  gradient.refine = [](const CaseParameters &config, ModuleMetadata &description) {
    if (config.at("test_mode") == "extended") description.needs_tags.insert("test.extended");
  };
  catalog.gradients().add("conditional", [] { return make_gradient(GradientKind::green_gauss); }, gradient);
  CaseParameters selection{{"case", "uniform"}, {"gradient", "conditional"}, {"steps", "0"}};
  CHECK(!run_case(catalog, selection).state.empty());
  selection["test_mode"] = "extended";
  try {
    run_case(catalog, selection);
    CHECK(false);
  } catch (const Error &error) {
    CHECK(std::string(error.what()).find("test.extended") != std::string::npos);
  }
  catalog.execution_backends().add("misdeclared", [] { return std::make_unique<ExecutionBackend>(); },
                                   {capability(Capability::device)});
  catalog.execution_backends().add("missing_host", [] { return std::make_unique<ExecutionBackend>(); },
                                   {capability(Capability::serial)});
  expect_error([&] { run_case(catalog, {{"case", "uniform"}, {"backend", "missing_host"}, {"steps", "0"}}); });
  expect_error([&] { run_case(catalog, {{"case", "uniform"}, {"backend", "misdeclared"},
                                      {"integrator", "resident_rk2"}, {"dt", "0.001"}}); });
  auto mesh = Mesh::cartesian(1, 1, 1, {}, {1, 1, 1}, 2);
  auto amr = catalog.extension<AdaptationModels>().create("cartesian", mesh,
      [](Index, Index) { return AdaptMark::refine; }, 1);
  amr->adapt(mesh);
  CHECK(mesh.cells.size() == 4);
  auto patch = Mesh::cartesian(2, 2);
  auto connection = catalog.extension<OversetConnections>().create("cartesian", patch,
      [](const Cell &) { return OversetRole::fringe; }, [](const Cell &) { return OversetRole::active; });
  connection->update(mesh);
  CHECK(std::ranges::count(connection->roles(0), OversetRole::fringe) == 4);
  Vector values{0, 0, 0, 0, 3, 3, 3, 3};
  connection->synchronize(values, 1);
  CHECK(values == Vector(8, 3));
  ElasticityFem linear(patch, catalog.constitutive_models().create("linear_elasticity"), 1);
  CHECK(linear.stiffness().entries == ElasticityFem(patch, LinearElasticity{}, 1).stiffness().entries);
  expect_error([&] { ElasticityFem invalid(patch, catalog.constitutive_models().create("maxwell"), 1); });
  struct OtherSpace final : SpatialOperator, VertexLimiting {
    Index size() const override { return 1; }
    void limit(std::span<double> state) const override { state[0] = 0; }
    void residual(std::span<const double>, double, std::span<double>) const override {}
  } space;
  Vector state{1};
  catalog.stage_limiters().create("vertex")->apply(space, state, 0);
  CHECK(state.front() == 0);
}
static void test_module_catalog() {
  CHECK(!compatibility_issue({0, 0, "scalar_cell", {}},
                             {0, 0, "euler_conservative", {}}).empty());
  PluginHost host;
  auto physics = host.catalog().physics().create("euler");
  auto mesh = Mesh::cartesian(2, 2);
  auto configuration = make_fvm_configuration();
  configuration.set("flux", std::string("hllc"));
  configuration.set("reconstruction", std::string("muscl"));
  auto discretization = host.catalog().discretizations().create("euler_fvm",
      DiscretizationContext{mesh, physics.get(), configuration, FvmBoundarySpecification{}});
  auto constant = dynamic_cast<const Euler &>(*physics).conservative(1, {0.2, 0, 0}, 1, 2);
  Vector state(discretization->size()), residual(state.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell)
    std::copy(constant.begin(), constant.end(), state.begin() + static_cast<std::ptrdiff_t>(4 * cell));
  discretization->residual(state, 0, residual);
  for (double value : residual)
    CHECK(std::abs(value) < 1e-10);
  CHECK(host.catalog().time_steppers().contains("sdirk2"));
  for (const auto &stepper : {"euler", "local_time", "bdf2", "sdirk2"})
    CHECK(module_compatibility_issue(host.catalog(), mesh, "euler", "roe", "euler_fvm", stepper, false).empty());
  CHECK(!module_compatibility_issue(host.catalog(), mesh, "euler", "roe", "euler_fvm", "rk2", true).empty());
  CHECK(!module_compatibility_issue(host.catalog(), mesh, "euler", "bad", "euler_fvm", "rk2", false).empty());
  SparseMatrix matrix;
  matrix.n = 1;
  matrix.offsets = {0, 1};
  matrix.columns = {0};
  matrix.entries = {2};
  auto preconditioner =
      host.catalog().preconditioners().create("jacobi", matrix, make_preconditioner_configuration());
  auto solver = host.catalog().linear_solvers().create("cg");
  Vector rhs = {1}, solution = {0};
  auto info = solver->solve(matrix, rhs, solution, *preconditioner);
  CHECK(info.converged && close(solution[0], 0.5));
  for (const auto &name : {"multigrid", "additive_schwarz", "amg"}) {
    auto other = host.catalog().preconditioners().create(name, matrix, make_preconditioner_configuration());
    other->apply(rhs, solution);
    CHECK(close(solution[0], 0.5));
  }
  CHECK(host.catalog().time_steppers().metadata("local_time").needs & capability(Capability::local_step));
  CHECK(host.catalog().time_steppers().metadata("bdf2").needs & capability(Capability::history));
  CHECK(host.catalog().nonlinear_solvers().contains("newton"));
  CHECK(host.catalog().coupling_algorithms().contains("partitioned"));
  CHECK(host.catalog().mesh_formats().contains(host.catalog().mesh_format("mesh.msh")));
  CHECK(host.catalog().archives().contains(host.catalog().archive_format("state.chk")));
  CHECK(host.catalog().execution_backends().contains("serial"));
  auto serial = host.catalog().execution_backends().create("serial");
  std::vector<Index> sequence;
  dynamic_cast<HostExecution &>(*serial).for_each(3, [&](Index i) { sequence.push_back(i); });
  CHECK((sequence == std::vector<Index>{0, 1, 2}));
  CHECK(!dynamic_cast<DeviceBackend *>(serial.get()));
  CHECK(host.catalog().discretizations().contains("scalar_fvm"));
  CHECK(host.catalog().discretizations().contains("scalar_dg"));
  auto motion = host.catalog().mesh_motions().create("laplacian",
      [](Vec3, double) { return Vec3{}; }, make_mesh_motion_configuration());
  CHECK(motion != nullptr);
}

static void test_diagnostics() {
  auto mesh = Mesh::cartesian(3, 3);
  Euler physics;
  auto constant = physics.conservative(1, {0, 0, 0}, 1, 2);
  Vector state(mesh.cells.size() * 4);
  for (Index c = 0; c < mesh.cells.size(); ++c)
    std::copy(constant.begin(), constant.end(), state.begin() + static_cast<std::ptrdiff_t>(4 * c));
  auto left = pressure_force(mesh, physics, state, "xmin");
  CHECK(close(left.force[0], -1));
  CHECK(close(left.moment[2], 0.5));
  CHECK(close(left.force[1], 0));
  auto quality = mesh_quality(mesh);
  CHECK(close(quality.minimum_volume, 1.0 / 9.0));
  CHECK(close(quality.minimum_face_area, 1.0 / 3.0));
  CHECK(close(quality.maximum_edge_ratio, 1));
  check_mesh_quality(mesh, 0.1, 0.3, 1.1);
  bool poor_mesh_rejected = false;
  try {
    check_mesh_quality(mesh, 0.1, 0.3, 0.9);
  } catch (const Error &) {
    poor_mesh_rejected = true;
  }
  CHECK(poor_mesh_rejected);
  auto probe = probe_cell(mesh, state, 4, mesh.cells[0].center);
  CHECK(close(probe[0], 1));
  Vector changed = state;
  changed[0] += 1;
  auto difference = conservation_difference(mesh, state, changed, 4);
  CHECK(close(difference[0], mesh.cells[0].volume));
  EulerFvm op(mesh, physics);
  auto cfl = cfl_statistics(op, state, op.stable_step(state, 0.5));
  CHECK(close(cfl.maximum, 0.5));
  FieldRegistry fields;
  auto memory = memory_statistics(mesh, fields, state);
  CHECK(memory.mesh_bytes > 0 && memory.state_bytes == state.size() * sizeof(double));
}

int main() {
  test_mesh();
  test_adaptation();
  test_overset();
  test_flux();
  test_uniform();
  test_linear();
  test_restart();
  test_transport();
  test_reaction_network();
  test_scalar_dg();
  test_dg_diffusion();
  test_gmsh();
  test_gmsh_physical_names();
#ifdef FLOTELLE_USE_CGNS
  test_cgns_mesh();
#endif
  test_characteristic_boundary();
  test_boundary_fluxes();
  test_kinematics();
  test_nonlinear();
  test_matrix_free_preconditioning();
  test_multigrid();
  test_couette();
  test_manufactured_navier_stokes();
  test_poiseuille();
  test_field_and_config();
  test_mesh_motion();
  test_geometric_conservation();
  test_reference_mapping();
  test_curved_elements();
  test_convergence_and_periodic();
  test_time_integrators();
  test_dirk_order();
  test_dual_time();
  test_multirate();
  test_strong_multirate();
  test_reference_elements();
  test_gauss_quadrature();
  test_mesh_revision();
  test_constrained_and_distributed_dofs();
  test_mixed_assembly();
  test_generic_multifield_driver();
  test_variable_bdf2();
  test_sod_conservation();
  test_tetra_mesh();
  test_mixed_3d_cells();
  test_polyhedral_mesh_and_output();
  test_field_serialization();
  test_multifield_vtu();
  test_field_derivatives();
  test_nonorthogonal_diffusion_and_robin();
  test_laplacian_mesh_motion();
  test_p_transfer();
  test_simplex_dg();
  test_high_order_simplex();
  test_p1_fem();
  test_elasticity();
  test_nonlinear_solid();
  test_nonlinear_dynamics();
  test_dynamic_history();
  test_solid_restart();
  CHECK(elasticity_error(16) < 0.3 * elasticity_error(8));
  test_coupling_monitor();
  test_planar_fsi();
  test_deforming_fsi();
  test_conservative_transfer();
  test_convex_projection();
  test_fvm_extension_points();
  test_extension_axes();
  test_module_catalog();
  test_runner_contracts();
  test_local_and_steady();
  test_material_and_memory();
  test_material_models();
  test_forward_ad();
  test_global_adjoint();
  test_diagnostics();
  test_periodic_euler_conservation();
  test_five_point_reconstruction();
  test_unstructured_reconstruction();
  test_vortex_convergence();
  std::cout << "all tests passed\n";
}
