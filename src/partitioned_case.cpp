// SPDX-License-Identifier: MIT
#include <flotelle/partitioned_case.h>
#include "collective.h"
#include <climits>
#include <sstream>

namespace flotelle {
namespace {
using Fields = CellStateLayout::Fields;
Index components(const Fields &fields) {
  Index width = 0;
  for (auto &[name, n] : fields) {
    if (!n || n > Vector{}.max_size() - width) throw Error("invalid cell field width");
    width += n;
  }
  if (!width) throw Error("empty cell layout");
  return width;
}
// Map one cell-major slice to/from blocks, optionally by global cell id.
void transfer(const Fields &fields, Index width, Index count, Index stride, auto rows, auto blocks,
              auto copy, std::span<const Index> ids = {}) {
  if (width != components(fields) || count > rows.size() / width ||
      stride > Vector{}.max_size() / width || blocks.size() != stride * width ||
      (!ids.empty() && ids.size() < count)) throw Error("partition state layout mismatch");
  Index offset = 0;
  for (auto &[name, n] : fields) {
    for (Index c = 0; c < count; ++c) {
      Index id = ids.empty() ? c : ids[c];
      if (id >= stride) throw Error("invalid partition cell id");
      copy(rows.data() + c * width + offset, blocks.data() + offset * stride + id * n, n);
    }
    offset += n;
  }
}
constexpr auto pack = [](double *row, const double *block, Index n) { std::copy_n(block, n, row); };
constexpr auto unpack = [](const double *row, double *block, Index n) { std::copy_n(row, n, block); };

std::string signature(const Fields &fields) {
  std::string result;
  for (auto &[name, n] : fields)
    result += std::to_string(name.size()) + ":" + name + ":" + std::to_string(n) + ",";
  return result;
}

// Check once per operation, before ranks choose different collective sequences.
void check_partition(const DistributedMesh &p, const PartitionCheckpoint &data, const MpiRuntime &rt,
                     const Fields *fields, std::string controls = {}) {
  collective(rt, [&] {
    const auto n = p.local.cells.size(), width = p.halo.components;
    if (!width || n > Vector{}.max_size() / width || !p.owned_cells || p.owned_cells > n ||
        p.global_cell_ids.size() != n || p.halo.stale() || data.state.size() != n * width ||
        (!data.previous_state.empty() && data.previous_state.size() != data.state.size()) ||
        !std::isfinite(data.time) || !std::isfinite(data.previous_dt) ||
        (fields && (components(*fields) != width || data.cell_layout != signature(*fields))))
      throw Error("partition case layout or history mismatch");
    check_finite(std::span(data.state).first(p.owned_cells * width));
    if (!data.previous_state.empty()) check_finite(std::span(data.previous_state).first(p.owned_cells * width));
  });
  std::ostringstream meta;
  meta << controls << ' ' << p.halo.components << ' ' << data.steps << ' ' << data.previous_state.empty()
       << ' ' << std::hexfloat << data.time << ' ' << data.previous_dt << ' '
       << data.cell_layout.size() << ':' << data.cell_layout;
  for (auto &[key, value] : data.identity)
    meta << key.size() << ':' << key << value.size() << ':' << value;
  auto local = meta.str();
  if (rt.maximum(local.size() > INT_MAX) != 0) throw Error("oversized partition metadata");
  int count = static_cast<int>(local.size());
  MPI_Bcast(&count, 1, MPI_INT, 0, rt.communicator());
  auto reference = local;
  reference.resize(static_cast<Index>(count));
  MPI_Bcast(reference.data(), count, MPI_CHAR, 0, rt.communicator());
  if (rt.maximum(reference != local) != 0) throw Error("inconsistent partition metadata");
}
struct OwnedCells final : SimulationCase, StableTimeStep, LocalTimeStep {
  const DistributedMesh &mesh;
  const Fields &fields;
  const PartitionCheckpoint &initial;
  const SimulationCase &local;
  MpiRuntime halo;
  Index cells, width;
  OwnedCells(const DistributedMesh &part, const Fields &layout, const PartitionCheckpoint &data,
             const SimulationCase &problem, const MpiRuntime &rt)
      : mesh(part), fields(layout), initial(data), local(problem), halo(rt.communicator(), part.halo),
        cells(part.local.cells.size()), width(part.halo.components) {}
  Index size() const override { return mesh.owned_cells * width; }
  Vector initial_state() const override { return {initial.state.begin(), initial.state.begin() + size()}; }
  Vector expanded(std::span<const double> state) const {
    if (state.size() != size()) throw Error("wrong owned state size");
    Vector rows(cells * width);
    std::copy(state.begin(), state.end(), rows.begin());
    halo.exchange(rows);
    Vector result(rows.size());
    transfer(fields, width, cells, cells, std::span(rows), std::span(result), unpack);
    return result;
  }
  void restrict_to_owners(const Vector &blocks, std::span<double> rows) const {
    transfer(fields, width, mesh.owned_cells, cells, rows, std::span(blocks), pack);
    check_finite(rows);
  }
  void residual(std::span<const double> x, double time, std::span<double> out) const override {
    auto state = expanded(x);
    Vector rate(state.size());
    collective(halo, [&] {
      local.spatial().residual(state, time, rate);
      restrict_to_owners(rate, out);
    });
  }
  void after_stage(std::span<double> x, double time) const override {
    auto state = expanded(x);
    collective(halo, [&] {
      local.spatial().after_stage(state, time);
      restrict_to_owners(state, x);
    });
  }
  void local_update(std::span<double> x, std::span<const double> rate, double cfl) const override {
    auto state = expanded(x);
    Vector blocks(state.size());
    transfer(fields, width, mesh.owned_cells, cells, rate, std::span(blocks), unpack);
    collective(halo, [&] {
      dynamic_cast<const LocalTimeStep &>(local.spatial()).local_update(state, blocks, cfl);
      restrict_to_owners(state, x);
    });
  }
  double stable_step(std::span<const double> x, double cfl) const override {
    auto state = expanded(x);
    double bound = 0;
    collective(halo, [&] {
      auto provider = dynamic_cast<const StableTimeStep *>(&local);
      if (!provider) provider = dynamic_cast<const StableTimeStep *>(&local.spatial());
      if (!provider) throw Error("missing stable_step provider");
      bound = provider->stable_step(state, cfl);
      if (!(bound > 0)) throw Error("invalid partition timestep");
    });
    return -halo.maximum(-bound);
  }
  void validate(std::span<const double> x) const override {
    auto state = expanded(x);
    collective(halo, [&] { local.validate(state); });
  }
  FieldRegistry output(std::span<const double> x, double time) const override {
    return local.output(expanded(x), time);
  }
};
} // namespace

PartitionCheckpoint partition_state(const Checkpoint &cp, const Fields &fields, const DistributedMesh &p) {
  auto scatter = [&](const Vector &state) {
    Vector rows(p.local.cells.size() * p.halo.components);
    transfer(fields, p.halo.components, p.local.cells.size(), cp.mesh.cells.size(),
             std::span(rows), std::span(state), pack, p.global_cell_ids);
    return rows;
  };
  return {scatter(cp.state), cp.previous_state.empty() ? Vector{} : scatter(cp.previous_state),
          cp.time, cp.previous_dt, cp.steps, cp.identity, signature(fields)};
}
void collect_state(Checkpoint &cp, const Fields &fields, const DistributedMesh &p,
                   const PartitionCheckpoint &data, const MpiRuntime &rt) {
  check_partition(p, data, rt, &fields, std::to_string(cp.mesh.cells.size()));
  collective(rt, [&] {
    if ((!cp.identity.empty() && cp.identity != data.identity) ||
        cp.mesh.cells.size() > Vector{}.max_size() / p.halo.components)
      throw Error("incompatible global checkpoint");
  });
  auto gather = [&](const Vector &rows) {
    Vector state(cp.mesh.cells.size() * p.halo.components);
    collective(rt, [&] {
      transfer(fields, p.halo.components, p.owned_cells, cp.mesh.cells.size(),
               std::span(rows), std::span(state), unpack, p.global_cell_ids);
    });
    for (Index i = 0; i < state.size(); ) {
      int n = static_cast<int>(std::min<Index>(INT_MAX, state.size() - i));
      MPI_Allreduce(MPI_IN_PLACE, state.data() + i, n, MPI_DOUBLE, MPI_SUM, rt.communicator());
      i += n;
    }
    return state;
  };
  auto current = gather(data.state);
  cp.previous_state = data.previous_state.empty() ? Vector{} : gather(data.previous_state);
  cp.state = std::move(current);
  cp.fields = {};
  cp.identity = data.identity;
  cp.steps = data.steps;
  cp.time = data.time;
  cp.previous_dt = data.previous_dt;
}
void advance_partition(PartitionCheckpoint &data, DistributedMesh &p, const Fields &fields,
                       const LocalCaseFactory &factory, const TimeStepper &stepper, const ModuleMetadata &method,
                       Index steps, double cfl, std::optional<double> dt, const MpiRuntime &rt) {
  std::ostringstream controls;
  controls << steps << ' ' << method.needs << ' ' << std::hexfloat << cfl << ' ' << dt.has_value()
           << ' ' << dt.value_or(0);
  check_partition(p, data, rt, &fields, controls.str());
  std::shared_ptr<SimulationCase> local;
  collective(rt, [&] {
    require_compatible(method, {0, capability(Capability::distributed)}, "partition stepper");
    local = factory(p.local);
    if (!local || dynamic_cast<const CellStateLayout &>(*local).cell_fields() != fields ||
        data.state.size() != local->spatial().size())
      throw Error("partition case layout mismatch");
    p.local.require_ghost_layers(local->spatial().required_ghost_layers());
    if (dynamic_cast<const DeviceSpatialOperator *>(&local->spatial()))
      throw Error("missing capability: distributed device halo adapter");
    if ((method.needs & capability(Capability::local_step)) && !dynamic_cast<const LocalTimeStep *>(&local->spatial()))
      throw Error("missing capability: local_step");
  });
  OwnedCells problem(p, fields, data, *local, rt);
  Checkpoint owned;
  owned.state = problem.initial_state();
  if (!data.previous_state.empty())
    owned.previous_state.assign(data.previous_state.begin(), data.previous_state.begin() + problem.size());
  owned.time = data.time;
  owned.previous_dt = data.previous_dt;
  owned.steps = data.steps;
  advance_case(owned, problem, stepper, method, steps, cfl, dt, rt);
  auto sync = [&](Vector &rows) {
    rows.resize(data.state.size());
    problem.halo.exchange(rows);
  };
  sync(owned.state);
  if (!owned.previous_state.empty()) sync(owned.previous_state);
  data.state = std::move(owned.state);
  data.previous_state = std::move(owned.previous_state);
  data.time = owned.time;
  data.previous_dt = owned.previous_dt;
  data.steps = owned.steps;
}
void rebalance(DistributedMesh &p, const MpiRuntime &rt, std::span<const double> costs, PartitionCheckpoint &data) {
  check_partition(p, data, rt, nullptr);
  Field<> state("state", Location::cell, FieldRole::primary, p.local.cells.size(), p.halo.components,
                data.previous_state.empty() ? 1 : 2);
  std::ranges::copy(data.state, state.values().begin());
  if (state.time_levels() == 2) std::ranges::copy(data.previous_state, state.values(1).begin());
  Field<> *fields[] = {&state};
  rebalance(p, rt, costs, fields);
  data.state.assign(state.values().begin(), state.values().end());
  if (state.time_levels() == 2) data.previous_state.assign(state.values(1).begin(), state.values(1).end());
}
void advance_distributed_cells(Checkpoint &cp, const SimulationCase &problem, const LocalCaseFactory &factory,
                               const TimeStepper &stepper, const ModuleMetadata &method, Index steps, double cfl,
                               std::optional<double> dt, const Runtime &runtime, std::span<const Index> owners) {
  auto rt = dynamic_cast<const MpiRuntime *>(&runtime);
  if (!rt) throw Error("missing MPI cell partition runtime");
  auto fields = dynamic_cast<const CellStateLayout &>(problem).cell_fields();
  auto balanced = owners.empty() ? balanced_owners(cp.mesh, rt->size()) : std::vector<Index>{};
  if (owners.empty()) owners = balanced;
  DistributedMesh p;
  PartitionCheckpoint data;
  collective(*rt, [&] {
    p = partition_mesh(cp.mesh, owners, rt->rank(), rt->size(), components(fields), problem.spatial());
    data = partition_state(cp, fields, p);
  });
  advance_partition(data, p, fields, factory, stepper, method, steps, cfl, dt, *rt);
  collect_state(cp, fields, p, data, *rt);
}
} // namespace flotelle
