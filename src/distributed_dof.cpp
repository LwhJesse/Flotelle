// SPDX-License-Identifier: MIT
#include <flotelle/distributed_dof.h>
#include "exchange.h"
#include <climits>
#include <set>

namespace flotelle {
Index DistributedDofMap::local_index(Index entity, Index component, Index local) const {
  if (halo.stale() || entity >= global_entity_ids.size() || component >= global.components || local >= global.per_component)
    throw Error("distributed DOF index out of range");
  return (entity * global.components + component) * global.per_component + local;
}
Index DistributedDofMap::global_index(Index entity, Index component, Index local) const {
  local_index(entity, component, local);
  return global.index(global_entity_ids[entity], component, local);
}
void DistributedDofMap::validate() const {
  global.validate();
  if (halo.stale() || global.location != Location::cell || owned_entities > global_entity_ids.size() ||
      halo.components != global.components * global.per_component)
    throw Error("invalid distributed DOF layout");
  for (Index id : global_entity_ids)
    if (id >= global.entities)
      throw Error("distributed DOF global entity out of range");
  for (const auto &peer : halo.peers) {
    for (Index local : peer.send_entities)
      if (local >= owned_entities)
        throw Error("distributed DOF send entity is not owned");
    for (Index local : peer.receive_entities)
      if (local < owned_entities || local >= global_entity_ids.size())
        throw Error("distributed DOF receive entity is not ghost");
  }
}
DistributedDofMap distribute_cell_dofs(const DofMap &global, const DistributedMesh &partition) {
  DistributedDofMap result{global, partition.global_cell_ids, partition.owned_cells, partition.halo};
  result.halo.components = global.components * global.per_component;
  result.validate();
  return result;
}

namespace {
struct Packet {
  Index row, column;
  double value;
  bool load = false;
};
using Mailboxes = std::vector<std::vector<Packet>>;

using detail::route;

struct AssemblyLayout {
  std::vector<std::optional<double>> fixed;
  std::vector<bool> slave;
  explicit AssemblyLayout(const MixedDofMap &fields) : fixed(fields.size()), slave(fields.size()) {
    for (Index block = 0; block < fields.blocks(); ++block) {
      const auto &map = fields.at(block);
      for (Index natural = 0; natural < map.size(); ++natural) {
        Index number = fields.offset(block) + (map.ordering.empty() ? natural : map.ordering[natural]);
        Index component = natural / map.per_component;
        Index root = fields.index(block, component / map.components, component % map.components,
                                  natural % map.per_component);
        slave[number] = number != root;
        if (map.fixed_values.empty() || !map.fixed_values[natural])
          continue;
        double value = *map.fixed_values[natural];
        if (fixed[root] && std::abs(*fixed[root] - value) > 1e-12)
          throw Error("conflicting mixed DOF values");
        fixed[root] = value;
      }
    }
  }
};
DistributedSystem finish_assembly(const Runtime &runtime, Mailboxes &outgoing, std::vector<Index> owned,
                                  const auto &resolve, const AssemblyLayout *layout);
} // namespace

DistributedSystem assemble_rows(std::span<const Index> owned, std::span<const SparseContribution> entries,
                                std::span<const RowLoad> loads, const Runtime &runtime) {
  detail::Directory directory(runtime, owned);
  std::set<Index> ids;
  bool invalid = false;
  for (auto [row, column, value] : entries) {
    ids.insert(row);
    ids.insert(column);
    invalid |= !std::isfinite(value);
  }
  for (auto [row, value] : loads) {
    ids.insert(row);
    invalid |= !std::isfinite(value);
  }
  if (runtime.maximum(invalid) != 0) throw Error("nonfinite distributed row contribution");
  auto owners = directory.lookup(ids);
  Mailboxes outgoing(runtime.size());
  for (auto [row, column, value] : entries)
    if (value != 0) outgoing[owners.at(row)].push_back({row, column, value});
  for (auto [row, value] : loads)
    if (value != 0) outgoing[owners.at(row)].push_back({row, 0, value, true});
  return finish_assembly(runtime, outgoing, {owned.begin(), owned.end()}, [&](const auto &ghosts) {
    return [remote = directory.lookup(ghosts)](Index row) { return remote.at(row); };
  }, nullptr);
}

Index RowDistribution::owner(Index row) const {
  if (offsets.empty() || row >= offsets.back())
    throw Error("distributed row out of range");
  return static_cast<Index>(std::upper_bound(offsets.begin(), offsets.end(), row) - offsets.begin() - 1);
}

RowDistribution distribute_rows(Index local_count, const Runtime &runtime) {
  std::vector<unsigned long long> counts(runtime.size(), local_count);
  if (runtime.size() > 1) {
#ifdef FLOTELLE_USE_MPI
    auto mpi = dynamic_cast<const MpiRuntime *>(&runtime);
    unsigned long long local = local_count;
    if (!mpi || MPI_Allgather(&local, 1, MPI_UNSIGNED_LONG_LONG, counts.data(), 1, MPI_UNSIGNED_LONG_LONG,
                              mpi->communicator()) != MPI_SUCCESS)
      throw Error("cannot exchange distributed row counts");
#else
    throw Error("distributed row counts require MPI support");
#endif
  }
  RowDistribution result{{0}};
  for (auto count : counts) {
    if (count > std::numeric_limits<Index>::max() - result.offsets.back())
      throw Error("distributed row count overflow");
    result.offsets.push_back(result.offsets.back() + static_cast<Index>(count));
  }
  return result;
}

DistributedSystem assemble_rows(const RowDistribution &layout, std::span<const SparseContribution> entries,
                                std::span<const RowLoad> loads, const Runtime &runtime) {
  const auto &offsets = layout.offsets;
  if (runtime.maximum(offsets.size() != runtime.size() + 1 || offsets.front() != 0 || !offsets.back() ||
                      !std::ranges::is_sorted(offsets)) != 0)
    throw Error("invalid row distribution");
  Index count = offsets.back(), rank = runtime.rank();
  Mailboxes outgoing(runtime.size());
  bool invalid = false;
  auto add = [&](Index row, Index column, double value) {
    if (row >= count || column > count || !std::isfinite(value))
      invalid = true;
    else if (value != 0)
      outgoing[layout.owner(row)].push_back({row, column, value, column == count});
  };
  for (auto [row, column, value] : entries) {
    invalid |= column >= count;
    add(row, column, value);
  }
  for (auto [row, value] : loads)
    add(row, count, value);
  if (runtime.maximum(invalid) != 0)
    throw Error("invalid distributed row contribution");
  std::vector<Index> owned(offsets[rank + 1] - offsets[rank]);
  std::iota(owned.begin(), owned.end(), offsets[rank]);
  return finish_assembly(runtime, outgoing, std::move(owned),
                         [&](const auto &) { return [&](Index row) { return layout.owner(row); }; }, nullptr);
}

DistributedSystem assemble_distributed_system(const MixedDofMap &fields, std::span<const Index> row_owners,
                                               std::span<const MatrixContribution> entries,
                                               std::span<const LoadContribution> loads, const Runtime &runtime) {
  const Index ranks = runtime.size(), rank = runtime.rank(), count = fields.size();
  Mailboxes outgoing(ranks);
  std::optional<AssemblyLayout> layout;
  std::string issue;
  try {
    if (count == 0 || row_owners.size() != count ||
        std::ranges::any_of(row_owners, [ranks](Index owner) { return owner >= ranks; }))
      throw Error("invalid mixed DOF ownership");
    layout.emplace(fields);
    auto number = [&](FieldDof dof) {
      if (dof.block >= fields.blocks())
        throw Error("invalid assembly block");
      return fields.index(dof.block, dof.entity, dof.component, dof.local);
    };
    auto add = [&](Index row, Index column, double value) {
      if (!std::isfinite(value))
        throw Error("nonfinite assembly contribution");
      if (!layout->fixed[row] && value != 0)
        outgoing[row_owners[row]].push_back({row, column, value, column == count});
    };
    for (const auto &entry : entries) {
      Index row = number(entry.row), column = number(entry.column);
      if (layout->fixed[column])
        add(row, count, -entry.value * *layout->fixed[column]);
      else
        add(row, column, entry.value);
    }
    for (const auto &load : loads)
      add(number(load.row), count, load.value);
  } catch (const Error &error) {
    issue = error.what();
  }
  if (runtime.maximum(!issue.empty()) != 0)
    throw Error(issue.empty() ? "invalid assembly input on another rank" : issue);

  std::vector<Index> owned;
  for (Index row = 0; row < count; ++row)
    if (row_owners[row] == rank)
      owned.push_back(row);
  return finish_assembly(runtime, outgoing, std::move(owned),
                         [&](const auto &) { return [&](Index row) { return row_owners[row]; }; }, &*layout);
}

namespace {
DistributedSystem finish_assembly(const Runtime &runtime, Mailboxes &outgoing, std::vector<Index> owned,
                                  const auto &resolve, const AssemblyLayout *layout) {
  Index ranks = runtime.size();
  DistributedSparseMatrix matrix;
  std::map<Index, Index> local_ids;
  matrix.global_ids = std::move(owned);
  for (Index local = 0; local < matrix.global_ids.size(); ++local)
    local_ids.emplace(matrix.global_ids[local], local);
  matrix.owned_rows = matrix.global_ids.size();
  std::vector<std::map<Index, double>> rows(matrix.owned_rows);
  Vector rhs(matrix.owned_rows);
  for (const auto &packets : route(runtime, outgoing))
    for (const auto &packet : packets) {
      Index row = local_ids.at(packet.row);
      if (packet.load)
        rhs[row] += packet.value;
      else
        rows[row][packet.column] += packet.value;
    }
  std::set<Index> ghosts;
  for (Index row = 0; row < matrix.owned_rows; ++row) {
    Index global = matrix.global_ids[row];
    if (layout && (layout->fixed[global] || layout->slave[global])) {
      rows[row][global] = 1;
      rhs[row] = layout->fixed[global].value_or(0);
    }
    for (const auto &[column, value] : rows[row])
      if (!local_ids.contains(column) && value != 0)
        ghosts.insert(column);
  }
  auto owner = resolve(ghosts);
  Mailboxes requests(ranks);
  for (Index ghost : ghosts) {
    local_ids.emplace(ghost, matrix.global_ids.size());
    matrix.global_ids.push_back(ghost);
    requests[owner(ghost)].push_back({ghost, 0, 0});
  }
  auto incoming = route(runtime, requests);
  for (Index other = 0; other < ranks; ++other) {
    if (requests[other].empty() && incoming[other].empty())
      continue;
    HaloPeer peer;
    peer.rank = static_cast<int>(other);
    for (const auto &request : incoming[other])
      peer.send_entities.push_back(local_ids.at(request.row));
    for (const auto &request : requests[other])
      peer.receive_entities.push_back(local_ids.at(request.row));
    matrix.halo.peers.push_back(std::move(peer));
  }
  auto &local = matrix.local;
  local.n = matrix.global_ids.size();
  local.offsets.push_back(0);
  for (const auto &row : rows) {
    std::map<Index, double> sorted;
    for (const auto &[column, value] : row)
      if (value != 0)
        sorted.emplace(local_ids.at(column), value);
    for (const auto &[column, value] : sorted) {
      local.columns.push_back(column);
      local.entries.push_back(value);
    }
    local.offsets.push_back(local.entries.size());
  }
  local.offsets.resize(local.n + 1, local.entries.size());
  local.validate();
  DistributedVector load(matrix);
  std::copy(rhs.begin(), rhs.end(), load.values().begin());
  return {std::move(matrix), std::move(load)};
}
}
} // namespace flotelle
