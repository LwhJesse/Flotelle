// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/distributed_linalg.h>
#include <flotelle/dof.h>
#include <flotelle/parallel.h>

namespace flotelle {
struct DistributedDofMap {
  DofMap global;
  std::vector<Index> global_entity_ids;
  Index owned_entities = 0;
  HaloPlan halo;
  Index size() const { return global_entity_ids.size() * global.components * global.per_component; }
  Index owned_size() const { return owned_entities * global.components * global.per_component; }
  Index local_index(Index entity, Index component, Index local = 0) const;
  Index global_index(Index entity, Index component, Index local = 0) const;
  void validate() const;
};
DistributedDofMap distribute_cell_dofs(const DofMap &global, const DistributedMesh &partition);

struct FieldDof {
  Index block, entity, component = 0, local = 0;
};
struct MatrixContribution {
  FieldDof row, column;
  double value;
};
struct LoadContribution {
  FieldDof row;
  double value;
};
struct DistributedSystem {
  DistributedSparseMatrix matrix;
  DistributedVector rhs;
};
// FieldDof addresses are local. Only owners declare constraints, using global IDs.
struct OwnedDof {
  FieldDof dof;
  Index id;
  std::optional<Index> master;
  std::optional<double> fixed;
};
struct DistributedMixedDofMap {
  std::vector<OwnedDof> owned;
  std::vector<std::pair<FieldDof, Index>> ghosts;
};
struct ConstrainedDistributedSystem {
  DistributedSystem system;
  std::vector<Index> roots;
  // Returns natural values in owned then ghost order, including eliminated dependencies.
  Vector recover(const DistributedVector &solution, const Runtime &) const;
};
ConstrainedDistributedSystem assemble_distributed_system(const DistributedMixedDofMap &,
    std::span<const MatrixContribution>, std::span<const LoadContribution>, const Runtime &);

struct RowDistribution {
  std::vector<Index> offsets;
  Index owner(Index row) const;
};
RowDistribution distribute_rows(Index local_count, const Runtime &runtime);
struct SparseContribution {
  Index row, column;
  double value;
};
struct RowLoad {
  Index row;
  double value;
};
// Collective. IDs are opaque and the supplied owned ordering is preserved.
DistributedSystem assemble_rows(std::span<const Index> owned, std::span<const SparseContribution> entries,
                                std::span<const RowLoad> loads, const Runtime &runtime);
DistributedSystem assemble_rows(const RowDistribution &layout, std::span<const SparseContribution> entries,
                                std::span<const RowLoad> loads, const Runtime &runtime);
DistributedSystem assemble_distributed_system(const MixedDofMap &fields, std::span<const Index> row_owners,
                                               std::span<const MatrixContribution> entries,
                                               std::span<const LoadContribution> loads, const Runtime &runtime);
} // namespace flotelle
