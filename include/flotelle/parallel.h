// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <flotelle/field.h>
#include <flotelle/mesh.h>
#include <flotelle/operator.h>
#ifdef FLOTELLE_USE_MPI
#include <mpi.h>
#endif

namespace flotelle {
struct HaloPeer {
  int rank = 0;
  std::vector<Index> send_entities, receive_entities;
};
struct HaloPlan {
  Index components = 1;
  std::vector<HaloPeer> peers;
  std::optional<MeshRevision::Token> topology;
  bool stale() const { return topology && topology->stale(); }
};
struct DistributedMesh {
  Mesh local;
  std::vector<Index> global_cell_ids; // Owned cells first, then ghosts.
  Index owned_cells = 0;
  Index ghost_layers = 1;
  HaloPlan halo;
  std::vector<Index> global_point_ids, global_face_ids;
};
std::vector<Index> balanced_owners(const Mesh &mesh, Index ranks, std::span<const double> costs = {});
DistributedMesh partition_mesh(const Mesh &global, std::span<const Index> owner_rank, Index rank, Index ranks,
                               Index components, Index ghost_layers = 1);
inline DistributedMesh partition_mesh(const Mesh &global, std::span<const Index> owners, Index rank,
                                      Index ranks, Index components, const SpatialOperator &op) {
  return partition_mesh(global, owners, rank, ranks, components, std::max<Index>(1, op.required_ghost_layers()));
}
void exchange_field(const Runtime &runtime, Field<double> &field, Index level = 0);
#ifdef FLOTELLE_USE_MPI
class MpiSession {
public:
  MpiSession(int *argc = nullptr, char ***argv = nullptr);
  ~MpiSession();
  MpiSession(const MpiSession &) = delete;
  MpiSession &operator=(const MpiSession &) = delete;

private:
  bool owns_ = false;
};
struct DeviceMemory;
class MpiRuntime final : public Runtime {
public:
  explicit MpiRuntime(MPI_Comm communicator = MPI_COMM_WORLD, HaloPlan plan = {});
  MPI_Comm communicator() const { return comm_; }
  double sum(double local) const override;
  double maximum(double local) const override;
  void exchange(std::span<double> field) const override;
  // Synchronous. Buffers belong to the caller. Return total local bytes staged.
  Index exchange_staged(std::span<double>, DeviceMemory &) const;
  void accumulate_ghosts(std::span<double>) const;
  void barrier() const override;
  Index rank() const override;
  Index size() const override;

private:
  Index exchange_impl(std::span<double>, DeviceMemory *) const;
  MPI_Comm comm_;
  HaloPlan plan_;
};
void rebalance(DistributedMesh &partition, const MpiRuntime &runtime,
               std::span<const double> owned_costs, std::span<Field<> *const> fields);
void rebalance(DistributedMesh &, const MpiRuntime &, std::span<const double>, FieldRegistry &);
inline void rebalance(const Mesh &, DistributedMesh &partition, const MpiRuntime &runtime,
                      std::span<const double> costs, std::span<Field<> *const> fields) {
  rebalance(partition, runtime, costs, fields);
}
#endif
#ifdef _OPENMP
class OpenMpBackend final : public HostExecution {
public:
  void for_each(Index n, const std::function<void(Index)> &f) const override;
};
#endif
} // namespace flotelle
