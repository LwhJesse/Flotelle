// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/linalg.h>
#include <flotelle/multigrid.h>
#include <flotelle/parallel.h>

namespace flotelle {
struct DistributedSparseMatrix {
  SparseMatrix local;
  std::vector<Index> global_ids; // Owned rows first, then ghost columns.
  Index owned_rows = 0;
  HaloPlan halo;
  SparseMatrix owned_block() const;
  void apply(std::span<const double> input, std::span<double> output, const Runtime &runtime) const;
};
DistributedSparseMatrix partition_sparse_matrix(const SparseMatrix &global, std::span<const Index> owner_rank,
                                                Index rank, Index ranks);
class DistributedVector {
public:
  explicit DistributedVector(const DistributedSparseMatrix &matrix)
      : values_(matrix.global_ids.size(), 0), global_ids_(matrix.global_ids), owned_(matrix.owned_rows) {}
  Index size() const { return values_.size(); }
  Index owned_size() const { return owned_; }
  std::span<const Index> global_ids() const { return global_ids_; }
  std::span<double> values() { return values_; }
  std::span<const double> values() const { return values_; }
  double dot(const DistributedVector &other, const Runtime &runtime) const;

private:
  Vector values_;
  std::vector<Index> global_ids_;
  Index owned_;
};
enum class LocalSolver { identity, jacobi, block_jacobi, ilu0, lu_sgs };
class DistributedAmg final : public Preconditioner {
public:
  DistributedAmg(DistributedSparseMatrix matrix, const Runtime &runtime, AggregationOptions options = {});
  void apply(std::span<const double> rhs, std::span<double> solution) const override;
  Index levels() const { return levels_.size(); }

private:
  struct Level {
    DistributedSparseMatrix matrix;
    std::shared_ptr<Runtime> runtime;
    Vector smoother;
    // Rows refer to their seed in the fine halo. Owned seeds define local coarse order.
    std::vector<Index> groups, seeds, incoming;
    std::shared_ptr<Runtime> reverse;
  };
  std::vector<Level> levels_;
  Index smoothing_steps_, terminal_size_ = 0, terminal_offset_ = 0;
  std::unique_ptr<BlockJacobi> terminal_;
  void cycle(Index depth, std::span<const double> rhs, std::span<double> solution) const;
};
class ModuleCatalog;
class Configuration;
std::shared_ptr<Preconditioner> distributed_preconditioner(const DistributedSparseMatrix &, const Runtime &,
                                                         const ModuleCatalog &, const std::string &name,
                                                         const Configuration &);
std::shared_ptr<Preconditioner> distributed_preconditioner(const DistributedSparseMatrix &, const Runtime &,
                                                         LocalSolver kind, Index block_size = 1);
SolveInfo distributed_cg(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                         const DistributedVector &rhs, DistributedVector &solution, double tolerance = 1e-10,
                         Index max_iterations = 1000, const IterationMonitor &monitor = {});
SolveInfo distributed_cg(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                         const DistributedVector &rhs, DistributedVector &solution,
                         const Preconditioner &local, double tolerance = 1e-10, Index max_iterations = 1000,
                         const IterationMonitor &monitor = {});
SolveInfo distributed_gmres(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                            const DistributedVector &rhs, DistributedVector &solution,
                            const Preconditioner &local, double tolerance = 1e-10, Index max_iterations = 1000,
                            Index restart = 30, const IterationMonitor &monitor = {});
} // namespace flotelle
