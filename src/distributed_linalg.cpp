// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/distributed_linalg.h>
#include <flotelle/modules.h>
#include <map>
#include <set>

namespace flotelle {
DistributedSparseMatrix partition_sparse_matrix(const SparseMatrix &global, std::span<const Index> owner_rank,
                                                Index rank, Index ranks) {
  global.validate();
  if (owner_rank.size() != global.n || ranks == 0 || rank >= ranks)
    throw Error("invalid distributed matrix partition");
  for (Index owner : owner_rank)
    if (owner >= ranks)
      throw Error("distributed matrix owner out of range");
  DistributedSparseMatrix result;
  result.halo.components = 1;
  std::set<Index> ghosts;
  for (Index row = 0; row < global.n; ++row)
    if (owner_rank[row] == rank)
      result.global_ids.push_back(row);
  result.owned_rows = result.global_ids.size();
  if (result.owned_rows == 0)
    throw Error("distributed matrix rank has no rows");
  for (Index row = 0; row < global.n; ++row)
    if (owner_rank[row] == rank)
      for (Index p = global.offsets[row]; p < global.offsets[row + 1]; ++p)
        if (owner_rank[global.columns[p]] != rank)
          ghosts.insert(global.columns[p]);
  result.global_ids.insert(result.global_ids.end(), ghosts.begin(), ghosts.end());
  std::map<Index, Index> local_ids;
  for (Index local = 0; local < result.global_ids.size(); ++local)
    local_ids.emplace(result.global_ids[local], local);
  result.local.n = result.global_ids.size();
  result.local.offsets.push_back(0);
  for (Index local = 0; local < result.owned_rows; ++local) {
    Index row = result.global_ids[local];
    std::map<Index, double> entries;
    for (Index p = global.offsets[row]; p < global.offsets[row + 1]; ++p)
      entries[local_ids.at(global.columns[p])] = global.entries[p];
    for (const auto &[column, value] : entries) {
      result.local.columns.push_back(column);
      result.local.entries.push_back(value);
    }
    result.local.offsets.push_back(result.local.entries.size());
  }
  for (Index ghost = result.owned_rows; ghost < result.local.n; ++ghost)
    result.local.offsets.push_back(result.local.entries.size());
  result.local.validate();
  std::map<Index, std::pair<std::set<Index>, std::set<Index>>> peers;
  for (Index row = 0; row < global.n; ++row)
    for (Index p = global.offsets[row]; p < global.offsets[row + 1]; ++p) {
      Index column = global.columns[p];
      if (owner_rank[row] == rank && owner_rank[column] != rank)
        peers[owner_rank[column]].second.insert(column);
      if (owner_rank[row] != rank && owner_rank[column] == rank)
        peers[owner_rank[row]].first.insert(column);
    }
  for (const auto &[peer_rank, lists] : peers) {
    HaloPeer peer;
    peer.rank = static_cast<int>(peer_rank);
    for (Index global_index : lists.first)
      peer.send_entities.push_back(local_ids.at(global_index));
    for (Index global_index : lists.second)
      peer.receive_entities.push_back(local_ids.at(global_index));
    result.halo.peers.push_back(std::move(peer));
  }
  return result;
}
void DistributedSparseMatrix::apply(std::span<const double> input, std::span<double> output,
                                    const Runtime &runtime) const {
  if (input.size() != output.size() || (input.size() != global_ids.size() && input.size() != owned_rows))
    throw Error("distributed matrix vector size mismatch");
  Vector synchronized(global_ids.size());
  std::copy_n(input.begin(), owned_rows, synchronized.begin());
  runtime.exchange(synchronized);
  std::fill(output.begin(), output.end(), 0);
  for (Index row = 0; row < owned_rows; ++row)
    for (Index p = local.offsets[row]; p < local.offsets[row + 1]; ++p)
      output[row] += local.entries[p] * synchronized[local.columns[p]];
}
double DistributedVector::dot(const DistributedVector &other, const Runtime &runtime) const {
  if (size() != other.size() || owned_ != other.owned_ || global_ids_ != other.global_ids_)
    throw Error("distributed vector layout mismatch");
  double local = 0;
  for (Index i = 0; i < owned_; ++i)
    local += values_[i] * other.values_[i];
  return runtime.sum(local);
}
SparseMatrix DistributedSparseMatrix::owned_block() const {
  local.validate();
  if (owned_rows > local.n || local.n != global_ids.size())
    throw Error("invalid distributed row layout");
  SparseMatrix block;
  block.n = owned_rows;
  block.offsets.push_back(0);
  for (Index row = 0; row < owned_rows; ++row) {
    for (Index entry = local.offsets[row]; entry < local.offsets[row + 1]; ++entry) {
      if (local.columns[entry] >= owned_rows)
        break;
      block.columns.push_back(local.columns[entry]);
      block.entries.push_back(local.entries[entry]);
    }
    block.offsets.push_back(block.entries.size());
  }
  return block;
}
static std::shared_ptr<Preconditioner> local_block(const DistributedSparseMatrix &matrix,
    const Runtime &runtime, const auto &create) {
  struct LocalBlock {
    SparseMatrix matrix;
    std::shared_ptr<Preconditioner> solver;
  };
  std::shared_ptr<LocalBlock> local;
  std::string issue;
  try {
    local = std::make_shared<LocalBlock>();
    local->matrix = matrix.owned_block();
    local->solver = create(local->matrix);
  } catch (const std::exception &error) {
    issue = error.what();
  } catch (...) {
    issue = "unknown local solver error";
  }
  if (runtime.maximum(local && local->solver ? 0 : 1) != 0)
    throw Error(issue.empty() ? "distributed preconditioner setup failed" : issue);
  return {local, local->solver.get()};
}
std::shared_ptr<Preconditioner> distributed_preconditioner(const DistributedSparseMatrix &matrix,
    const Runtime &runtime, const ModuleCatalog &catalog, const std::string &name, const Configuration &config) {
  return local_block(matrix, runtime, [&](const SparseMatrix &block) {
    const auto &method = catalog.preconditioners().metadata(name);
    require_compatible({capability(Capability::assembled) | capability(Capability::serial)}, method, name);
    require_compatible(method, {0, capability(Capability::serial)}, name);
    return catalog.preconditioners().create(name, block, config);
  });
}
std::shared_ptr<Preconditioner> distributed_preconditioner(const DistributedSparseMatrix &matrix,
    const Runtime &runtime, LocalSolver kind, Index block_size) {
  extern std::shared_ptr<Preconditioner> builtin_local_solver(LocalSolver, const SparseMatrix &, Index);
  return local_block(matrix, runtime, [&](const SparseMatrix &block) {
    return builtin_local_solver(kind, block, block_size);
  });
}
class OwnedOperator final : public LinearOperator {
public:
  OwnedOperator(const DistributedSparseMatrix &matrix, const Runtime &runtime, const DistributedVector &rhs,
                const DistributedVector &solution)
      : matrix_(matrix), runtime_(runtime) {
    auto matches = [&](const DistributedVector &vector) {
      return vector.owned_size() == size() && std::ranges::equal(vector.global_ids(), matrix.global_ids);
    };
    if (runtime.maximum(!matches(rhs) || !matches(solution) || size() > matrix.global_ids.size() ||
                        matrix.local.n != matrix.global_ids.size()) != 0)
      throw Error("distributed solver layout mismatch");
  }
  Index size() const override { return matrix_.owned_rows; }
  void apply(std::span<const double> input, std::span<double> output) const override {
    matrix_.apply(input, output, runtime_);
  }

private:
  const DistributedSparseMatrix &matrix_;
  const Runtime &runtime_;
};
SolveInfo distributed_cg(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                         const DistributedVector &rhs, DistributedVector &solution, double tolerance,
                         Index max_iterations, const IterationMonitor &monitor) {
  auto local = distributed_preconditioner(matrix, runtime, LocalSolver::jacobi);
  return distributed_cg(matrix, runtime, rhs, solution, *local, tolerance, max_iterations, monitor);
}
SolveInfo distributed_cg(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                         const DistributedVector &rhs, DistributedVector &solution,
                         const Preconditioner &local, double tolerance, Index max_iterations,
                         const IterationMonitor &monitor) {
  OwnedOperator op(matrix, runtime, rhs, solution);
  auto info = cg(op, rhs.values().first(op.size()), solution.values().first(op.size()), local, tolerance,
                 max_iterations, monitor, runtime);
  runtime.exchange(solution.values());
  return info;
}
SolveInfo distributed_gmres(const DistributedSparseMatrix &matrix, const Runtime &runtime,
                            const DistributedVector &rhs, DistributedVector &solution,
                            const Preconditioner &local, double tolerance, Index max_iterations, Index restart,
                            const IterationMonitor &monitor) {
  OwnedOperator op(matrix, runtime, rhs, solution);
  auto info = gmres(op, rhs.values().first(op.size()), solution.values().first(op.size()), local, tolerance,
                    max_iterations, restart, monitor, runtime);
  runtime.exchange(solution.values());
  return info;
}
} // namespace flotelle
