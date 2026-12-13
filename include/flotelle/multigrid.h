// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/linalg.h>

namespace flotelle {
struct GridLevel {
  std::shared_ptr<const SparseMatrix> operator_matrix;
  std::shared_ptr<const Preconditioner> smoother;
};
struct TransferMatrix {
  Index rows = 0, columns = 0;
  std::vector<Index> offsets, indices;
  Vector values;
  void validate() const;
  void apply(std::span<const double> input, std::span<double> output) const;
};
struct GridTransfer {
  TransferMatrix restriction, prolongation;
};
class Multigrid final : public Preconditioner {
public:
  Multigrid(std::vector<std::shared_ptr<const SparseMatrix>> operators, std::vector<GridTransfer> transfers,
            Index smoothing_steps = 2, Index block_size = 1);
  void apply(std::span<const double> rhs, std::span<double> solution) const override;
  Index levels() const { return levels_.size(); }

private:
  void vcycle(Index level, std::span<const double> rhs, std::span<double> solution) const;
  std::vector<GridLevel> levels_;
  std::vector<GridTransfer> transfers_;
  Index smoothing_steps_;
};
Multigrid make_cartesian_multigrid(const SparseMatrix &fine, Index nx, Index ny, Index nz = 1,
                                   Index max_levels = 10, Index smoothing_steps = 2);
struct AggregationOptions {
  Index max_levels = 10, coarse_size = 16, smoothing_steps = 2;
  double strength = 0.25;
  Index block_size = 1; // Consecutive unknowns at one node (serial AMG).
};
Multigrid make_algebraic_multigrid(const SparseMatrix &fine, AggregationOptions options = {});
} // namespace flotelle
