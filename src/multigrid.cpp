// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/multigrid.h>
#include <map>

namespace flotelle {
void TransferMatrix::validate() const {
  if (offsets.size() != rows + 1 || offsets.front() != 0 || offsets.back() != values.size() ||
      indices.size() != values.size())
    throw Error("invalid transfer matrix");
  for (Index i = 0; i < rows; ++i) {
    if (offsets[i] > offsets[i + 1])
      throw Error("invalid transfer row");
    for (Index p = offsets[i]; p < offsets[i + 1]; ++p)
      if (indices[p] >= columns)
        throw Error("invalid transfer column");
  }
}
void TransferMatrix::apply(std::span<const double> input, std::span<double> output) const {
  if (input.size() != columns || output.size() != rows)
    throw Error("transfer size mismatch");
  for (Index i = 0; i < rows; ++i) {
    double sum = 0;
    for (Index p = offsets[i]; p < offsets[i + 1]; ++p)
      sum += values[p] * input[indices[p]];
    output[i] = sum;
  }
}
Multigrid::Multigrid(std::vector<std::shared_ptr<const SparseMatrix>> ops,
                     std::vector<GridTransfer> transfers, Index steps, Index block_size)
    : transfers_(std::move(transfers)), smoothing_steps_(steps) {
  if (ops.empty() || transfers_.size() + 1 != ops.size() || steps == 0)
    throw Error("invalid multigrid hierarchy");
  for (auto &op : ops) {
    if (!op)
      throw Error("null multigrid operator");
    op->validate();
    for (double d : op->diagonal())
      if (!std::isfinite(d) || std::abs(d) < 1e-30)
        throw Error("zero multigrid diagonal");
    if (block_size == 1)
      levels_.push_back({op, std::make_shared<Jacobi>(*op)});
    else
      levels_.push_back({op, std::make_shared<BlockJacobi>(*op, block_size)});
  }
  for (Index i = 0; i < transfers_.size(); ++i) {
    if (transfers_[i].restriction.rows != levels_[i + 1].operator_matrix->n ||
        transfers_[i].restriction.columns != levels_[i].operator_matrix->n ||
        transfers_[i].prolongation.rows != levels_[i].operator_matrix->n ||
        transfers_[i].prolongation.columns != levels_[i + 1].operator_matrix->n)
      throw Error("multigrid transfer size mismatch");
    transfers_[i].restriction.validate();
    transfers_[i].prolongation.validate();
  }
}
void Multigrid::apply(std::span<const double> rhs, std::span<double> solution) const {
  if (rhs.size() != levels_[0].operator_matrix->n || solution.size() != rhs.size())
    throw Error("multigrid size mismatch");
  std::fill(solution.begin(), solution.end(), 0);
  vcycle(0, rhs, solution);
}
void Multigrid::vcycle(Index level, std::span<const double> rhs, std::span<double> solution) const {
  const auto &a = *levels_[level].operator_matrix;
  Index n = a.n;
  if (level + 1 == levels_.size()) {
    IdentityPreconditioner identity;
    auto info = gmres(a, rhs, solution, identity, 1e-12, std::max<Index>(n * 10, 100), std::max<Index>(n, 1));
    if (!info.converged)
      throw Error("coarse multigrid solve failed");
    return;
  }
  Vector ax(n), residual(n);
  auto smooth = [&]() {
    for (Index step = 0; step < smoothing_steps_; ++step) {
      a.apply(solution, ax);
      for (Index i = 0; i < n; ++i)
        residual[i] = rhs[i] - ax[i];
      levels_[level].smoother->apply(residual, ax);
      for (Index i = 0; i < n; ++i)
        solution[i] += 0.7 * ax[i];
    }
  };
  smooth();
  a.apply(solution, ax);
  for (Index i = 0; i < n; ++i)
    residual[i] = rhs[i] - ax[i];
  Index coarse_n = levels_[level + 1].operator_matrix->n;
  Vector coarse_rhs(coarse_n), coarse_solution(coarse_n), fine_correction(n);
  transfers_[level].restriction.apply(residual, coarse_rhs);
  vcycle(level + 1, coarse_rhs, coarse_solution);
  transfers_[level].prolongation.apply(coarse_solution, fine_correction);
  for (Index i = 0; i < n; ++i)
    solution[i] += fine_correction[i];
  smooth();
}
Multigrid make_cartesian_multigrid(const SparseMatrix &fine, Index nx, Index ny, Index nz, Index max_levels,
                                   Index smoothing_steps) {
  fine.validate();
  if (nx == 0 || ny == 0 || nz == 0 || nx * ny * nz != fine.n || max_levels == 0 || smoothing_steps == 0)
    throw Error("invalid Cartesian multigrid dimensions");
  std::vector<std::shared_ptr<const SparseMatrix>> operators;
  std::vector<GridTransfer> transfers;
  operators.push_back(std::make_shared<SparseMatrix>(fine));
  while (operators.size() < max_levels && nx % 2 == 0 && ny % 2 == 0 && (nz == 1 || nz % 2 == 0)) {
    Index cx = nx / 2, cy = ny / 2, cz = nz == 1 ? 1 : nz / 2;
    Index fine_count = nx * ny * nz, coarse_count = cx * cy * cz;
    Index block = nz == 1 ? 4 : 8;
    std::vector<Index> coarse_id(fine_count);
    for (Index k = 0; k < nz; ++k)
      for (Index j = 0; j < ny; ++j)
        for (Index i = 0; i < nx; ++i)
          coarse_id[(k * ny + j) * nx + i] = ((nz == 1 ? 0 : k / 2) * cy + j / 2) * cx + i / 2;
    GridTransfer transfer;
    auto &restriction = transfer.restriction;
    auto &prolongation = transfer.prolongation;
    restriction.rows = coarse_count;
    restriction.columns = fine_count;
    restriction.offsets.push_back(0);
    for (Index coarse = 0; coarse < coarse_count; ++coarse) {
      for (Index cell = 0; cell < fine_count; ++cell)
        if (coarse_id[cell] == coarse) {
          restriction.indices.push_back(cell);
          restriction.values.push_back(1.0 / static_cast<double>(block));
        }
      restriction.offsets.push_back(restriction.indices.size());
    }
    prolongation.rows = fine_count;
    prolongation.columns = coarse_count;
    prolongation.offsets.push_back(0);
    for (Index cell = 0; cell < fine_count; ++cell) {
      prolongation.indices.push_back(coarse_id[cell]);
      prolongation.values.push_back(1);
      prolongation.offsets.push_back(prolongation.indices.size());
    }
    std::vector<std::map<Index, double>> rows(coarse_count);
    const auto &matrix = *operators.back();
    for (Index cell = 0; cell < fine_count; ++cell)
      for (Index p = matrix.offsets[cell]; p < matrix.offsets[cell + 1]; ++p)
        rows[coarse_id[cell]][coarse_id[matrix.columns[p]]] += matrix.entries[p] / static_cast<double>(block);
    auto coarse_matrix = std::make_shared<SparseMatrix>();
    coarse_matrix->n = coarse_count;
    coarse_matrix->offsets.push_back(0);
    for (const auto &row : rows) {
      for (const auto &[column, value] : row) {
        coarse_matrix->columns.push_back(column);
        coarse_matrix->entries.push_back(value);
      }
      coarse_matrix->offsets.push_back(coarse_matrix->entries.size());
    }
    coarse_matrix->validate();
    transfers.push_back(std::move(transfer));
    operators.push_back(std::move(coarse_matrix));
    nx = cx;
    ny = cy;
    nz = cz;
  }
  return Multigrid(std::move(operators), std::move(transfers), smoothing_steps);
}

namespace {
std::vector<Index> aggregate(const SparseMatrix &matrix, double strength, Index block, Index &count) {
  std::vector<Index> groups(matrix.n, matrix.n);
  count = 0;
  for (Index row = 0; row < matrix.n; row += block) {
    if (groups[row] != matrix.n)
      continue;
    // One tentative coarse mode per component. Compare max-entry norms of off-node blocks.
    auto assign = [&](Index first) {
      for (Index i = 0; i < block; ++i)
        groups[first + i] = count + i;
    };
    assign(row);
    double strongest = 0;
    for (Index p = matrix.offsets[row]; p < matrix.offsets[row + block]; ++p)
      if (matrix.columns[p] / block != row / block)
        strongest = std::max(strongest, std::abs(matrix.entries[p]));
    if (strongest > 0)
      for (Index p = matrix.offsets[row]; p < matrix.offsets[row + block]; ++p) {
        Index first = matrix.columns[p] / block * block;
        if (groups[first] == matrix.n && std::abs(matrix.entries[p]) >= strength * strongest)
          assign(first);
      }
    count += block;
  }
  return groups;
}

GridTransfer smoothed_transfer(const SparseMatrix &matrix, std::span<const Index> groups,
                               Index count, Index block) {
  auto diagonal = matrix.diagonal();
  double bound = 0;
  for (Index row = 0; row < matrix.n; ++row) {
    double total = 0;
    for (Index entry = matrix.offsets[row]; entry < matrix.offsets[row + 1]; ++entry)
      total += std::abs(matrix.entries[entry]);
    if (!(diagonal[row] > 0) || !std::isfinite(total))
      throw Error("AMG requires finite entries and positive diagonal");
    bound = std::max(bound, total / diagonal[row]);
  }
  const double damping = std::min(2.0 / 3, 4.0 / (3 * bound));
  GridTransfer transfer;
  auto &prolongation = transfer.prolongation;
  auto &restriction = transfer.restriction;
  prolongation.rows = restriction.columns = matrix.n;
  prolongation.columns = restriction.rows = count;
  prolongation.offsets.push_back(0);
  restriction.offsets.resize(count + 1);
  for (Index row = 0; row < matrix.n; ++row) {
    std::map<Index, double> weights{{groups[row], 1}};
    for (Index entry = matrix.offsets[row]; entry < matrix.offsets[row + 1]; ++entry)
      if (matrix.columns[entry] % block == row % block)
        weights[groups[matrix.columns[entry]]] -= damping * matrix.entries[entry] / diagonal[row];
    for (const auto &[column, weight] : weights) {
      if (weight == 0)
        continue;
      prolongation.indices.push_back(column);
      prolongation.values.push_back(weight);
      ++restriction.offsets[column + 1];
    }
    prolongation.offsets.push_back(prolongation.indices.size());
  }
  std::partial_sum(restriction.offsets.begin(), restriction.offsets.end(), restriction.offsets.begin());
  auto cursor = restriction.offsets;
  restriction.indices.resize(prolongation.indices.size());
  restriction.values.resize(prolongation.values.size());
  for (Index row = 0; row < matrix.n; ++row)
    for (Index entry = prolongation.offsets[row]; entry < prolongation.offsets[row + 1]; ++entry) {
      Index position = cursor[prolongation.indices[entry]]++;
      restriction.indices[position] = row;
      restriction.values[position] = prolongation.values[entry];
    }
  return transfer;
}

std::shared_ptr<SparseMatrix> galerkin(const SparseMatrix &matrix, const GridTransfer &transfer) {
  const auto &restrictor = transfer.restriction;
  const auto &prolongation = transfer.prolongation;
  auto coarse = std::make_shared<SparseMatrix>();
  coarse->n = restrictor.rows;
  coarse->offsets.push_back(0);
  for (Index row = 0; row < coarse->n; ++row) {
    std::map<Index, double> values;
    for (Index left = restrictor.offsets[row]; left < restrictor.offsets[row + 1]; ++left) {
      Index fine_row = restrictor.indices[left];
      for (Index entry = matrix.offsets[fine_row]; entry < matrix.offsets[fine_row + 1]; ++entry) {
        Index fine_column = matrix.columns[entry];
        double value = restrictor.values[left] * matrix.entries[entry];
        for (Index right = prolongation.offsets[fine_column]; right < prolongation.offsets[fine_column + 1];
             ++right)
          values[prolongation.indices[right]] += value * prolongation.values[right];
      }
    }
    for (const auto &[column, value] : values)
      if (value != 0) {
        coarse->columns.push_back(column);
        coarse->entries.push_back(value);
      }
    coarse->offsets.push_back(coarse->entries.size());
  }
  return coarse;
}
} // namespace

Multigrid make_algebraic_multigrid(const SparseMatrix &fine, AggregationOptions options) {
  fine.validate();
  if (!fine.n || !options.block_size || fine.n % options.block_size || !options.max_levels ||
      !options.coarse_size || !options.smoothing_steps ||
      !(options.strength > 0 && options.strength <= 1))
    throw Error("invalid algebraic multigrid configuration");
  for (double value : fine.entries)
    if (!std::isfinite(value))
      throw Error("nonfinite AMG matrix");
  for (double value : fine.diagonal())
    if (!(value > 0))
      throw Error("AMG requires positive diagonal");
  std::vector<std::shared_ptr<const SparseMatrix>> operators{std::make_shared<SparseMatrix>(fine)};
  std::vector<GridTransfer> transfers;
  while (operators.size() < options.max_levels && operators.back()->n > options.coarse_size) {
    const auto &matrix = *operators.back();
    Index count;
    auto groups = aggregate(matrix, options.strength, options.block_size, count);
    if (count == matrix.n)
      break;
    transfers.push_back(smoothed_transfer(matrix, groups, count, options.block_size));
    operators.push_back(galerkin(matrix, transfers.back()));
  }
  return Multigrid(std::move(operators), std::move(transfers), options.smoothing_steps, options.block_size);
}
} // namespace flotelle
