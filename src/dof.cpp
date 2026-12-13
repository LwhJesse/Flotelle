// SPDX-License-Identifier: MIT
#include <flotelle/dof.h>
#include <map>

namespace flotelle {
std::pair<SparseMatrix, Vector> constrain_system(const SparseMatrix &matrix, std::span<const double> rhs,
                                                 const DofMap &dof) {
  matrix.validate();
  auto expansion = dof.expansion();
  Index n = dof.size();
  if (matrix.n != n || rhs.size() != n)
    throw Error("constrained system size mismatch");
  auto index = [&](Index i) { return dof.ordering.empty() ? i : dof.ordering[i]; };
  std::vector<std::map<Index, double>> rows(n);
  Vector result_rhs(n, 0);
  // u = P x + g. Assemble P^T A P and P^T (b - A g) in the original numbering.
  for (Index i = 0; i < n; ++i) {
    if (!expansion[i].free.contains(i)) {
      rows[index(i)][index(i)] = 1;
      result_rhs[index(i)] = expansion[i].offset;
    }
    for (auto [r, w] : expansion[i].free) {
      Index row = index(r);
      result_rhs[row] += w * rhs[i];
      for (Index p = matrix.offsets[i]; p < matrix.offsets[i + 1]; ++p) {
        const auto &column = expansion[matrix.columns[p]];
        double entry = w * matrix.entries[p];
        result_rhs[row] -= entry * column.offset;
        for (auto [c, v] : column.free)
          rows[row][index(c)] += entry * v;
      }
    }
  }
  SparseMatrix result;
  result.n = n;
  result.offsets.push_back(0);
  for (const auto &row : rows) {
    for (const auto &[column, value] : row) {
      result.columns.push_back(column);
      result.entries.push_back(value);
    }
    result.offsets.push_back(result.entries.size());
  }
  result.validate();
  return {std::move(result), std::move(result_rhs)};
}
Vector expand_dof_solution(std::span<const double> algebraic, const DofMap &dof) {
  auto expansion = dof.expansion();
  if (algebraic.size() != dof.size())
    throw Error("algebraic solution size mismatch");
  Vector result(dof.size());
  for (Index i = 0; i < dof.size(); ++i) {
    result[i] = expansion[i].offset;
    for (auto [root, w] : expansion[i].free)
      result[i] += w * algebraic[dof.ordering.empty() ? root : dof.ordering[root]];
  }
  return result;
}
std::vector<DofExpansion> DofMap::expansion() const {
  validate_layout();
  auto fixed = fixed_values;
  fixed.resize(size());
  std::vector<Index> root(size());
  for (Index i = 0; i < size(); ++i) {
    Index r = i;
    while (!masters.empty() && masters[r])
      r = *masters[r];
    root[i] = r;
    if (fixed[i]) {
      if (fixed[r] && std::abs(*fixed[i] - *fixed[r]) > 1e-12)
        throw Error("conflicting constrained DOF values");
      fixed[r] = fixed[i];
    }
  }
  for (const auto &[i, terms] : interpolation)
    if (i >= size() || root[i] != i || terms.empty())
      throw Error("invalid interpolation slave");
  std::vector<DofExpansion> result(size());
  std::vector<int> state(size());
  auto visit = [&](auto &&self, Index i) -> void {
    if (state[i] == 2)
      return;
    if (state[i] == 1)
      throw Error("cyclic DOF interpolation");
    state[i] = 1;
    auto &row = result[i];
    if (auto it = interpolation.find(i); it != interpolation.end()) {
      for (auto [j, w] : it->second) {
        if (j >= size() || !std::isfinite(w))
          throw Error("invalid interpolation master");
        self(self, root[j]);
        const auto &master = result[root[j]];
        row.offset += w * master.offset;
        for (auto [k, v] : master.free)
          row.free[k] += w * v;
      }
      if (fixed[i] && (!row.free.empty() || std::abs(row.offset - *fixed[i]) > 1e-12))
        throw Error("incompatible prescribed interpolation");
    } else if (fixed[i])
      row.offset = *fixed[i];
    else
      row.free[i] = 1;
    state[i] = 2;
  };
  for (Index i = 0; i < size(); ++i) {
    visit(visit, root[i]);
    if (root[i] != i)
      result[i] = result[root[i]];
  }
  return result;
}
} // namespace flotelle
