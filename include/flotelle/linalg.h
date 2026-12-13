// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <flotelle/linear_operator.h>
#include <functional>
#include <limits>
#include <numeric>

namespace flotelle {
struct IdentityPreconditioner : Preconditioner {
  void apply(std::span<const double> x, std::span<double> y) const override {
    std::copy(x.begin(), x.end(), y.begin());
  }
};
// Two Richardson steps from zero. The operator must outlive this preconditioner.
class RichardsonPreconditioner final : public Preconditioner {
public:
  explicit RichardsonPreconditioner(const LinearOperator &op, double damping = 1)
      : op_(op), damping_(damping) {
    if (!(damping > 0 && std::isfinite(damping)))
      throw Error("invalid Richardson damping");
  }
  void apply(std::span<const double> x, std::span<double> y) const override {
    if (x.size() != op_.size() || y.size() != x.size())
      throw Error("Richardson size mismatch");
    Vector product(x.size());
    op_.apply(x, product);
    for (Index i = 0; i < x.size(); ++i)
      y[i] = damping_ * (2 * x[i] - damping_ * product[i]);
  }

private:
  const LinearOperator &op_;
  double damping_;
};
class Jacobi final : public Preconditioner {
public:
  explicit Jacobi(const SparseMatrix &a) : inverse_(a.diagonal()) {
    for (auto &v : inverse_) {
      if (std::abs(v) < 1e-30)
        throw Error("zero Jacobi diagonal");
      v = 1 / v;
    }
  }
  void apply(std::span<const double> x, std::span<double> y) const override {
    for (Index i = 0; i < inverse_.size(); ++i)
      y[i] = inverse_[i] * x[i];
  }

private:
  Vector inverse_;
};
class BlockJacobi final : public Preconditioner {
public:
  BlockJacobi(const SparseMatrix &a, Index block) : block_(block), n_(a.n) {
    if (block == 0 || a.n % block)
      throw Error("invalid block size");
    inverse_.resize((a.n / block) * block * block);
    for (Index b = 0; b < a.n / block; ++b) {
      Vector mat(block * 2 * block, 0);
      for (Index i = 0; i < block; ++i) {
        for (Index p = a.offsets[b * block + i]; p < a.offsets[b * block + i + 1]; ++p)
          if (a.columns[p] / block == b)
            mat[i * 2 * block + (a.columns[p] % block)] += a.entries[p];
        mat[i * 2 * block + block + i] = 1;
      }
      for (Index k = 0; k < block; ++k) {
        Index pivot = k;
        for (Index i = k + 1; i < block; ++i)
          if (std::abs(mat[i * 2 * block + k]) > std::abs(mat[pivot * 2 * block + k]))
            pivot = i;
        if (std::abs(mat[pivot * 2 * block + k]) < 1e-30)
          throw Error("singular diagonal block");
        for (Index j = 0; j < 2 * block; ++j)
          std::swap(mat[k * 2 * block + j], mat[pivot * 2 * block + j]);
        double d = mat[k * 2 * block + k];
        for (Index j = 0; j < 2 * block; ++j)
          mat[k * 2 * block + j] /= d;
        for (Index i = 0; i < block; ++i)
          if (i != k) {
            double f = mat[i * 2 * block + k];
            for (Index j = 0; j < 2 * block; ++j)
              mat[i * 2 * block + j] -= f * mat[k * 2 * block + j];
          }
      }
      for (Index i = 0; i < block; ++i)
        for (Index j = 0; j < block; ++j)
          inverse_[b * block * block + i * block + j] = mat[i * 2 * block + block + j];
    }
  }
  void apply(std::span<const double> x, std::span<double> y) const override {
    for (Index b = 0; b < n_ / block_; ++b)
      for (Index i = 0; i < block_; ++i) {
        double s = 0;
        for (Index j = 0; j < block_; ++j)
          s += inverse_[b * block_ * block_ + i * block_ + j] * x[b * block_ + j];
        y[b * block_ + i] = s;
      }
  }

private:
  Index block_, n_;
  Vector inverse_;
};
class ILU0 final : public Preconditioner {
public:
  explicit ILU0(const SparseMatrix &a) : a_(a) {
    a_.validate();
    for (Index i = 0; i < a_.n; ++i)
      for (Index p = a_.offsets[i]; p < a_.offsets[i + 1]; ++p) {
        Index j = a_.columns[p];
        if (j >= i)
          continue;
        double diag = entry(j, j);
        if (std::abs(diag) < 1e-30)
          throw Error("zero ILU pivot");
        double multiplier = a_.entries[p] / diag;
        a_.entries[p] = multiplier;
        for (Index q = a_.offsets[j]; q < a_.offsets[j + 1]; ++q)
          if (a_.columns[q] > j) {
            for (Index r = a_.offsets[i]; r < a_.offsets[i + 1]; ++r)
              if (a_.columns[r] == a_.columns[q]) {
                a_.entries[r] -= multiplier * a_.entries[q];
                break;
              }
          }
      }
    for (Index i = 0; i < a_.n; ++i)
      if (std::abs(entry(i, i)) < 1e-30)
        throw Error("zero ILU pivot");
  }
  void apply(std::span<const double> x, std::span<double> y) const override {
    for (Index i = 0; i < a_.n; ++i) {
      double s = x[i];
      for (Index p = a_.offsets[i]; p < a_.offsets[i + 1]; ++p)
        if (a_.columns[p] < i)
          s -= a_.entries[p] * y[a_.columns[p]];
      y[i] = s;
    }
    for (Index i = a_.n; i-- > 0;) {
      double s = y[i];
      for (Index p = a_.offsets[i]; p < a_.offsets[i + 1]; ++p)
        if (a_.columns[p] > i)
          s -= a_.entries[p] * y[a_.columns[p]];
      y[i] = s / entry(i, i);
    }
  }

private:
  double entry(Index i, Index j) const {
    for (Index p = a_.offsets[i]; p < a_.offsets[i + 1]; ++p)
      if (a_.columns[p] == j)
        return a_.entries[p];
    return 0;
  }
  SparseMatrix a_;
};
class LUSGS final : public Preconditioner {
public:
  explicit LUSGS(const SparseMatrix &matrix) : matrix_(matrix), diagonal_(matrix.diagonal()) {
    matrix_.validate();
    for (double d : diagonal_)
      if (std::abs(d) < 1e-30)
        throw Error("zero LU-SGS diagonal");
  }
  void apply(std::span<const double> rhs, std::span<double> solution) const override {
    Vector forward(matrix_.n);
    for (Index i = 0; i < matrix_.n; ++i) {
      double value = rhs[i];
      for (Index p = matrix_.offsets[i]; p < matrix_.offsets[i + 1]; ++p)
        if (matrix_.columns[p] < i)
          value -= matrix_.entries[p] * forward[matrix_.columns[p]];
      forward[i] = value / diagonal_[i];
    }
    for (Index i = matrix_.n; i-- > 0;) {
      double value = diagonal_[i] * forward[i];
      for (Index p = matrix_.offsets[i]; p < matrix_.offsets[i + 1]; ++p)
        if (matrix_.columns[p] > i)
          value -= matrix_.entries[p] * solution[matrix_.columns[p]];
      solution[i] = value / diagonal_[i];
    }
  }

private:
  SparseMatrix matrix_;
  Vector diagonal_;
};
class AdditiveSchwarz final : public Preconditioner {
public:
  AdditiveSchwarz(const SparseMatrix &matrix, std::vector<std::vector<Index>> subdomains);
  void apply(std::span<const double> rhs, std::span<double> solution) const override;

private:
  struct Block {
    std::vector<Index> indices;
    Vector inverse;
  };
  Index size_;
  std::vector<Block> blocks_;
};
SolveInfo cg(const LinearOperator &, std::span<const double>, std::span<double>, const Preconditioner &,
             double tol = 1e-10, Index max_iter = 1000, const IterationMonitor &monitor = {},
             const Runtime &reductions = {});
SolveInfo gmres(const LinearOperator &, std::span<const double>, std::span<double>, const Preconditioner &,
                double tol = 1e-10, Index max_iter = 1000, Index restart = 30,
                const IterationMonitor &monitor = {}, const Runtime &reductions = {});
SolveInfo bicgstab(const LinearOperator &, std::span<const double>, std::span<double>, const Preconditioner &,
                   double tol = 1e-10, Index max_iter = 1000, const IterationMonitor &monitor = {});
// gmres keeps the preconditioned directions, so it stays exact for preconditioners that
// change between applications; fgmres names that use.
inline SolveInfo fgmres(const LinearOperator &a, std::span<const double> b, std::span<double> x,
                        const Preconditioner &m, double tol = 1e-10, Index max_iter = 1000,
                        Index restart = 30, const IterationMonitor &monitor = {}) {
  return gmres(a, b, x, m, tol, max_iter, restart, monitor);
}
} // namespace flotelle
