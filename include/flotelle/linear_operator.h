#pragma once
#include <algorithm>
#include <flotelle/core.h>
#include <limits>

namespace flotelle {
struct DeviceBackend;
struct SpatialOperator;
// All views are borrowed for a single linear solve of I - factor * dR/du.
struct Linearization {
  const SpatialOperator *spatial = nullptr;
  std::span<const double> state;
  double time = 0, factor = 0;
  bool transpose = false;
};
struct LinearOperator {
  virtual DeviceBackend *device() const { return nullptr; }
  virtual std::span<const double> inverse_diagonal() const { throw Error("operator lacks inverse diagonal"); }
  virtual Linearization linearization() const { return {}; }
  virtual ~LinearOperator() = default;
  virtual Index size() const = 0;
  virtual void apply(std::span<const double> x, std::span<double> y) const = 0;
};
struct SparseMatrix final : LinearOperator {
  Index n = 0;
  std::vector<Index> offsets, columns;
  Vector entries;
  Index size() const override { return n; }
  void validate() const {
    if (offsets.size() != n + 1 || offsets.front() != 0 || offsets.back() != entries.size() ||
        columns.size() != entries.size())
      throw Error("invalid CSR structure");
    for (Index i = 0; i < n; ++i) {
      if (offsets[i] > offsets[i + 1])
        throw Error("invalid CSR row offsets");
      for (Index p = offsets[i]; p < offsets[i + 1]; ++p) {
        if (columns[p] >= n)
          throw Error("invalid CSR column");
        if (p > offsets[i] && columns[p] <= columns[p - 1])
          throw Error("CSR columns must be unique and sorted");
      }
    }
  }
  void apply(std::span<const double> x, std::span<double> y) const override {
    if (x.size() != n || y.size() != n)
      throw Error("matrix/vector size mismatch");
    for (Index i = 0; i < n; ++i) {
      double s = 0;
      for (Index p = offsets[i]; p < offsets[i + 1]; ++p)
        s += entries[p] * x[columns[p]];
      y[i] = s;
    }
  }
  Vector diagonal() const {
    Vector d(n, 0);
    for (Index i = 0; i < n; ++i)
      for (Index p = offsets[i]; p < offsets[i + 1]; ++p)
        if (columns[p] == i)
          d[i] += entries[p];
    return d;
  }
};
inline double inner(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size())
    throw Error("vector size mismatch");
  double s = 0;
  for (Index i = 0; i < a.size(); ++i)
    s += a[i] * b[i];
  return s;
}
inline double magnitude(std::span<const double> a) { return std::sqrt(inner(a, a)); }
struct Preconditioner {
  virtual DeviceBackend *device() const { return nullptr; }
  virtual ~Preconditioner() = default;
  virtual void apply(std::span<const double>, std::span<double>) const = 0;
};
struct SolveInfo {
  Index iterations = 0;
  double residual = 0;
  bool converged = false;
};
// Called after each iteration with the iteration count and the current residual norm.
using IterationMonitor = std::function<void(Index, double)>;
} // namespace flotelle
