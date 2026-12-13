// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/linalg.h>
#include <flotelle/memory.h>

namespace flotelle {
AdditiveSchwarz::AdditiveSchwarz(const SparseMatrix &matrix, std::vector<std::vector<Index>> subdomains)
    : size_(matrix.n) {
  matrix.validate();
  if (subdomains.empty())
    throw Error("ASM requires subdomains");
  std::vector<bool> covered(size_, false);
  for (auto &indices : subdomains) {
    if (indices.empty())
      throw Error("empty ASM subdomain");
    auto sorted = indices;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.back() >= size_ || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      throw Error("invalid ASM subdomain indices");
    for (Index index : indices)
      covered[index] = true;
    Index n = indices.size();
    Vector augmented(n * 2 * n, 0);
    for (Index row = 0; row < n; ++row) {
      Index global_row = indices[row];
      for (Index column = 0; column < n; ++column) {
        Index global_column = indices[column];
        for (Index p = matrix.offsets[global_row]; p < matrix.offsets[global_row + 1]; ++p)
          if (matrix.columns[p] == global_column) {
            augmented[row * 2 * n + column] = matrix.entries[p];
            break;
          }
      }
      augmented[row * 2 * n + n + row] = 1;
    }
    for (Index pivot = 0; pivot < n; ++pivot) {
      Index best = pivot;
      for (Index row = pivot + 1; row < n; ++row)
        if (std::abs(augmented[row * 2 * n + pivot]) > std::abs(augmented[best * 2 * n + pivot]))
          best = row;
      if (std::abs(augmented[best * 2 * n + pivot]) < 1e-30)
        throw Error("singular ASM subdomain");
      for (Index column = 0; column < 2 * n; ++column)
        std::swap(augmented[pivot * 2 * n + column], augmented[best * 2 * n + column]);
      double diagonal = augmented[pivot * 2 * n + pivot];
      for (Index column = 0; column < 2 * n; ++column)
        augmented[pivot * 2 * n + column] /= diagonal;
      for (Index row = 0; row < n; ++row)
        if (row != pivot) {
          double factor = augmented[row * 2 * n + pivot];
          for (Index column = 0; column < 2 * n; ++column)
            augmented[row * 2 * n + column] -= factor * augmented[pivot * 2 * n + column];
        }
    }
    Block block;
    block.indices = std::move(indices);
    block.inverse.resize(n * n);
    for (Index row = 0; row < n; ++row)
      for (Index column = 0; column < n; ++column)
        block.inverse[row * n + column] = augmented[row * 2 * n + n + column];
    blocks_.push_back(std::move(block));
  }
  if (std::find(covered.begin(), covered.end(), false) != covered.end())
    throw Error("ASM subdomains do not cover matrix");
}
void AdditiveSchwarz::apply(std::span<const double> rhs, std::span<double> solution) const {
  if (rhs.size() != size_ || solution.size() != size_)
    throw Error("ASM vector size mismatch");
  std::fill(solution.begin(), solution.end(), 0);
  for (const auto &block : blocks_) {
    Index n = block.indices.size();
    for (Index row = 0; row < n; ++row) {
      double value = 0;
      for (Index column = 0; column < n; ++column)
        value += block.inverse[row * n + column] * rhs[block.indices[column]];
      solution[block.indices[row]] += value;
    }
  }
}
static Vector residual(const LinearOperator &a, std::span<const double> b, std::span<const double> x) {
  Vector r(b.begin(), b.end()), ax(b.size());
  a.apply(x, ax);
  for (Index i = 0; i < r.size(); ++i)
    r[i] -= ax[i];
  return r;
}
static double target(std::span<const double> b, double tol) { return tol * std::max(1.0, magnitude(b)); }
static double global_norm(std::span<const double> values, const Runtime &reductions) {
  return std::sqrt(reductions.sum(inner(values, values)));
}
SolveInfo cg(const LinearOperator &a, std::span<const double> b, std::span<double> x, const Preconditioner &m,
             double tol, Index max_iter, const IterationMonitor &monitor, const Runtime &reductions) {
  if (a.size() != b.size() || b.size() != x.size() || !std::isfinite(tol) || tol <= 0)
    throw Error("invalid CG arguments");
  Vector r = residual(a, b, x), z(r.size()), p(r.size()), ap(r.size());
  double stop = tol * std::max(1.0, global_norm(b, reductions)), rn = global_norm(r, reductions);
  if (rn <= stop)
    return {0, rn, true};
  m.apply(r, z);
  p = z;
  double rz = reductions.sum(inner(r, z));
  for (Index k = 0; k < max_iter; ++k) {
    a.apply(p, ap);
    double den = reductions.sum(inner(p, ap));
    if (den <= 0)
      return {k, rn, false};
    double alpha = rz / den;
    for (Index i = 0; i < x.size(); ++i) {
      x[i] += alpha * p[i];
      r[i] -= alpha * ap[i];
    }
    rn = global_norm(r, reductions);
    if (monitor)
      monitor(k + 1, rn);
    if (rn <= stop)
      return {k + 1, rn, true};
    m.apply(r, z);
    double next = reductions.sum(inner(r, z));
    if (std::abs(rz) < 1e-300)
      return {k + 1, rn, false};
    double beta = next / rz;
    for (Index i = 0; i < p.size(); ++i)
      p[i] = z[i] + beta * p[i];
    rz = next;
  }
  return {max_iter, rn, false};
}
SolveInfo gmres(const LinearOperator &a, std::span<const double> b, std::span<double> x,
                const Preconditioner &m, double tol, Index max_iter, Index restart,
                const IterationMonitor &monitor, const Runtime &reductions) {
  if (a.size() != b.size() || b.size() != x.size() || !std::isfinite(tol) || tol <= 0 || restart == 0)
    throw Error("invalid GMRES arguments");
  const Index n = b.size();
  auto dev = a.device();
  if (dev != m.device())
    throw Error("GMRES preconditioner memory space mismatch");
  auto product = [&](auto u, auto v) { return reductions.sum(dev ? dev->product(u, v) : inner(u, v)); };
  auto length = [&](auto u) { return std::sqrt(product(u, u)); };
  auto combine = [&](std::span<double> y, double alpha, std::span<const double> u, double scale) {
    if (dev)
      dev->combine(y, alpha, u, scale);
    else
      for (Index k = 0; k < n; ++k)
        y[k] = alpha * u[k] + (scale == 0 ? 0 : scale * y[k]);
  };
  const double stop = tol * std::max(1.0, length(b));
  Index total = 0;
  Index capacity = std::min(restart, max_iter);
  Index count = (2 * capacity + 3) * n;
  Vector host(dev ? 0 : count);
  std::unique_ptr<DeviceBuffer<>> workspace;
  if (dev)
    workspace = std::make_unique<DeviceBuffer<>>(*dev, count);
  auto data = dev ? workspace->view : std::span(host);
  auto r = data.first(n), w = data.subspan(n, n);
  std::vector<std::span<double>> v(capacity + 1), z(capacity);
  for (Index i = 0; i <= capacity; ++i)
    v[i] = data.subspan((2 + i) * n, n);
  for (Index i = 0; i < capacity; ++i)
    z[i] = data.subspan((3 + capacity + i) * n, n);
  for (;;) {
    a.apply(x, r);
    combine(r, 1, b, -1);
    double beta = length(r);
    if (beta <= stop || total == max_iter || !std::isfinite(beta))
      return {total, beta, beta <= stop && std::isfinite(beta)};
    Index width = std::min(restart, max_iter - total);
    std::vector<Vector> h(width + 1, Vector(width, 0));
    Vector cs(width), sn(width), g(width + 1, 0);
    combine(v[0], 1 / beta, r, 0);
    g[0] = beta;
    Index used = 0;
    for (Index j = 0; j < width; ++j) {
      m.apply(v[j], z[j]);
      a.apply(z[j], w);
      for (Index i = 0; i <= j; ++i) {
        h[i][j] = product(w, v[i]);
        combine(w, -h[i][j], v[i], 1);
      }
      h[j + 1][j] = length(w);
      bool happy_breakdown = h[j + 1][j] < 1e-30;
      if (h[j + 1][j] > 1e-30)
        combine(v[j + 1], 1 / h[j + 1][j], w, 0);
      for (Index i = 0; i < j; ++i) {
        double t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
        h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
        h[i][j] = t;
      }
      double d = std::hypot(h[j][j], h[j + 1][j]);
      if (d < 1e-300)
        break;
      cs[j] = h[j][j] / d;
      sn[j] = h[j + 1][j] / d;
      h[j][j] = d;
      h[j + 1][j] = 0;
      g[j + 1] = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      used = j + 1;
      ++total;
      if (monitor)
        monitor(total, std::abs(g[j + 1]));
      if (std::abs(g[j + 1]) <= stop || total == max_iter || happy_breakdown)
        break;
    }
    if (used == 0)
      return {total, beta, false};
    Vector y(used);
    for (Index i = used; i-- > 0;) {
      double s = g[i];
      for (Index j = i + 1; j < used; ++j)
        s -= h[i][j] * y[j];
      y[i] = s / h[i][i];
    }
    for (Index j = 0; j < used; ++j)
      combine(x, y[j], z[j], 1);
  }
}
SolveInfo bicgstab(const LinearOperator &a, std::span<const double> b, std::span<double> x,
                   const Preconditioner &m, double tol, Index max_iter, const IterationMonitor &monitor) {
  if (a.size() != b.size() || b.size() != x.size() || tol <= 0)
    throw Error("invalid BiCGStab arguments");
  const Index n = b.size();
  Vector r = residual(a, b, x), r0 = r, p(n, 0), v(n, 0), s(n), t(n), ph(n), sh(n);
  double stop = target(b, tol), rn = magnitude(r), rho = 1, alpha = 1, omega = 1;
  if (rn <= stop)
    return {0, rn, true};
  for (Index k = 0; k < max_iter; ++k) {
    double next = inner(r0, r);
    if (std::abs(next) < 1e-300)
      return {k, rn, false};
    double beta = (next / rho) * (alpha / omega);
    rho = next;
    for (Index i = 0; i < n; ++i)
      p[i] = r[i] + beta * (p[i] - omega * v[i]);
    m.apply(p, ph);
    a.apply(ph, v);
    double d = inner(r0, v);
    if (std::abs(d) < 1e-300)
      return {k, rn, false};
    alpha = rho / d;
    for (Index i = 0; i < n; ++i)
      s[i] = r[i] - alpha * v[i];
    if (magnitude(s) <= stop) {
      for (Index i = 0; i < n; ++i)
        x[i] += alpha * ph[i];
      if (monitor)
        monitor(k + 1, magnitude(s));
      return {k + 1, magnitude(s), true};
    }
    m.apply(s, sh);
    a.apply(sh, t);
    double tt = inner(t, t);
    if (tt < 1e-300)
      return {k, rn, false};
    omega = inner(t, s) / tt;
    if (std::abs(omega) < 1e-300)
      return {k, rn, false};
    for (Index i = 0; i < n; ++i) {
      x[i] += alpha * ph[i] + omega * sh[i];
      r[i] = s[i] - omega * t[i];
    }
    rn = magnitude(r);
    if (monitor)
      monitor(k + 1, rn);
    if (rn <= stop)
      return {k + 1, rn, true};
  }
  return {max_iter, rn, false};
}
} // namespace flotelle
