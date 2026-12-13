// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flotelle {
using Index = std::size_t;
using Vector = std::vector<double>;
using Vec3 = std::array<double, 3>;
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 operator*(double s, Vec3 a) { return {s * a[0], s * a[1], s * a[2]}; }
inline Vec3 operator/(Vec3 a, double s) { return {a[0] / s, a[1] / s, a[2] / s}; }
inline double dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 unit(Vec3 a) {
  const double n = norm(a);
  if (n <= 0)
    throw std::invalid_argument("zero vector");
  return a / n;
}

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
  ~Error() override;
};
inline void check_finite(std::span<const double> data) {
  for (double value : data) {
    if (std::isnan(value)) throw Error("NaN detected");
    if (std::isinf(value)) throw Error("Inf detected");
  }
}

struct Runtime {
  virtual ~Runtime() = default;
  virtual double sum(double local) const { return local; }
  virtual double maximum(double local) const { return local; }
  virtual void exchange(std::span<double>) const {}
  virtual void barrier() const {}
  virtual Index rank() const { return 0; }
  virtual Index size() const { return 1; }
};

struct ExecutionBackend {
  virtual ~ExecutionBackend() = default;
};
// Synchronous. All invocations complete before the caller regains control.
struct HostExecution : virtual ExecutionBackend {
  virtual void for_each(Index n, const std::function<void(Index)> &f) const {
    for (Index i = 0; i < n; ++i)
      f(i);
  }
};
} // namespace flotelle
