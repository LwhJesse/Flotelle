// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <flotelle/face_flux.h>

namespace flotelle {
struct Dual {
  double value = 0;
  Vector derivative;
  Dual() = default;
  Dual(double scalar) : value(scalar) {}
  Dual(double scalar, Index variables, Index active) : value(scalar), derivative(variables, 0) {
    if (active >= variables)
      throw Error("AD variable index out of range");
    derivative[active] = 1;
  }
};
inline Index derivative_size(const Dual &a, const Dual &b) {
  if (!a.derivative.empty() && !b.derivative.empty() && a.derivative.size() != b.derivative.size())
    throw Error("AD derivative size mismatch");
  return std::max(a.derivative.size(), b.derivative.size());
}
inline double derivative_at(const Dual &a, Index i) { return a.derivative.empty() ? 0 : a.derivative[i]; }
inline Dual operator+(const Dual &a, const Dual &b) {
  Dual out(a.value + b.value);
  out.derivative.resize(derivative_size(a, b));
  for (Index i = 0; i < out.derivative.size(); ++i)
    out.derivative[i] = derivative_at(a, i) + derivative_at(b, i);
  return out;
}
inline Dual operator-(const Dual &a, const Dual &b) {
  Dual out(a.value - b.value);
  out.derivative.resize(derivative_size(a, b));
  for (Index i = 0; i < out.derivative.size(); ++i)
    out.derivative[i] = derivative_at(a, i) - derivative_at(b, i);
  return out;
}
inline Dual operator*(const Dual &a, const Dual &b) {
  Dual out(a.value * b.value);
  out.derivative.resize(derivative_size(a, b));
  for (Index i = 0; i < out.derivative.size(); ++i)
    out.derivative[i] = derivative_at(a, i) * b.value + a.value * derivative_at(b, i);
  return out;
}
inline Dual operator/(const Dual &a, const Dual &b) {
  if (b.value == 0)
    throw Error("AD division by zero");
  Dual out(a.value / b.value);
  out.derivative.resize(derivative_size(a, b));
  for (Index i = 0; i < out.derivative.size(); ++i)
    out.derivative[i] = (derivative_at(a, i) - out.value * derivative_at(b, i)) / b.value;
  return out;
}
inline Dual sqrt(const Dual &a) {
  if (a.value <= 0)
    throw Error("AD square root domain error");
  Dual out(std::sqrt(a.value));
  out.derivative.resize(a.derivative.size());
  for (Index i = 0; i < a.derivative.size(); ++i)
    out.derivative[i] = a.derivative[i] / (2 * out.value);
  return out;
}
inline std::vector<Vector> euler_flux_jacobian(std::span<const double> state, double gamma, Vec3 normal,
                                               int dimension) {
  Index count = static_cast<Index>(dimension + 2);
  if (state.size() != count)
    throw Error("Euler Jacobian state size mismatch");
  std::vector<Dual> variables;
  variables.reserve(count);
  for (Index i = 0; i < count; ++i)
    variables.emplace_back(state[i], count, i);
  auto flux = euler_flux_generic<Dual>(variables, gamma, normal, dimension);
  std::vector<Vector> jacobian(count, Vector(count));
  for (Index i = 0; i < count; ++i)
    jacobian[i] = std::move(flux[i].derivative);
  return jacobian;
}
} // namespace flotelle
