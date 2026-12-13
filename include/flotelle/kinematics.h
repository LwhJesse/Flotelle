// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>

namespace flotelle {
using Tensor3 = std::array<std::array<double, 3>, 3>;
inline Tensor3 identity_tensor() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }
inline Tensor3 transpose(Tensor3 a) {
  Tensor3 t{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      t[static_cast<Index>(i)][static_cast<Index>(j)] = a[static_cast<Index>(j)][static_cast<Index>(i)];
  return t;
}
inline Tensor3 multiply(Tensor3 a, Tensor3 b) {
  Tensor3 c{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        c[static_cast<Index>(i)][static_cast<Index>(j)] +=
            a[static_cast<Index>(i)][static_cast<Index>(k)] * b[static_cast<Index>(k)][static_cast<Index>(j)];
  return c;
}
inline double determinant(Tensor3 f) {
  return f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1]) -
         f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0]) +
         f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
}
struct Kinematics {
  Tensor3 displacement_gradient{};
  Tensor3 velocity_gradient{};
  Vec3 velocity{}, local_acceleration{};
  Vec3 acceleration() const {
    Vec3 convective{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        convective[static_cast<Index>(i)] +=
            velocity_gradient[static_cast<Index>(i)][static_cast<Index>(j)] * velocity[static_cast<Index>(j)];
    return local_acceleration + convective;
  }
  Tensor3 deformation_gradient() const {
    auto f = identity_tensor();
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        f[static_cast<Index>(i)][static_cast<Index>(j)] +=
            displacement_gradient[static_cast<Index>(i)][static_cast<Index>(j)];
    return f;
  }
  double jacobian() const { return determinant(deformation_gradient()); }
  Tensor3 small_strain() const {
    Tensor3 e{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        e[static_cast<Index>(i)][static_cast<Index>(j)] =
            0.5 * (displacement_gradient[static_cast<Index>(i)][static_cast<Index>(j)] +
                   displacement_gradient[static_cast<Index>(j)][static_cast<Index>(i)]);
    return e;
  }
  Tensor3 green_lagrange_strain() const {
    auto f = deformation_gradient(), c = multiply(transpose(f), f);
    for (int i = 0; i < 3; ++i)
      c[static_cast<Index>(i)][static_cast<Index>(i)] -= 1;
    for (auto &row : c)
      for (double &v : row)
        v *= 0.5;
    return c;
  }
  Tensor3 strain_rate() const {
    Tensor3 e{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        e[static_cast<Index>(i)][static_cast<Index>(j)] =
            0.5 * (velocity_gradient[static_cast<Index>(i)][static_cast<Index>(j)] +
                   velocity_gradient[static_cast<Index>(j)][static_cast<Index>(i)]);
    return e;
  }
};
enum class ReferenceFrame { eulerian, lagrangian, ale };
} // namespace flotelle
