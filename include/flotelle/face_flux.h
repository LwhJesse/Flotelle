// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <type_traits>

namespace flotelle {
// Shared arithmetic for host, tape and device callers. Buffers hold dimension + 2 components.
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
void ideal_face_flux(const Scalar *state, Scalar gamma, const double *normal, int dimension,
                     Scalar *flux, Scalar &pressure, Scalar &velocity_normal) {
  Scalar kinetic(0);
  velocity_normal = Scalar(0);
  for (int i = 0; i < dimension; ++i) {
    kinetic = kinetic + state[i + 1] * state[i + 1];
    velocity_normal = velocity_normal + state[i + 1] * Scalar(normal[i]);
  }
  kinetic = Scalar(0.5) * kinetic / state[0];
  velocity_normal = velocity_normal / state[0];
  pressure = Scalar(gamma - 1) * (state[dimension + 1] - kinetic);
  flux[0] = state[0] * velocity_normal;
  for (int i = 0; i < dimension; ++i)
    flux[i + 1] = state[i + 1] * velocity_normal + pressure * Scalar(normal[i]);
  flux[dimension + 1] = (state[dimension + 1] + pressure) * velocity_normal;
}
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
Scalar rusanov_component(Scalar fl, Scalar fr, Scalar speed, Scalar l, Scalar r) {
  return 0.5 * (fl + fr - speed * (r - l));
}
template <class Scalar>
std::vector<Scalar> euler_flux_generic(std::span<const Scalar> state, std::type_identity_t<Scalar> gamma, Vec3 normal,
                                       int dimension) {
  if (dimension != 2 && dimension != 3)
    throw Error("Euler flux dimension must be 2 or 3");
  Index count = static_cast<Index>(dimension + 2);
  if (state.size() != count)
    throw Error("Euler flux state size mismatch");
  std::vector<Scalar> flux(count);
  Scalar pressure, velocity_normal;
  ideal_face_flux(state.data(), gamma, normal.data(), dimension, flux.data(), pressure, velocity_normal);
  return flux;
}
} // namespace flotelle
