// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/field.h>
#include <flotelle/kinematics.h>
#include <flotelle/mesh.h>

namespace flotelle {
struct FieldDerivatives {
  Index entities = 0, components = 0;
  std::vector<Vec3> gradients;
  std::vector<Tensor3> hessians;
  const Vec3 &gradient(Index entity, Index component) const {
    return gradients.at(entity * components + component);
  }
  const Tensor3 &hessian(Index entity, Index component) const {
    return hessians.at(entity * components + component);
  }
};
FieldDerivatives reconstruct_cell_derivatives(const Mesh &mesh, const Field<double> &field, Index level = 0);
} // namespace flotelle
