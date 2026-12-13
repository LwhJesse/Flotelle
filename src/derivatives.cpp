// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/derivatives.h>
#include <set>

namespace flotelle {
static Vector polynomial_basis(Vec3 delta, int dimension) {
  double x = delta[0], y = delta[1], z = delta[2];
  if (dimension == 2)
    return {x, y, 0.5 * x * x, x * y, 0.5 * y * y};
  return {x, y, z, 0.5 * x * x, x * y, x * z, 0.5 * y * y, y * z, 0.5 * z * z};
}
static Vector solve_polynomial(std::vector<Vector> matrix, Vector rhs) {
  Index n = rhs.size();
  for (Index k = 0; k < n; ++k) {
    Index pivot = k;
    for (Index i = k + 1; i < n; ++i)
      if (std::abs(matrix[i][k]) > std::abs(matrix[pivot][k]))
        pivot = i;
    if (std::abs(matrix[pivot][k]) < 1e-20)
      throw Error("cell derivative stencil is rank deficient");
    std::swap(matrix[k], matrix[pivot]);
    std::swap(rhs[k], rhs[pivot]);
    double diagonal = matrix[k][k];
    for (Index j = k; j < n; ++j)
      matrix[k][j] /= diagonal;
    rhs[k] /= diagonal;
    for (Index i = 0; i < n; ++i)
      if (i != k) {
        double factor = matrix[i][k];
        for (Index j = k; j < n; ++j)
          matrix[i][j] -= factor * matrix[k][j];
        rhs[i] -= factor * rhs[k];
      }
  }
  return rhs;
}
FieldDerivatives reconstruct_cell_derivatives(const Mesh &mesh, const Field<double> &field, Index level) {
  mesh.validate();
  if (field.location() != Location::cell || field.entities() != mesh.cells.size() ||
      level >= field.time_levels() || mesh.neighbors.size() != mesh.cells.size())
    throw Error("incompatible cell derivative field");
  FieldDerivatives result;
  result.entities = field.entities();
  result.components = field.components();
  result.gradients.resize(result.entities * result.components);
  result.hessians.resize(result.gradients.size());
  Index unknowns = mesh.dimension == 2 ? 5 : 9;
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    std::set<Index> stencil{cell};
    std::vector<Index> frontier{cell};
    for (int ring = 0; ring < 2; ++ring) {
      std::vector<Index> next;
      for (Index current : frontier)
        for (Index neighbor : mesh.neighbors[current])
          if (stencil.insert(neighbor).second)
            next.push_back(neighbor);
      frontier = std::move(next);
    }
    if (stencil.size() < unknowns + 1)
      throw Error("insufficient cells for quadratic reconstruction");
    for (Index component = 0; component < field.components(); ++component) {
      std::vector<Vector> normal(unknowns, Vector(unknowns, 0));
      Vector rhs(unknowns, 0);
      for (Index neighbor : stencil) {
        if (neighbor == cell)
          continue;
        Vec3 delta = mesh.cells[neighbor].center - mesh.cells[cell].center;
        Vector basis = polynomial_basis(delta, mesh.dimension);
        double difference = field.value(neighbor, component, level) - field.value(cell, component, level);
        double weight = 1 / std::max(1e-30, dot(delta, delta));
        for (Index i = 0; i < unknowns; ++i) {
          rhs[i] += weight * basis[i] * difference;
          for (Index j = 0; j < unknowns; ++j)
            normal[i][j] += weight * basis[i] * basis[j];
        }
      }
      Vector coefficients = solve_polynomial(std::move(normal), std::move(rhs));
      Index target = cell * field.components() + component;
      Vec3 &gradient = result.gradients[target];
      Tensor3 &hessian = result.hessians[target];
      for (int axis = 0; axis < mesh.dimension; ++axis)
        gradient[static_cast<Index>(axis)] = coefficients[static_cast<Index>(axis)];
      if (mesh.dimension == 2) {
        hessian[0][0] = coefficients[2];
        hessian[0][1] = hessian[1][0] = coefficients[3];
        hessian[1][1] = coefficients[4];
      } else {
        hessian[0][0] = coefficients[3];
        hessian[0][1] = hessian[1][0] = coefficients[4];
        hessian[0][2] = hessian[2][0] = coefficients[5];
        hessian[1][1] = coefficients[6];
        hessian[1][2] = hessian[2][1] = coefficients[7];
        hessian[2][2] = coefficients[8];
      }
    }
  }
  return result;
}
} // namespace flotelle
