// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/kinematics.h>
#include <flotelle/mesh.h>

namespace flotelle {
enum class CoordinateFrame { reference, current };
struct ShapeFunction {
  double value;
  Vec3 derivative;
};
std::vector<ShapeFunction> evaluate_shape_functions(CellType type, Vec3 local);
std::vector<ShapeFunction> quadratic_simplex_shapes(CellType type, Vec3 local);
inline constexpr std::array<std::pair<Index, Index>, 6> simplex_edges{{{0,1},{1,2},{2,0},{0,3},{1,3},{2,3}}};
std::vector<Index> face_nodes(const Mesh &, const Face &, Index cell);
struct SurfacePoint { Vec3 reference, position, normal; double weight; };
std::vector<SurfacePoint> simplex_face_quadrature(const Mesh &, const Face &, Index cell, int order);
void rebuild_curved_geometry(Mesh &);
struct QuadraticSimplex {
  CellType type;
  std::vector<Point> nodes;
  Vec3 map(Vec3 local, CoordinateFrame frame = CoordinateFrame::current) const;
  Tensor3 jacobian(Vec3 local, CoordinateFrame frame = CoordinateFrame::current) const;
  std::vector<Vec3> gradients(Vec3 local) const;
  double integrate(const std::function<double(Vec3)> &function, int order = 5) const;
  std::vector<Vector> diffusion_matrix(double diffusivity, int order = 5) const;
};
Vec3 map_cell_coordinate(const Mesh &mesh, Index cell, Vec3 local, CoordinateFrame frame);
Tensor3 inverse(Tensor3);
Tensor3 cell_jacobian(const Mesh &mesh, Index cell, Vec3 local, CoordinateFrame frame);
Tensor3 cell_deformation_gradient(const Mesh &mesh, Index cell, Vec3 local);
std::vector<Vec3> physical_shape_gradients(const Mesh &mesh, Index cell, Vec3 local);
// Cell-center distance to the selected physical boundary faces. In 2D the
// faces are treated as segments; in 3D polygon faces are triangulated.
Vector wall_distance(const Mesh &, std::span<const std::string> boundaries);
inline constexpr std::string_view wall_distance_metric = "flotelle.wall_distance";
} // namespace flotelle
