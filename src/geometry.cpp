// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <flotelle/geometry.h>
#include <flotelle/reference_elements.h>

namespace flotelle {
std::vector<ShapeFunction> evaluate_shape_functions(CellType type, Vec3 x) {
  double r = x[0], s = x[1], t = x[2];
  auto quad = [r, s]() {
    return std::array<ShapeFunction, 4>{
        ShapeFunction{(1 - r) * (1 - s), {-(1 - s), -(1 - r), 0}}, ShapeFunction{r * (1 - s), {1 - s, -r, 0}},
        ShapeFunction{r * s, {s, r, 0}}, ShapeFunction{(1 - r) * s, {-s, 1 - r, 0}}};
  };
  switch (type) {
  case CellType::triangle:
    return {{1 - r - s, {-1, -1, 0}}, {r, {1, 0, 0}}, {s, {0, 1, 0}}};
  case CellType::quadrilateral: {
    auto q = quad();
    return {q.begin(), q.end()};
  }
  case CellType::tetrahedron:
    return {{1 - r - s - t, {-1, -1, -1}}, {r, {1, 0, 0}}, {s, {0, 1, 0}}, {t, {0, 0, 1}}};
  case CellType::hexahedron: {
    auto q = quad();
    std::vector<ShapeFunction> result;
    for (const auto &base : q)
      result.push_back(
          {base.value * (1 - t), {(1 - t) * base.derivative[0], (1 - t) * base.derivative[1], -base.value}});
    for (const auto &top : q)
      result.push_back({top.value * t, {t * top.derivative[0], t * top.derivative[1], top.value}});
    return result;
  }
  case CellType::prism: {
    std::array<ShapeFunction, 3> triangle = {ShapeFunction{1 - r - s, {-1, -1, 0}},
                                             ShapeFunction{r, {1, 0, 0}}, ShapeFunction{s, {0, 1, 0}}};
    std::vector<ShapeFunction> result;
    for (const auto &base : triangle)
      result.push_back(
          {base.value * (1 - t), {(1 - t) * base.derivative[0], (1 - t) * base.derivative[1], -base.value}});
    for (const auto &top : triangle)
      result.push_back({top.value * t, {t * top.derivative[0], t * top.derivative[1], top.value}});
    return result;
  }
  case CellType::pyramid: {
    auto q = quad();
    std::vector<ShapeFunction> result;
    for (const auto &base : q)
      result.push_back(
          {base.value * (1 - t), {(1 - t) * base.derivative[0], (1 - t) * base.derivative[1], -base.value}});
    result.push_back({t, {0, 0, 1}});
    return result;
  }
  case CellType::polyhedron:
    throw Error("polyhedron has no canonical reference mapping");
  }
  throw Error("unknown cell type");
}
static Vec3 coordinate(const Point &point, CoordinateFrame frame) {
  return frame == CoordinateFrame::reference ? point.reference : point.current;
}
Vec3 map_cell_coordinate(const Mesh &mesh, Index cell, Vec3 local, CoordinateFrame frame) {
  const auto &element = mesh.cells.at(cell);
  auto shape = element.quadratic() ? quadratic_simplex_shapes(element.type, local)
                                   : evaluate_shape_functions(element.type, local);
  if (shape.size() != element.vertices.size())
    throw Error("cell shape/vertex count mismatch");
  Vec3 result{};
  for (Index i = 0; i < shape.size(); ++i)
    result = result + shape[i].value * coordinate(mesh.points.at(element.vertices[i]), frame);
  return result;
}
Tensor3 cell_jacobian(const Mesh &mesh, Index cell, Vec3 local, CoordinateFrame frame) {
  const auto &element = mesh.cells.at(cell);
  auto shape = element.quadratic() ? quadratic_simplex_shapes(element.type, local)
                                   : evaluate_shape_functions(element.type, local);
  if (shape.size() != element.vertices.size())
    throw Error("cell shape/vertex count mismatch");
  Tensor3 jacobian{};
  for (Index vertex = 0; vertex < shape.size(); ++vertex) {
    Vec3 x = coordinate(mesh.points.at(element.vertices[vertex]), frame);
    for (int row = 0; row < mesh.dimension; ++row)
      for (int column = 0; column < mesh.dimension; ++column)
        jacobian[static_cast<Index>(row)][static_cast<Index>(column)] +=
            x[static_cast<Index>(row)] * shape[vertex].derivative[static_cast<Index>(column)];
  }
  if (mesh.dimension == 2)
    jacobian[2][2] = 1;
  if (element.quadratic() && !(determinant(jacobian) > 0))
    throw Error("inverted quadratic simplex");
  return jacobian;
}
Tensor3 inverse(Tensor3 a) {
  double det = determinant(a);
  if (std::abs(det) < 1e-20)
    throw Error("singular reference cell Jacobian");
  Tensor3 result{};
  result[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
  result[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
  result[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
  result[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
  result[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
  result[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
  result[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
  result[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
  result[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
  return result;
}
Tensor3 cell_deformation_gradient(const Mesh &mesh, Index cell, Vec3 local) {
  return multiply(cell_jacobian(mesh, cell, local, CoordinateFrame::current),
                  inverse(cell_jacobian(mesh, cell, local, CoordinateFrame::reference)));
}
std::vector<Vec3> physical_shape_gradients(const Mesh &mesh, Index cell, Vec3 local) {
  auto transform = transpose(inverse(cell_jacobian(mesh, cell, local, CoordinateFrame::current)));
  const auto &element = mesh.cells.at(cell);
  auto shapes = element.quadratic() ? quadratic_simplex_shapes(element.type, local)
                                    : evaluate_shape_functions(element.type, local);
  std::vector<Vec3> gradients(shapes.size());
  for (Index basis = 0; basis < shapes.size(); ++basis)
    for (Index axis = 0; axis < 3; ++axis)
      gradients[basis][axis] = dot(transform[axis], shapes[basis].derivative);
  return gradients;
}
namespace {
double segment_distance(Vec3 p, Vec3 a, Vec3 b) {
  auto ab = b - a;
  double d = dot(ab, ab);
  if (!(d > 0)) return norm(p - a);
  double t = std::clamp(dot(p - a, ab) / d, 0.0, 1.0);
  return norm(p - (a + t * ab));
}
double triangle_distance(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  auto ab = b - a, ac = c - a, ap = p - a;
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return norm(ap);
  auto bp = p - b;
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return norm(bp);
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    double v = d1 / (d1 - d3);
    return norm(p - (a + v * ab));
  }
  auto cp = p - c;
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return norm(cp);
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    double w = d2 / (d2 - d6);
    return norm(p - (a + w * ac));
  }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return norm(p - (b + w * (c - b)));
  }
  double denom = 1.0 / (va + vb + vc);
  double v = vb * denom, w = vc * denom;
  return norm(p - (a + v * ab + w * ac));
}
}
Vector wall_distance(const Mesh &mesh, std::span<const std::string> boundaries) {
  if (boundaries.empty()) throw Error("wall distance requires at least one wall boundary");
  std::set<std::string> selected(boundaries.begin(), boundaries.end());
  std::vector<const Face *> walls;
  for (const auto &face : mesh.faces)
    if (!face.neighbor && selected.contains(face.boundary)) walls.push_back(&face);
  if (walls.empty()) throw Error("wall distance found no selected boundary faces");
  Vector result(mesh.cells.size(), std::numeric_limits<double>::infinity());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    Vec3 p = mesh.cells[cell].center;
    for (const auto *face : walls) {
      if (mesh.dimension == 2) {
        if (face->vertices.size() < 2) throw Error("invalid wall edge");
        result[cell] = std::min(result[cell], segment_distance(
            p, mesh.points.at(face->vertices[0]).current, mesh.points.at(face->vertices[1]).current));
      } else {
        if (face->vertices.size() < 3) throw Error("invalid wall face");
        Vec3 a = mesh.points.at(face->vertices[0]).current;
        for (Index i = 1; i + 1 < face->vertices.size(); ++i)
          result[cell] = std::min(result[cell], triangle_distance(
              p, a, mesh.points.at(face->vertices[i]).current, mesh.points.at(face->vertices[i + 1]).current));
      }
    }
    if (!(result[cell] >= 0 && std::isfinite(result[cell]))) throw Error("invalid wall distance");
  }
  return result;
}
std::vector<ShapeFunction> quadratic_simplex_shapes(CellType type, Vec3 local) {
  if (type != CellType::triangle && type != CellType::tetrahedron)
    throw Error("quadratic simplex requires a triangle or tetrahedron");
  const auto linear = evaluate_shape_functions(type, local);
  std::vector<ShapeFunction> shapes;
  for (const auto &node : linear)
    shapes.push_back({node.value * (2 * node.value - 1), (4 * node.value - 1) * node.derivative});

  for (auto [first, second] : simplex_edges) {
    if (second >= linear.size())
      break;
    const auto &left = linear[first], &right = linear[second];
    shapes.push_back(
        {4 * left.value * right.value, 4 * (left.value * right.derivative + right.value * left.derivative)});
  }
  return shapes;
}
Vec3 QuadraticSimplex::map(Vec3 local, CoordinateFrame frame) const {
  auto shapes = quadratic_simplex_shapes(type, local);
  if (shapes.size() != nodes.size())
    throw Error("quadratic geometry node count mismatch");
  Vec3 result{};
  for (Index index = 0; index < nodes.size(); ++index)
    result = result + shapes[index].value * coordinate(nodes[index], frame);
  return result;
}
Tensor3 QuadraticSimplex::jacobian(Vec3 local, CoordinateFrame frame) const {
  auto shapes = quadratic_simplex_shapes(type, local);
  if (shapes.size() != nodes.size())
    throw Error("quadratic geometry node count mismatch");
  Tensor3 result{};
  Index dimension = type == CellType::triangle ? 2 : 3;
  if (dimension == 2)
    result[2][2] = 1;
  for (Index index = 0; index < nodes.size(); ++index)
    for (Index axis = 0; axis < dimension; ++axis)
      result[axis] = result[axis] + coordinate(nodes[index], frame)[axis] * shapes[index].derivative;
  double volume = determinant(result);
  if (!(volume > 0 && std::isfinite(volume)))
    throw Error("inverted quadratic simplex");
  return result;
}
std::vector<Vec3> QuadraticSimplex::gradients(Vec3 local) const {
  auto transform = transpose(inverse(jacobian(local)));
  std::vector<Vec3> gradients;
  for (const auto &shape : quadratic_simplex_shapes(type, local))
    gradients.push_back({dot(transform[0], shape.derivative), dot(transform[1], shape.derivative),
                         dot(transform[2], shape.derivative)});
  return gradients;
}
double QuadraticSimplex::integrate(const std::function<double(Vec3)> &function, int order) const {
  GaussQuadrature rule;
  auto points = rule.points(type, order);
  auto weights = rule.weights(type, order);
  double result = 0;
  for (Index index = 0; index < points.size(); ++index)
    result += function(map(points[index])) * weights[index] * determinant(jacobian(points[index]));
  return result;
}
std::vector<Vector> QuadraticSimplex::diffusion_matrix(double diffusivity, int order) const {
  if (!(diffusivity > 0 && std::isfinite(diffusivity)))
    throw Error("invalid quadratic diffusion coefficient");
  GaussQuadrature rule;
  auto points = rule.points(type, order);
  auto weights = rule.weights(type, order);
  std::vector<Vector> matrix(nodes.size(), Vector(nodes.size()));
  for (Index index = 0; index < points.size(); ++index) {
    auto basis = gradients(points[index]);
    double weight = weights[index] * determinant(jacobian(points[index])) * diffusivity;
    for (Index row = 0; row < nodes.size(); ++row)
      for (Index column = 0; column < nodes.size(); ++column)
        matrix[row][column] += weight * dot(basis[row], basis[column]);
  }
  return matrix;
}
static std::vector<Vec3> corners_of(CellType type) {
  std::vector<Vec3> x{{}, {1, 0, 0}, {0, 1, 0}};
  if (type == CellType::tetrahedron)
    x.push_back({0, 0, 1});
  if (type == CellType::quadrilateral || type == CellType::hexahedron)
    x.insert(x.begin() + 2, {1, 1, 0});
  if (type == CellType::prism || type == CellType::hexahedron)
    for (Index i = 0, n = x.size(); i < n; ++i)
      x.push_back(x[i] + Vec3{0, 0, 1});
  if (type == CellType::pyramid || type == CellType::polyhedron)
    throw Error("unsupported nodal element");
  return x;
}
static std::vector<Vec3> face_corners(const Mesh &m, const Face &f, Index c) {
  auto &cell = m.cells.at(c);
  auto corners = corners_of(cell.type);
  std::vector<Vec3> result;
  if (f.vertices.size() != Index(m.dimension) && !(m.dimension == 3 && f.vertices.size() == 4))
    throw Error("invalid face arity");
  for (auto id : f.vertices) {
    auto it = std::ranges::find(cell.vertices, id);
    auto i = Index(it - cell.vertices.begin());
    if (i >= corners.size())
      throw Error("invalid face corner");
    result.push_back(corners[i]);
  }
  return result;
}
static std::vector<Vec3> lattice(CellType type, int p) {
  if (p < 1 || p > 128)
    throw Error("unsupported nodal order (implementation limit 128)");
  auto nodes = corners_of(type);
  bool tensor = type == CellType::quadrilateral || type == CellType::hexahedron;
  bool tet = type == CellType::tetrahedron;
  if (!tensor && type != CellType::prism)
    for (auto [a, b] : simplex_edges)
      if (b < nodes.size() && (tet || b < 3))
        for (int k = 1; k < p; ++k)
          nodes.push_back(((p - k) * nodes[a] + k * nodes[b]) / p);
  int depth = tet || type == CellType::hexahedron || type == CellType::prism ? p : 0;
  for (int z = 0; z <= depth; ++z)
    for (int y = 0; y <= p; ++y)
      for (int x = 0; x <= p; ++x) {
        int first = p - x - y - (tet ? z : 0);
        if (!tensor && first < 0)
          continue;
        if (tensor || type == CellType::prism) {
          if (x % p == 0 && y % p == 0 && z % p == 0)
            continue;
        } else if ((x > 0) + (y > 0) + (z > 0) + (first > 0) <= 2)
          continue;
        nodes.push_back(Vec3{double(x), double(y), double(z)} / p);
      }
  return nodes;
}
SimplexElement::SimplexElement(const Mesh &mesh, Index cell, int order)
    : mesh_(mesh), revision_(mesh.geometry_token()), cell_(cell), p_(order),
      nodes_(lattice(mesh.cells.at(cell).type, order)) {}
// Cardinal polynomials on equispaced simplex and product lattices.
// Differentiate the product directly so node evaluations never divide by zero.
std::vector<ShapeFunction> SimplexElement::shapes(Vec3 local) const {
  revision_.check();
  auto type = mesh_.cells[cell_].type;
  bool tensor = type == CellType::quadrilateral || type == CellType::hexahedron;
  Index simplex_dim = tensor ? 0 : type == CellType::tetrahedron ? 3 : 2;
  std::vector<ShapeFunction> basis;
  basis.reserve(size());
  for (auto node : nodes_) {
    ShapeFunction s{1, {}};
    auto multiply = [&](int count, double lambda, Vec3 gradient) {
      for (int j = 0; j < count; ++j) {
        double value = (p_ * lambda - j) / (j + 1);
        s.derivative = value * s.derivative + (p_ * s.value / (j + 1)) * gradient;
        s.value *= value;
      }
    };
    int count = p_;
    double lambda = 1;
    Vec3 gradient{};
    for (Index i = 0; i < static_cast<Index>(mesh_.dimension); ++i) {
      int k = int(std::lround(p_ * node[i]));
      Vec3 axis{};
      axis[i] = 1;
      multiply(k, local[i], axis);
      if (i < simplex_dim) {
        count -= k;
        lambda -= local[i];
        gradient[i] = -1;
      } else
        multiply(p_ - k, 1 - local[i], -1. * axis);
    }
    if (simplex_dim)
      multiply(count, lambda, gradient);
    basis.push_back(s);
  }
  auto transform = transpose(inverse(cell_jacobian(mesh_, cell_, local, CoordinateFrame::current)));
  for (auto &shape : basis) {
    auto gradient = shape.derivative;
    for (Index d = 0; d < 3; ++d)
      shape.derivative[d] = dot(transform[d], gradient);
  }
  return basis;
}
double SimplexElement::evaluate(std::span<const double> values, Vec3 local) const {
  if (values.size() != size())
    throw Error("invalid simplex coefficients");
  auto basis = shapes(local);
  double value = 0;
  for (Index i = 0; i < size(); ++i)
    value += values[i] * basis[i].value;
  return value;
}
std::vector<Index> SimplexElement::trace_nodes(const Face &face) const {
  revision_.check();
  auto corners = face_corners(mesh_, face, cell_);
  std::vector<Vec3> points;
  if (corners.size() == 2) {
    points = corners;
    for (int j = 1; j < p_; ++j)
      points.push_back(corners[0] + (double(j) / p_) * (corners[1] - corners[0]));
  } else {
    for (auto x : lattice(corners.size() == 3 ? CellType::triangle : CellType::quadrilateral, p_))
      points.push_back(corners[0] + x[0] * (corners[1] - corners[0]) + x[1] * (corners.back() - corners[0]));
  }
  std::vector<Index> result;
  for (auto point : points) {
    auto it = std::ranges::find_if(nodes_, [&](Vec3 x) { return norm(x - point) < 1e-12; });
    if (it == nodes_.end())
      throw Error("missing trace node");
    result.push_back(Index(it - nodes_.begin()));
  }
  return result;
}
std::vector<Index> face_nodes(const Mesh &mesh, const Face &face, Index cell) {
  auto nodes = face.vertices;
  const auto &c = mesh.cells.at(cell);
  if (!c.quadratic())
    return nodes;
  nodes.clear();
  for (Index i : SimplexElement(mesh, cell, 2).trace_nodes(face))
    nodes.push_back(c.vertices.at(i));
  return nodes;
}
std::vector<SurfacePoint> simplex_face_quadrature(const Mesh &m, const Face &face, Index cell, int order) {
  auto corners = face_corners(m, face, cell);
  Vec3 a = corners.front(), u = corners[1] - a, v = corners.back() - a;
  bool planar = m.dimension == 2;
  Vec3 center{};
  auto all = corners_of(m.cells[cell].type);
  for (auto x : all)
    center = center + x / double(all.size());
  auto area = [&](Vec3 x, Vec3 y) { return planar ? Vec3{x[1], -x[0], 0} : cross(x, y); };
  double sign = dot(area(u, v), a - center) > 0 ? 1 : -1;
  std::vector<SurfacePoint> out;
  auto add = [&](double s, double t, double w) {
    Vec3 r = a + s * u + t * v;
    auto J = cell_jacobian(m, cell, r, CoordinateFrame::current);
    auto transform = [&](Vec3 d) { return Vec3{dot(J[0], d), dot(J[1], d), dot(J[2], d)}; };
    Vec3 n = sign * (determinant(J) > 0 ? 1. : -1.) * area(transform(u), transform(v));
    if (!(norm(n) > 0))
      throw Error("degenerate simplex surface");
    out.push_back({r, map_cell_coordinate(m, cell, r, CoordinateFrame::current), unit(n), w * norm(n)});
  };
  if (planar) {
    for (auto [s, w] : GaussQuadrature::line(order))
      add(s, 0, w);
  } else {
    GaussQuadrature rule(order);
    auto type = corners.size() == 3 ? CellType::triangle : CellType::quadrilateral;
    auto q = rule.points(type, order);
    auto w = rule.weights(type, order);
    for (Index i = 0; i < q.size(); ++i)
      add(q[i][0], q[i][1], w[i]);
  }
  return out;
}
void rebuild_curved_geometry(Mesh &m) {
  GaussQuadrature rule;
  for (Index i = 0; i < m.cells.size(); ++i) {
    auto &c = m.cells[i];
    if (!c.quadratic())
      continue;
    if ((m.dimension == 2) != (c.type == CellType::triangle))
      throw Error("quadratic simplex dimension mismatch");
    c.volume = 0;
    c.center = {};
    visit_quadrature(m, i, rule, 5, [&](const auto &q) {
      c.volume += q.weight;
      c.center = c.center + q.weight * q.position;
    });
    c.center = c.center / c.volume;
  }
  for (auto &f : m.faces) {
    if (!m.cells.at(f.owner).quadratic() && (!f.neighbor || !m.cells.at(*f.neighbor).quadratic()))
      continue;
    if (f.neighbor && face_nodes(m, f, f.owner) != face_nodes(m, f, *f.neighbor))
      throw Error("inconsistent curved interface nodes");
    f.area = 0;
    f.center = {};
    Vec3 integrated{};
    for (auto &q : simplex_face_quadrature(m, f, f.owner, 13)) {
      f.area += q.weight;
      f.center = f.center + q.weight * q.position;
      integrated = integrated + q.weight * q.normal;
    }
    f.center = f.center / f.area;
    f.normal = unit(integrated);
  }
}
} // namespace flotelle
