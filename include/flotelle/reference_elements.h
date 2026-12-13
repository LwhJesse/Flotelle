// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/geometry.h>
#include <flotelle/interfaces.h>
#include <numbers>

namespace flotelle {
class LinearReferenceBasis final : public BasisFunctions {
public:
  Index size(CellType type, int order) const override {
    if (order != 1)
      throw Error("linear reference basis requires order one");
    switch (type) {
    case CellType::triangle:
      return 3;
    case CellType::quadrilateral:
      return 4;
    case CellType::tetrahedron:
      return 4;
    case CellType::hexahedron:
      return 8;
    case CellType::prism:
      return 6;
    case CellType::pyramid:
      return 5;
    case CellType::polyhedron:
      throw Error("polyhedron has no canonical basis");
    }
    throw Error("unknown reference cell");
  }
  void evaluate(CellType type, int order, Vec3 local, std::span<double> values) const override {
    if (values.size() != size(type, order))
      throw Error("reference basis output size mismatch");
    auto shapes = evaluate_shape_functions(type, local);
    for (Index i = 0; i < values.size(); ++i)
      values[i] = shapes[i].value;
  }
};
class CentroidQuadrature final : public QuadratureRule {
public:
  std::span<const Vec3> points(CellType type, int order) const override {
    if (order != 1)
      throw Error("centroid quadrature is first order");
    static constexpr std::array<Vec3, 1> triangle{{{1.0 / 3, 1.0 / 3, 0}}};
    static constexpr std::array<Vec3, 1> quadrilateral{{{0.5, 0.5, 0}}};
    static constexpr std::array<Vec3, 1> tetrahedron{{{0.25, 0.25, 0.25}}};
    static constexpr std::array<Vec3, 1> hexahedron{{{0.5, 0.5, 0.5}}};
    static constexpr std::array<Vec3, 1> prism{{{1.0 / 3, 1.0 / 3, 0.5}}};
    static constexpr std::array<Vec3, 1> pyramid{{{0.5, 0.5, 0.25}}};
    switch (type) {
    case CellType::triangle:
      return triangle;
    case CellType::quadrilateral:
      return quadrilateral;
    case CellType::tetrahedron:
      return tetrahedron;
    case CellType::hexahedron:
      return hexahedron;
    case CellType::prism:
      return prism;
    case CellType::pyramid:
      return pyramid;
    case CellType::polyhedron:
      throw Error("polyhedron has no canonical quadrature");
    }
    throw Error("unknown reference cell");
  }
  std::span<const double> weights(CellType type, int order) const override {
    points(type, order);
    static constexpr std::array<double, 1> unit{{1}};
    static constexpr std::array<double, 1> half{{0.5}};
    static constexpr std::array<double, 1> third{{1.0 / 3}};
    static constexpr std::array<double, 1> sixth{{1.0 / 6}};
    switch (type) {
    case CellType::triangle:
    case CellType::prism:
      return half;
    case CellType::tetrahedron:
      return sixth;
    case CellType::pyramid:
      return third;
    case CellType::quadrilateral:
    case CellType::hexahedron:
      return unit;
    case CellType::polyhedron:
      break;
    }
    throw Error("unknown reference cell");
  }
};
class GaussQuadrature final : public QuadratureRule {
  int maximum_;

public:
  explicit GaussQuadrature(int maximum = 15) : maximum_(maximum) {}
  std::span<const Vec3> points(CellType type, int order) const override { return rule(type, order).points; }
  std::span<const double> weights(CellType type, int order) const override { return rule(type, order).weights; }

private:
  struct Data {
    std::vector<Vec3> points;
    Vector weights;
  };
public:
  static std::vector<std::pair<double, double>> line(int degree) {
    if (degree < 1 || degree > 512)
      throw Error("invalid line quadrature degree");
    int count = degree / 2 + 1;
    std::vector<std::pair<double, double>> nodes;
    for (int node = 0; node < count; ++node) {
      double root = std::cos(std::numbers::pi * (node + 0.75) / (count + 0.5));
      for (int iteration = 0;; ++iteration) {
        if (iteration == 32)
          throw Error("Gauss node did not converge");
        double previous = 1, current = root;
        for (int degree_index = 2; degree_index <= count; ++degree_index) {
          double next = ((2 * degree_index - 1) * root * current - (degree_index - 1) * previous) / degree_index;
          previous = current;
          current = next;
        }
        double derivative = count * (previous - root * current) / (1 - root * root);
        double step = current / derivative;
        if (std::abs(step) < 1e-15) {
          nodes.emplace_back((1 - root) / 2, 1 / ((1 - root * root) * derivative * derivative));
          break;
        }
        root -= step;
      }
    }
    return nodes;
  }
private:
  static Data build(CellType type, int order) {
    bool triangle = type == CellType::triangle || type == CellType::prism;
    bool tetra = type == CellType::tetrahedron;
    bool planar = type == CellType::triangle || type == CellType::quadrilateral;
    auto first = line(order + (tetra ? 2 : triangle ? 1 : 0));
    auto second = line(order + (tetra ? 1 : 0));
    auto third = planar ? std::vector<std::pair<double, double>>{{0, 1}}
                        : line(order + (type == CellType::pyramid ? 2 : 0));
    Data data;
    for (auto [xi, first_weight] : first)
      for (auto [eta, second_weight] : second)
        for (auto [zeta, third_weight] : third) {
          double height = triangle || tetra ? 1 - xi : 1;
          double depth = tetra ? height * (1 - eta) : 1;
          data.points.push_back({xi, eta * height, zeta * depth});
          double area = type == CellType::pyramid ? (1 - zeta) * (1 - zeta) : 1;
          data.weights.push_back(first_weight * second_weight * third_weight * height * depth * area);
        }
    return data;
  }
  const Data &rule(CellType type, int order) const {
    if (type == CellType::polyhedron || order < 1 || order > std::min(maximum_, 510))
      throw Error("unsupported Gauss quadrature cell or degree");
    thread_local std::map<std::pair<CellType, int>, Data> rules;
    auto key = std::pair{type, order};
    if (auto found = rules.find(key); found != rules.end())
      return found->second;
    return rules.emplace(key, build(type, order)).first->second;
  }
};

struct IntegrationPoint {
  Vec3 reference, position;
  double weight;
};
template <class Function>
void visit_quadrature(const Mesh &mesh, Index cell, const QuadratureRule &rule, int order, Function &&visit) {
  CellType type = mesh.cells.at(cell).type;
  auto points = rule.points(type, order);
  auto weights = rule.weights(type, order);
  if (points.empty() || points.size() != weights.size())
    throw Error("invalid cell quadrature rule");
  for (Index point = 0; point < points.size(); ++point) {
    Vec3 reference = points[point];
    Vec3 position = map_cell_coordinate(mesh, cell, reference, CoordinateFrame::current);
    double jacobian = std::abs(determinant(cell_jacobian(mesh, cell, reference, CoordinateFrame::current)));
    double weight = weights[point] * jacobian;
    if (type == CellType::pyramid)
      weight /= (1 - reference[2]) * (1 - reference[2]);
    if (!(jacobian > 0) || !std::isfinite(weight))
      throw Error("invalid cell quadrature Jacobian or weight");
    visit(IntegrationPoint{reference, position, weight});
  }
}
template <class Function>
double integrate_cell(const Mesh &mesh, Index cell, const QuadratureRule &rule, int order,
                      Function &&integrand) {
  double result = 0;
  visit_quadrature(mesh, cell, rule, order, [&](const IntegrationPoint &point) {
    result += point.weight * integrand(point.position);
  });
  return result;
}

// Local nodal coefficients follow corner order, then simplex_edges for P2.
class SimplexElement {
public:
  SimplexElement(const Mesh &mesh, Index cell, int order);
  int order() const { return p_; }
  Index size() const { return nodes_.size(); }
  std::span<const Vec3> nodes() const { return nodes_; }
  std::vector<ShapeFunction> shapes(Vec3 local) const;
  double evaluate(std::span<const double> nodal, Vec3 local) const;
  std::vector<Index> trace_nodes(const Face &face) const;
  std::vector<SurfacePoint> face_points(const Face &face, int degree) const {
    revision_.check();
    return simplex_face_quadrature(mesh_, face, cell_, degree);
  }
  template <class Function> void integrate(int degree, Function &&visit) const {
    revision_.check();
    visit_quadrature(mesh_, cell_, GaussQuadrature{degree}, degree, visit);
  }
private:
  const Mesh &mesh_;
  MeshRevision::Token revision_;
  Index cell_;
  int p_;
  std::vector<Vec3> nodes_;
};

class SimplexLayout {
public:
  SimplexLayout(const Mesh &mesh, std::span<const int> orders) : mesh_(&mesh), revision_(mesh.geometry_token()) {
    if (orders.size() != mesh.cells.size()) throw Error("expected one order per cell");
    for (Index c = 0; c < orders.size(); ++c) {
      elements_.emplace_back(mesh, c, orders[c]);
      offsets_.push_back(offsets_.back() + elements_.back().size());
    }
  }
  Index size() const { revision_.check(); return offsets_.back(); }
  const SimplexElement &element(Index c) const { revision_.check(); return elements_.at(c); }
  Index index(Index c, Index local = 0) const {
    if (local >= element(c).size()) throw Error("invalid element node");
    return offsets_[c] + local;
  }
  Field<> field(std::string name, FieldRole role, Index components = 1, Index levels = 1,
                DataLayout layout = DataLayout::aos) const {
    return {std::move(name), Location::element_node, role, size(), components, levels, layout};
  }
  Field<> order_field() const {
    revision_.check();
    Field<> f("solution_order", Location::cell, FieldRole::auxiliary, elements_.size(), 1);
    for (Index c = 0; c < elements_.size(); ++c)
      f.value(c, 0) = elements_[c].order();
    return f;
  }
  static SimplexLayout restore(const Mesh &mesh, const FieldRegistry &fields) {
    auto &f = fields.at("solution_order");
    if (f.location() != Location::cell || f.entities() != mesh.cells.size() || f.components() != 1)
      throw Error("invalid order field");
    std::vector<int> p;
    for (double x : f.values()) {
      if (!(x >= 1 && x <= 128 && x == std::floor(x)))
        throw Error("invalid saved order");
      p.push_back(int(x));
    }
    return SimplexLayout(mesh, p);
  }
  Field<> transfer(const SimplexLayout &source, const Field<> &values) const;
private:
  const Mesh *mesh_;
  MeshRevision::Token revision_;
  std::vector<SimplexElement> elements_;
  std::vector<Index> offsets_{0};
};

using NodalElement = SimplexElement;
using NodalLayout = SimplexLayout;

class QuadratureLayout {
public:
  QuadratureLayout(const Mesh &mesh, const QuadratureRule &rule, int order) : revision_(mesh.geometry_token()) {
    offsets_.push_back(0);
    for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
      visit_quadrature(mesh, cell, rule, order, [&](const IntegrationPoint &point) { points_.push_back(point); });
      offsets_.push_back(points_.size());
    }
  }
  Index cells() const { revision_.check(); return offsets_.size() - 1; }
  Index size() const { revision_.check(); return points_.size(); }
  std::span<const IntegrationPoint> points(Index cell) const {
    if (cell >= cells())
      throw Error("invalid quadrature cell");
    return std::span(points_).subspan(offsets_[cell], offsets_[cell + 1] - offsets_[cell]);
  }
  Index index(Index cell, Index local) const {
    if (local >= points(cell).size())
      throw Error("invalid local quadrature index");
    return offsets_[cell] + local;
  }
  Field<double> field(std::string name, Index components, Index levels = 1,
                      DataLayout layout = DataLayout::aos, FieldRole role = FieldRole::auxiliary) const {
    return {std::move(name), Location::quadrature, role, size(), components, levels, layout};
  }
  double integrate(const Field<double> &field, Index cell, Index component, Index level = 0) const {
    if (field.location() != Location::quadrature || field.entities() != size())
      throw Error("quadrature field layout mismatch");
    auto local = points(cell);
    double result = 0;
    for (Index point = 0; point < local.size(); ++point)
      result += field.value(offsets_[cell] + point, component, level) * local[point].weight;
    return result;
  }

private:
  MeshRevision::Token revision_;
  std::vector<Index> offsets_;
  std::vector<IntegrationPoint> points_;
};
} // namespace flotelle
