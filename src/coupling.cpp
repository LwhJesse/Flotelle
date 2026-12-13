// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/coupling.h>
#include <flotelle/geometry.h>
#include <flotelle/linear_operator.h>
#include <limits>
#include <set>

namespace flotelle {
struct CellBox {
  Vec3 low{}, high{};
  double volume = 0;
};
static CellBox box(const Mesh &mesh, const Cell &cell) {
  if ((mesh.dimension == 2 && cell.type != CellType::quadrilateral) ||
      (mesh.dimension == 3 && cell.type != CellType::hexahedron))
    throw Error("conservative Cartesian transfer requires quads or hexes");
  CellBox result;
  result.low.fill(std::numeric_limits<double>::infinity());
  result.high.fill(-std::numeric_limits<double>::infinity());
  for (Index vertex : cell.vertices) {
    Vec3 point = mesh.points.at(vertex).current;
    for (int axis = 0; axis < mesh.dimension; ++axis) {
      Index a = static_cast<Index>(axis);
      result.low[a] = std::min(result.low[a], point[a]);
      result.high[a] = std::max(result.high[a], point[a]);
    }
  }
  result.volume = 1;
  for (int axis = 0; axis < mesh.dimension; ++axis) {
    Index a = static_cast<Index>(axis);
    result.volume *= result.high[a] - result.low[a];
  }
  if (std::abs(result.volume - cell.volume) > 1e-10 * std::max(1.0, cell.volume))
    throw Error("conservative Cartesian transfer requires axis-aligned cells");
  return result;
}
ConservativeCartesianTransfer::ConservativeCartesianTransfer(const Mesh &source, const Mesh &target)
    : source_(source), target_(target) {
  if (source.dimension != target.dimension)
    throw Error("transfer mesh dimension mismatch");
  source.validate();
  target.validate();
  for (const auto &cell : source.cells)
    (void)box(source, cell);
  for (const auto &cell : target.cells)
    (void)box(target, cell);
}
void ConservativeCartesianTransfer::apply(const Field<double> &input, Field<double> &output) const {
  source_revision_.check();
  target_revision_.check();
  if (input.location() != Location::cell || output.location() != Location::cell ||
      input.entities() != source_.cells.size() || output.entities() != target_.cells.size() ||
      input.components() != output.components() || input.time_levels() != output.time_levels())
    throw Error("incompatible conservative transfer fields");
  std::vector<CellBox> sources, targets;
  for (const auto &cell : source_.cells)
    sources.push_back(box(source_, cell));
  for (const auto &cell : target_.cells)
    targets.push_back(box(target_, cell));
  auto candidate = output;
  for (Index t = 0; t < targets.size(); ++t) {
    double covered = 0;
    std::vector<std::pair<Index, double>> overlaps;
    for (Index s = 0; s < sources.size(); ++s) {
      double volume = 1;
      for (int axis = 0; axis < source_.dimension; ++axis) {
        Index a = static_cast<Index>(axis);
        volume *= std::max(0.0, std::min(sources[s].high[a], targets[t].high[a]) -
                                    std::max(sources[s].low[a], targets[t].low[a]));
      }
      if (volume > 0) {
        covered += volume;
        overlaps.emplace_back(s, volume);
      }
    }
    if (std::abs(covered - targets[t].volume) > 1e-10 * std::max(1.0, targets[t].volume))
      throw Error("target cell is not covered exactly by source mesh");
    for (Index level = 0; level < input.time_levels(); ++level)
      for (Index component = 0; component < input.components(); ++component) {
        double sum = 0;
        for (const auto &[s, volume] : overlaps)
          sum += volume * input.value(s, component, level);
        double transferred = sum / targets[t].volume;
        if (!std::isfinite(transferred)) throw Error("nonfinite Cartesian projection");
        candidate.value(t, component, level) = transferred;
      }
  }
  output.replace_data(std::move(candidate));
}

void ConservativeInterfaceTransfer::apply(const Field<double> &input, Field<double> &output) const {
  source_revision_.check();
  target_revision_.check();
  if (input.location() != Location::face || output.location() != Location::face ||
      input.entities() != source_.faces.size() || output.entities() != target_.faces.size() ||
      input.components() != output.components() || input.time_levels() != output.time_levels())
    throw Error("incompatible interface transfer fields");
  auto candidate = output;
  for (const auto &[target_face, sources] : overlaps_)
    for (Index level = 0; level < input.time_levels(); ++level)
      for (Index component = 0; component < input.components(); ++component) {
        double sum = 0;
        for (const auto &[source_face, area] : sources)
          sum += area * input.value(source_face, component, level);
        double transferred = sum / target_.faces[target_face].area;
        if (!std::isfinite(transferred)) throw Error("nonfinite interface projection");
        candidate.value(target_face, component, level) = transferred;
      }
  output.replace_data(std::move(candidate));
}
InterfaceMap::InterfaceMap(const Mesh &s, std::string source, const Mesh &f, std::string target,
                           bool reference)
    : solid_(s.geometry_token()), fluid_(f.geometry_token()) {
  if (s.dimension != f.dimension)
    throw Error("interface dimension mismatch");
  auto nodes = [](const Mesh &mesh, const std::string &name) {
    std::set<Index> ids;
    for (auto &face : mesh.faces)
      if (!face.neighbor && face.boundary == name)
        for (auto i : face_nodes(mesh, face, face.owner))
          ids.insert(i);
    if (ids.empty())
      throw Error("empty interface");
    return std::vector<Index>(ids.begin(), ids.end());
  };
  auto positions = [&](const Point &p) { return reference ? p.reference : p.current; };
  auto ids = nodes(s, source);
  for (auto node : nodes(f, target)) {
    auto x = positions(f.points[node]);
    auto &row = rows_[node];
    Vector scale;
    for (auto i : ids) {
      auto distance = norm(positions(s.points[i]) - x);
      if (distance < 1e-12) {
        row.emplace_back(i, 1);
        break;
      }
      scale.push_back(1 / distance);
    }
    if (!row.empty())
      continue;
    // Weighted minimum norm with affine reproduction. Orthogonalize
    // constraints to handle planar and embedded lower-dimensional patches.
    std::vector<Vector> basis;
    Vector weights(ids.size());
    for (int k = -1; k < s.dimension; ++k) {
      Vector v = scale;
      if (k >= 0)
        for (Index j = 0; j < ids.size(); ++j)
          v[j] *= positions(s.points[ids[j]])[Index(k)] - x[Index(k)];
      double rhs = (k < 0 ? 1. : 0.) - inner(v, weights);
      for (auto &q : basis) {
        double factor = inner(q, v);
        for (Index j = 0; j < v.size(); ++j)
          v[j] -= factor * q[j];
      }
      double length = magnitude(v);
      if (length < 1e-12) {
        if (std::abs(rhs) > 1e-10)
          throw Error("interface outside affine span");
        continue;
      }
      for (Index j = 0; j < v.size(); ++j) {
        v[j] /= length;
        weights[j] += rhs * v[j] / length;
      }
      basis.push_back(std::move(v));
    }
    for (Index j = 0; j < ids.size(); ++j)
      row.emplace_back(ids[j], weights[j] * scale[j]);
  }
}
Vec3 InterfaceMap::motion(Index node, const std::function<Vec3(Index)> &value) const {
  Vec3 result{};
  for (auto [j, w] : rows().at(node))
    result = result + w * value(j);
  return result;
}
void InterfaceMap::load(Index node, Vec3 force, std::span<double> loads, Index d) const {
  auto &row = rows().at(node);
  if ((d != 2 && d != 3) || row.back().first >= loads.size() / d)
    throw Error("interface force size");
  for (auto [i, w] : row)
    for (Index k = 0; k < d; ++k)
      loads[i * d + k] += w * force[k];
}
FsiCoupler::FsiCoupler(const Mesh &fluid, std::string fluid_boundary, const Mesh &solid,
                       std::string solid_boundary)
    : fluid_(fluid), fluid_boundary_(fluid_boundary),
      fluid_to_solid_(fluid, fluid_boundary, solid, solid_boundary),
      solid_to_fluid_(solid, solid_boundary, fluid, fluid_boundary) {}
CouplingResult FsiCoupler::iterate(Field<double> &fluid_displacement, Field<double> &fluid_traction,
                                   Field<double> &solid_displacement, Field<double> &solid_traction,
                                   const DomainSolve &solve_fluid, const DomainSolve &solve_solid,
                                   double relaxation, double tolerance, Index max_iterations) const {
  if (!solve_fluid || !solve_solid || !(relaxation > 0 && relaxation <= 1) || !(tolerance > 0) ||
      max_iterations == 0 || fluid_displacement.location() != Location::face ||
      fluid_displacement.entities() != fluid_.faces.size())
    throw Error("invalid FSI coupling controls or fields");
  Field<double> candidate("fsi_candidate", Location::face, FieldRole::auxiliary,
                          fluid_displacement.entities(), fluid_displacement.components(),
                          fluid_displacement.time_levels(), fluid_displacement.layout());
  double last_residual = std::numeric_limits<double>::infinity();
  for (Index iteration = 0; iteration < max_iterations; ++iteration) {
    solve_fluid(fluid_displacement, fluid_traction);
    fluid_to_solid_.apply(fluid_traction, solid_traction);
    solve_solid(solid_traction, solid_displacement);
    solid_to_fluid_.apply(solid_displacement, candidate);
    double squared = 0, area = 0;
    for (Index face = 0; face < fluid_.faces.size(); ++face)
      if (fluid_.faces[face].boundary == fluid_boundary_) {
        double face_area = fluid_.faces[face].area;
        area += face_area;
        for (Index component = 0; component < fluid_displacement.components(); ++component) {
          double difference = candidate.value(face, component) - fluid_displacement.value(face, component);
          squared += face_area * difference * difference;
        }
      }
    last_residual = std::sqrt(squared / area);
    if (!std::isfinite(last_residual))
      throw Error("nonfinite FSI coupling residual");
    for (Index face = 0; face < fluid_.faces.size(); ++face)
      if (fluid_.faces[face].boundary == fluid_boundary_)
        for (Index component = 0; component < fluid_displacement.components(); ++component) {
          double current = fluid_displacement.value(face, component);
          double target = candidate.value(face, component);
          fluid_displacement.value(face, component) =
              last_residual <= tolerance ? target : current + relaxation * (target - current);
        }
    fluid_displacement.touch();
    if (last_residual <= tolerance)
      return {iteration + 1, last_residual, true};
  }
  return {max_iterations, last_residual, false};
}
void FsiCoupler::transfer_velocity(const Field<double> &solid_velocity, Field<double> &fluid_velocity) const {
  solid_to_fluid_.apply(solid_velocity, fluid_velocity);
}

} // namespace flotelle
