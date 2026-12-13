// SPDX-License-Identifier: MIT
#include <flotelle/coupling.h>
#include <flotelle/fem.h>
#include <numeric>

namespace flotelle {
namespace {
using Polygon = std::vector<Vec3>;
struct Plane {
  Vec3 point, normal;
  double distance(Vec3 position) const { return dot(position - point, normal); }
};

Polygon vertices(const Mesh &mesh, std::span<const Index> ids) {
  Polygon result;
  for (Index id : ids)
    result.push_back(mesh.points.at(id).current);
  return result;
}

double area(const Polygon &polygon) {
  Vec3 sum{};
  for (Index vertex = 2; vertex < polygon.size(); ++vertex)
    sum = sum + cross(polygon[vertex - 1] - polygon.front(), polygon[vertex] - polygon.front());
  return 0.5 * norm(sum);
}

Polygon clip(const Polygon &polygon, const Plane &plane, double tolerance, Polygon *cut = nullptr) {
  Polygon result;
  if (polygon.empty())
    return result;
  auto distance = [&](Vec3 point) {
    double value = plane.distance(point);
    return std::abs(value) <= tolerance ? 0.0 : value;
  };
  Vec3 previous = polygon.back();
  double start = distance(previous);
  for (auto point : polygon) {
    double end = distance(point);
    if ((start > 0) != (end > 0)) {
      Vec3 crossing = previous + (start / (start - end)) * (point - previous);
      if (start != 0 && end != 0)
        result.push_back(crossing);
      if (cut && std::ranges::none_of(*cut, [&](Vec3 other) { return norm(crossing - other) <= tolerance; }))
        cut->push_back(crossing);
    }
    if (end <= 0)
      result.push_back(point);
    previous = point;
    start = end;
  }
  return result;
}

struct ConvexCell {
  Polygon corners;
  std::vector<Polygon> faces;
  std::vector<Plane> planes;
  Vec3 low, high;
  double tolerance;
  ConvexCell(const Mesh &mesh, Index index) {
    const auto &cell = mesh.cells[index];
    if (cell.quadratic()) throw Error("projection requires straight-sided cells");
    corners = vertices(mesh, cell.vertices);
    if (corners.empty() || cell.faces.empty())
      throw Error("empty projection cell");
    low = high = corners.front();
    for (auto point : corners)
      for (Index axis = 0; axis < 3; ++axis) {
        low[axis] = std::min(low[axis], point[axis]);
        high[axis] = std::max(high[axis], point[axis]);
      }
    tolerance = 1e-12 * norm(high - low);
    for (Index id : cell.faces) {
      const auto &face = mesh.faces[id];
      Plane plane{face.center, face.owner == index ? face.normal : -1.0 * face.normal};
      auto loop = vertices(mesh, face.vertices);
      for (auto point : loop)
        if (std::abs(plane.distance(point)) > tolerance)
          throw Error("projection requires planar faces");
      for (auto point : corners)
        if (plane.distance(point) > tolerance)
          throw Error("projection requires convex cells");
      planes.push_back(plane);
      faces.push_back(std::move(loop));
    }
  }
};

double overlap(const ConvexCell &source, const ConvexCell &target, int dimension) {
  for (Index axis = 0; axis < static_cast<Index>(dimension); ++axis)
    if (source.high[axis] <= target.low[axis] || target.high[axis] <= source.low[axis])
      return 0;
  double tolerance = std::max(source.tolerance, target.tolerance);
  if (dimension == 2) {
    auto polygon = source.corners;
    for (const auto &plane : target.planes)
      polygon = clip(polygon, plane, tolerance);
    return area(polygon);
  }
  auto faces = source.faces;
  for (const auto &plane : target.planes) {
    Polygon cut;
    for (auto &face : faces)
      face = clip(face, plane, tolerance, &cut);
    std::erase_if(faces, [](const Polygon &face) { return face.size() < 3; });
    if (faces.empty())
      return 0;
    if (cut.size() >= 3) {
      Vec3 center =
          std::accumulate(cut.begin(), cut.end(), Vec3{}, [](Vec3 sum, Vec3 point) { return sum + point; }) /
          static_cast<double>(cut.size());
      Vec3 tangent = cut.front() - center, transverse = cross(plane.normal, tangent);
      std::ranges::sort(cut, {}, [&](Vec3 point) {
        return std::atan2(dot(point - center, transverse), dot(point - center, tangent));
      });
      faces.push_back(std::move(cut));
    }
  }
  Vec3 center{};
  Index count = 0;
  for (const auto &face : faces)
    for (Vec3 point : face) {
      center = center + point;
      ++count;
    }
  center = center / static_cast<double>(count);
  double volume = 0;
  for (const auto &face : faces)
    for (Index corner = 2; corner < face.size(); ++corner)
      volume += std::abs(dot(face[0] - center, cross(face[corner - 1] - center, face[corner] - center))) / 6;
  return volume;
}
} // namespace

ConservativeCellTransfer::ConservativeCellTransfer(const Mesh &source, const Mesh &target)
    : source_revision_(source.geometry_token()), target_revision_(target.geometry_token()),
      source_count_(source.cells.size()), weights_(target.cells.size()) {
  source.validate();
  target.validate();
  if (source.dimension != target.dimension)
    throw Error("projection dimension mismatch");
  std::vector<ConvexCell> donors;
  for (Index index = 0; index < source_count_; ++index)
    donors.emplace_back(source, index);
  Vector used(source_count_);
  for (Index index = 0; index < target.cells.size(); ++index) {
    ConvexCell receiver(target, index);
    double covered = 0, volume = target.cells[index].volume;
    for (Index donor = 0; donor < source_count_; ++donor) {
      double measure = overlap(donors[donor], receiver, source.dimension);
      if (measure > 0) {
        covered += measure;
        used[donor] += measure;
        weights_[index].emplace_back(donor, measure / volume);
      }
    }
    if (!std::isfinite(covered) || std::abs(covered - volume) > 1e-9 * volume)
      throw Error("projection target coverage mismatch");
  }
  for (Index donor = 0; donor < source_count_; ++donor)
    if (std::abs(used[donor] - source.cells[donor].volume) > 1e-9 * source.cells[donor].volume)
      throw Error("projection source coverage mismatch");
}

void ConservativeCellTransfer::apply(const Field<> &input, Field<> &output) const {
  source_revision_.check();
  target_revision_.check();
  if (&input == &output || input.location() != Location::cell || output.location() != Location::cell ||
      input.entities() != source_count_ || output.entities() != weights_.size() ||
      input.time_levels() != output.time_levels() || input.components() != output.components())
    throw Error("incompatible projection fields");
  auto candidate = output;
  for (Index cell = 0; cell < weights_.size(); ++cell)
    for (Index level = 0; level < input.time_levels(); ++level)
      for (Index component = 0; component < input.components(); ++component) {
        double sum = 0;
        for (auto [donor, weight] : weights_[cell])
          sum += weight * input.value(donor, component, level);
        if (!std::isfinite(sum))
          throw Error("nonfinite cell projection");
        candidate.value(cell, component, level) = sum;
      }
  output.replace_data(std::move(candidate));
}

ConservativeInterfaceTransfer::ConservativeInterfaceTransfer(const Mesh &source, std::string source_boundary,
                                                             const Mesh &target, std::string target_boundary)
    : source_(source), target_(target) {
  source.validate();
  target.validate();
  if (source.dimension != target.dimension)
    throw Error("interface dimension mismatch");
  auto patch = [](const Mesh &mesh, const std::string &name) {
    std::map<Index, Polygon> result;
    for (Index index = 0; index < mesh.faces.size(); ++index) {
      const auto &face = mesh.faces[index];
      if (face.neighbor || face.boundary != name)
        continue;
      auto loop = vertices(mesh, face.vertices);
      if (loop.size() < static_cast<Index>(mesh.dimension))
        throw Error("invalid interface face");
      for (auto point : loop)
        if (std::abs(dot(point - face.center, face.normal)) > 1e-10 * norm(loop[1] - loop[0]))
          throw Error("nonplanar interface face");
      result.emplace(index, std::move(loop));
    }
    if (result.empty())
      throw Error("empty interface");
    return result;
  };
  auto donors = patch(source, source_boundary);
  Vector used(source.faces.size());
  for (const auto &[index, receiver] : patch(target, target_boundary)) {
    const auto &face = target.faces[index];
    double covered = 0, tolerance = 1e-10 * norm(receiver[1] - receiver[0]);
    auto &row = overlaps_.emplace_back(index, std::vector<std::pair<Index, double>>{}).second;
    for (const auto &[donor, loop] : donors) {
      const auto &other = source.faces[donor];
      if (norm(cross(face.normal, other.normal)) > 1e-10 ||
          std::abs(dot(other.center - face.center, face.normal)) > tolerance)
        continue;
      double measure;
      if (source.dimension == 2) {
        auto direction = unit(receiver[1] - receiver[0]);
        double first = dot(loop[0] - receiver[0], direction), last = dot(loop[1] - receiver[0], direction);
        measure = std::min(face.area, std::max(first, last)) - std::max(0.0, std::min(first, last));
      } else {
        auto polygon = loop;
        for (Index edge = 0; edge < receiver.size(); ++edge) {
          Vec3 point = receiver[edge], direction = receiver[(edge + 1) % receiver.size()] - point;
          Vec3 normal = unit(cross(direction, face.normal));
          if (dot(normal, face.center - point) > 0)
            normal = -1.0 * normal;
          polygon = clip(polygon, {point, normal}, tolerance);
        }
        measure = area(polygon);
      }
      if (measure > 0) {
        covered += measure;
        used[donor] += measure;
        row.emplace_back(donor, measure);
      }
    }
    if (std::abs(covered - face.area) > 1e-9 * face.area)
      throw Error("incomplete target interface coverage");
  }
  for (const auto &[donor, loop] : donors)
    if (std::abs(used[donor] - source.faces[donor].area) > 1e-9 * source.faces[donor].area)
      throw Error("incomplete source interface coverage");
}

void NonlinearSolidFem::project_history(const NonlinearSolidFem &source) {
  auto previous = source.history_field(), next = history_field();
  if (previous.name() != next.name())
    throw Error("cannot project between different solid history models");
  Index width = previous.components() - 4;
  Field<> averages("history", Location::cell, FieldRole::auxiliary, source.quadrature().cells(), width);
  Field<> projected("history", Location::cell, FieldRole::auxiliary, quadrature().cells(), width);
  for (Index cell = 0; cell < averages.entities(); ++cell) {
    double measure = 0;
    for (const auto &sample : source.quadrature().points(cell))
      measure += sample.weight;
    for (Index component = 0; component < width; ++component)
      averages.value(cell, component) = source.quadrature().integrate(previous, cell, component) / measure;
  }
  ConservativeCellTransfer(source.mesh_, mesh_).apply(averages, projected);
  for (Index cell = 0; cell < projected.entities(); ++cell)
    for (Index local = 0; local < quadrature().points(cell).size(); ++local)
      for (Index component = 0; component < width; ++component)
        next.value(quadrature().index(cell, local), component) = projected.value(cell, component);
  restore_history(next);
}
} // namespace flotelle
