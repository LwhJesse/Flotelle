// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <flotelle/fvm.h>
#include <flotelle/mesh.h>
#include <flotelle/physics.h>
#include <limits>

namespace flotelle {
inline Vector volume_integral(const Mesh &mesh, std::span<const double> state, Index components) {
  if (components == 0 || state.size() != mesh.cells.size() * components)
    throw Error("integral size mismatch");
  Vector integral(components);
  for (Index c = 0; c < mesh.cells.size(); ++c)
    for (Index q = 0; q < components; ++q)
      integral[q] += state[c * components + q] * mesh.cells[c].volume;
  return integral;
}
inline Vector surface_integral(const Mesh &mesh, std::span<const double> face_values, Index components,
                               const std::string &boundary) {
  if (components == 0 || face_values.size() != mesh.faces.size() * components)
    throw Error("surface integral size mismatch");
  Vector integral(components);
  for (Index f = 0; f < mesh.faces.size(); ++f)
    if (mesh.faces[f].boundary == boundary)
      for (Index q = 0; q < components; ++q)
        integral[q] += face_values[f * components + q] * mesh.faces[f].area;
  return integral;
}
inline Vector conservation_difference(const Mesh &mesh, std::span<const double> initial,
                                      std::span<const double> current, Index components) {
  auto before = volume_integral(mesh, initial, components);
  auto after = volume_integral(mesh, current, components);
  for (Index component = 0; component < components; ++component)
    after[component] -= before[component];
  return after;
}
struct CflStatistics {
  double minimum = std::numeric_limits<double>::infinity();
  double mean = 0, maximum = 0;
};
inline CflStatistics cfl_statistics(const EulerFvm &op, std::span<const double> state, double dt) {
  if (!(dt > 0))
    throw Error("invalid CFL time step");
  auto limits = op.local_steps(state, 1);
  CflStatistics result;
  for (double limit : limits) {
    double cfl = dt / limit;
    result.minimum = std::min(result.minimum, cfl);
    result.mean += cfl;
    result.maximum = std::max(result.maximum, cfl);
  }
  result.mean /= static_cast<double>(limits.size());
  return result;
}
inline Index nearest_cell(const Mesh &mesh, Vec3 position) {
  Index nearest = 0;
  double distance = std::numeric_limits<double>::infinity();
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    double d = norm(mesh.cells[c].center - position);
    if (d < distance) {
      distance = d;
      nearest = c;
    }
  }
  return nearest;
}
inline Vector probe_cell(const Mesh &mesh, std::span<const double> state, Index components, Vec3 position) {
  if (components == 0 || state.size() != mesh.cells.size() * components)
    throw Error("probe state size mismatch");
  Index cell = nearest_cell(mesh, position);
  return {state.begin() + static_cast<std::ptrdiff_t>(cell * components),
          state.begin() + static_cast<std::ptrdiff_t>((cell + 1) * components)};
}
inline void check_physical(const Mesh &mesh, const Physics &physics, std::span<const double> state) {
  Index n = physics.variables(mesh.dimension);
  if (state.size() != mesh.cells.size() * n)
    throw Error("physical state size mismatch");
  for (Index c = 0; c < mesh.cells.size(); ++c)
    if (!physics.admissible({state.data() + c * n, n}, mesh.dimension))
      throw Error("nonphysical state in cell " + std::to_string(c));
}
struct ForceMoment {
  Vec3 force{}, moment{};
};
// Force and moment about an origin that the fluid exerts on a boundary. Face normals point
// out of the fluid, so pressure pushes a boundary outward.
inline ForceMoment pressure_force(const Mesh &mesh, const CompressiblePhysics &physics,
                                  std::span<const double> state, const std::string &boundary,
                                  Vec3 origin = {}) {
  Index nv = physics.variables(mesh.dimension);
  if (state.size() != mesh.cells.size() * nv)
    throw Error("pressure force state size mismatch");
  ForceMoment result;
  for (const auto &face : mesh.faces)
    if (!face.neighbor && face.boundary == boundary) {
      double pressure = physics.pressure({state.data() + face.owner * nv, nv}, mesh.dimension);
      Vec3 force = pressure * face.area * face.normal;
      result.force = result.force + force;
      result.moment = result.moment + cross(face.center - origin, force);
    }
  return result;
}
// Pressure and viscous load on a wall, using the same face fluxes as the residual.
inline ForceMoment wall_force(const EulerFvm &op, std::span<const double> state, double time,
                              const std::string &boundary, Vec3 origin = {}) {
  auto result = pressure_force(op.mesh(), op.physics(), state, boundary, origin);
  auto [force, moment] = op.viscous_load(state, time, boundary, origin);
  result.force = result.force + force;
  result.moment = result.moment + moment;
  return result;
}
struct MeshQuality {
  double minimum_volume = std::numeric_limits<double>::infinity();
  double minimum_face_area = std::numeric_limits<double>::infinity();
  double maximum_edge_ratio = 0;
};
inline MeshQuality mesh_quality(const Mesh &mesh) {
  MeshQuality quality;
  for (const auto &cell : mesh.cells) {
    quality.minimum_volume = std::min(quality.minimum_volume, cell.volume);
    double shortest = std::numeric_limits<double>::infinity(), longest = 0;
    for (Index face_index : cell.faces) {
      const auto &face = mesh.faces.at(face_index);
      Index count = mesh.dimension == 2 ? 1 : face.vertices.size();
      for (Index j = 0; j < count; ++j) {
        Vec3 a = mesh.points.at(face.vertices[j]).current;
        Vec3 b = mesh.points.at(face.vertices[(j + 1) % face.vertices.size()]).current;
        double length = norm(b - a);
        shortest = std::min(shortest, length);
        longest = std::max(longest, length);
      }
    }
    if (shortest > 0 && std::isfinite(shortest))
      quality.maximum_edge_ratio = std::max(quality.maximum_edge_ratio, longest / shortest);
  }
  for (const auto &face : mesh.faces)
    quality.minimum_face_area = std::min(quality.minimum_face_area, face.area);
  return quality;
}
inline void check_mesh_quality(const Mesh &mesh, double minimum_volume, double minimum_face_area,
                               double maximum_edge_ratio) {
  auto quality = mesh_quality(mesh);
  if (quality.minimum_volume < minimum_volume || quality.minimum_face_area < minimum_face_area ||
      quality.maximum_edge_ratio > maximum_edge_ratio)
    throw Error("mesh quality threshold exceeded");
}
struct MemoryStatistics {
  Index mesh_bytes = 0, field_bytes = 0, state_bytes = 0;
  Index total() const { return mesh_bytes + field_bytes + state_bytes; }
};
inline MemoryStatistics memory_statistics(const Mesh &mesh, const FieldRegistry &fields,
                                          std::span<const double> state) {
  MemoryStatistics result;
  result.mesh_bytes = mesh.points.capacity() * sizeof(Point) + mesh.edges.capacity() * sizeof(Edge) +
                      mesh.faces.capacity() * sizeof(Face) + mesh.cells.capacity() * sizeof(Cell);
  for (const auto &[name, field] : fields.all()) {
    (void)name;
    result.field_bytes += field->entities() * field->components() * field->time_levels() * sizeof(double);
  }
  result.state_bytes = state.size() * sizeof(double);
  return result;
}
class Stopwatch {
public:
  Stopwatch() : start_(std::chrono::steady_clock::now()) {}
  double seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  }

private:
  std::chrono::steady_clock::time_point start_;
};
} // namespace flotelle
