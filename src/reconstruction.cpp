// SPDX-License-Identifier: MIT
#include <flotelle/fvm.h>
#include <map>
#include <mutex>

namespace flotelle {
namespace {
class CellTrace final : public FaceReconstruction {
  bool linear_;
public:
  explicit CellTrace(bool linear) : linear_(linear) {}
  bool needs_limited_gradients() const override { return linear_; }
  bool fallback_on_nonphysical() const override { return linear_; }
  Vector reconstruct(const Mesh &mesh, std::span<const double> state, Index components, Index cell,
                     const Face &face, double, std::span<const Vec3> gradient) const override {
    auto average = state.subspan(cell * components, components);
    Vector result(average.begin(), average.end());
    if (linear_) {
      if (gradient.size() != state.size()) throw Error("missing reconstruction gradients");
      auto offset = face.center - mesh.cells[cell].center;
      for (Index component = 0; component < components; ++component)
        result[component] += dot(gradient[cell * components + component], offset);
    }
    return result;
  }
};
static Index face_direction(Vec3 normal) {
  for (Index axis = 0; axis < 3; ++axis)
    if (std::abs(normal[axis]) > 0.5) {
      Vec3 aligned{};
      aligned[axis] = std::copysign(1.0, normal[axis]);
      if (norm(normal - aligned) < 1e-10)
        return 2 * axis + (normal[axis] > 0 ? 1 : 0);
    }
  throw Error("five-point reconstruction requires Cartesian faces");
}

class FivePoint final : public FaceReconstruction {
  const Mesh *mesh_;
  MeshRevision::Token revision_;
  Reconstruction method_;
  std::vector<std::array<Index, 6>> directional_neighbors_;
public:
  Index required_ghost_layers() const override { return 3; }
  FivePoint(const ReconstructionContext &context, Reconstruction method);
  bool fallback_on_nonphysical() const override { return true; }
  Vector reconstruct(const Mesh &, std::span<const double>, Index, Index, const Face &, double,
                     std::span<const Vec3>) const override;
};
FivePoint::FivePoint(const ReconstructionContext &context, Reconstruction method)
    : mesh_(&context.mesh), revision_(context.mesh.geometry_token()), method_(method) {
  const Mesh &mesh = context.mesh;
  auto periodic = [&](const Face &face) {
    return context.periodic ? context.periodic(face) : face.periodic_partner.has_value();
  };
  const Index missing = mesh.cells.size();
  directional_neighbors_.resize(missing);
  Vec3 spacing{};
  for (Index cell = 0; cell < missing; ++cell) {
    const auto &element = mesh.cells[cell];
    if (element.type != (mesh.dimension == 2 ? CellType::quadrilateral : CellType::hexahedron))
      throw Error("five-point reconstruction requires quadrilaterals or hexahedra");
    auto &neighbors = directional_neighbors_[cell];
    neighbors.fill(missing);
    std::array<bool, 6> seen{};
    for (Index index : element.faces) {
      const auto &face = mesh.faces[index];
      Vec3 outward = face.owner == cell ? face.normal : -1.0 * face.normal;
      Index direction = face_direction(outward), axis = direction / 2;
      double width = element.volume / face.area;
      if (spacing[axis] == 0)
        spacing[axis] = width;
      if (seen[direction] || axis >= static_cast<Index>(mesh.dimension) ||
          std::abs(width - spacing[axis]) > 1e-9 * width ||
          norm(face.center - element.center - (0.5 * width) * outward) > 1e-9 * width)
        throw Error("five-point reconstruction requires a uniform Cartesian grid");
      seen[direction] = true;
      if (face.neighbor) {
        neighbors[direction] = face.owner == cell ? *face.neighbor : face.owner;
        continue;
      }
      if (!periodic(face)) continue;
      if (!face.periodic_partner || *face.periodic_partner >= mesh.faces.size())
        throw Error("missing periodic five-point partner");
      const auto &partner = mesh.faces[*face.periodic_partner];
      if (partner.periodic_partner != index || !periodic(partner) || norm(partner.normal + outward) > 1e-10)
        throw Error("inconsistent periodic five-point pair");
      neighbors[direction] = partner.owner;
    }
  }
}

static double five_point_value(std::array<double, 5> values, Reconstruction method) {
  double center = values[2], scale = 0;
  for (double &value : values) {
    value -= center;
    scale = std::max(scale, std::abs(value));
  }
  if (scale == 0)
    return center;
  for (double &value : values)
    value /= scale;
  double far_left = values[0], left = values[1], right = values[3], far_right = values[4];
  std::array<double, 3> candidates{2 * far_left - 7 * left, -left + 2 * right, 5 * right - far_right};
  auto smoothness = [](double second, double first) {
    return (13.0 / 12) * second * second + 0.25 * first * first;
  };
  std::array<double, 3> beta{smoothness(far_left - 2 * left, far_left - 4 * left),
                             smoothness(left + right, left - right),
                             smoothness(far_right - 2 * right, far_right - 4 * right)};
  double tau = std::abs(beta[0] - beta[2]);
  std::array<double, 3> weights{0.1, 0.6, 0.3}, indicators{};
  double total = 0;
  for (Index stencil = 0; stencil < 3; ++stencil) {
    double ratio = tau / (beta[stencil] + 1e-20);
    if (method == Reconstruction::weno5)
      weights[stencil] *= 1 + ratio * ratio;
    else {
      double squared = (1 + ratio) * (1 + ratio);
      indicators[stencil] = squared * squared * squared;
      total += indicators[stencil];
    }
  }
  if (method == Reconstruction::teno5)
    for (Index stencil = 0; stencil < 3; ++stencil)
      if (indicators[stencil] < 1e-5 * total)
        weights[stencil] = 0;
  return center + scale * (dot(weights, candidates) / (6 * (weights[0] + weights[1] + weights[2])));
}

Vector FivePoint::reconstruct(const Mesh &mesh, std::span<const double> state, Index components, Index cell,
                              const Face &face, double, std::span<const Vec3>) const {
  revision_.check();
  if (&mesh != mesh_) throw Error("five-point mesh mismatch");
  Index direction = face_direction(face.owner == cell ? face.normal : -1.0 * face.normal);
  auto average = state.subspan(cell * components, components);
  Vector result(average.begin(), average.end());
  std::array<Index, 5> stencil{};
  stencil[2] = cell;
  for (Index offset = 1; offset <= 2; ++offset) {
    stencil[2 - offset] = directional_neighbors_[stencil[3 - offset]][direction ^ 1];
    stencil[2 + offset] = directional_neighbors_[stencil[1 + offset]][direction];
    if (stencil[2 - offset] == mesh.cells.size() || stencil[2 + offset] == mesh.cells.size())
      return result;
  }
  for (Index component = 0; component < components; ++component) {
    std::array<double, 5> samples{};
    for (Index sample = 0; sample < samples.size(); ++sample)
      samples[sample] = state[components * stencil[sample] + component];
    result[component] = five_point_value(samples, method_);
  }
  return result;
}
}
std::unique_ptr<FaceReconstruction> make_reconstruction(Reconstruction method, const ReconstructionContext &context) {
  switch (method) {
  case Reconstruction::first_order: return std::make_unique<CellTrace>(false);
  case Reconstruction::muscl: return std::make_unique<CellTrace>(true);
  case Reconstruction::weno5:
  case Reconstruction::teno5: return std::make_unique<FivePoint>(context, method);
  case Reconstruction::weno:
  case Reconstruction::teno: return std::make_unique<UnstructuredReconstruction>(context.mesh, method);
  }
  throw Error("invalid reconstruction");
}
UnstructuredReconstruction::UnstructuredReconstruction(const Mesh &mesh, Reconstruction method)
    : mesh_(&mesh), method_(method) {
  if ((method != Reconstruction::weno && method != Reconstruction::teno) ||
      mesh.neighbors.size() != mesh.cells.size())
    throw Error("invalid unstructured reconstruction");
  build_stencils(mesh);
}

void UnstructuredReconstruction::build_stencils(const Mesh &mesh) const {
  mesh.validate();
  const Index dimension = static_cast<Index>(mesh.dimension);
  std::vector<std::vector<Stencil>> next(mesh.cells.size());
  std::vector<std::vector<std::pair<Index, Vec3>>> adjacent(mesh.cells.size());
  for (Index index = 0; index < mesh.faces.size(); ++index) {
    const auto &face = mesh.faces[index];
    if (face.neighbor) {
      adjacent[face.owner].emplace_back(*face.neighbor, Vec3{});
      adjacent[*face.neighbor].emplace_back(face.owner, Vec3{});
    } else if (face.periodic_partner) {
      Index partner_id = *face.periodic_partner;
      if (partner_id >= mesh.faces.size() || mesh.faces[partner_id].periodic_partner != index ||
          mesh.faces[partner_id].neighbor)
        throw Error("invalid periodic reconstruction face");
      const auto &partner = mesh.faces[partner_id];
      adjacent[face.owner].emplace_back(partner.owner, face.center - partner.center);
    }
  }
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    const auto &element = mesh.cells[cell];
    std::map<Index, Vec3> patch;
    auto add = [&](Index neighbor, Vec3 shift) {
      if (neighbor == cell) return;
      auto distance = norm(mesh.cells[neighbor].center + shift - element.center);
      auto found = patch.find(neighbor);
      if (found == patch.end() ||
          distance < norm(mesh.cells[neighbor].center + found->second - element.center))
        patch[neighbor] = shift;
    };
    for (const auto &[neighbor, first_shift] : adjacent[cell]) {
      add(neighbor, first_shift);
      for (const auto &[second, second_shift] : adjacent[neighbor])
        add(second, first_shift + second_shift);
    }
    auto fit = [&](Vec3 direction) {
      std::array<Vec3, 3> matrix{}, inverse{};
      Stencil stencil;
      for (const auto &[neighbor, shift] : patch) {
        Vec3 delta = mesh.cells[neighbor].center + shift - element.center;
        double length = norm(delta);
        if (length == 0 || dot(delta, direction) < -1e-10 * length)
          continue;
        Vec3 row = delta / (length * length);
        stencil.emplace_back(neighbor, row);
        for (Index axis = 0; axis < dimension; ++axis)
          matrix[axis] = matrix[axis] + delta[axis] * row;
      }
      for (Index axis = 0; axis < dimension; ++axis)
        inverse[axis][axis] = 1;
      for (Index axis = 0; axis < dimension; ++axis) {
        double pivot = matrix[axis][axis];
        if (pivot < 1e-9)
          return;
        matrix[axis] = matrix[axis] / pivot;
        inverse[axis] = inverse[axis] / pivot;
        for (Index row = 0; row < dimension; ++row)
          if (row != axis) {
            inverse[row] = inverse[row] - matrix[row][axis] * inverse[axis];
            matrix[row] = matrix[row] - matrix[row][axis] * matrix[axis];
          }
      }
      for (auto &entry : stencil) {
        Vec3 row = entry.second;
        for (Index axis = 0; axis < dimension; ++axis)
          entry.second[axis] = dot(inverse[axis], row);
      }
      next[cell].push_back(std::move(stencil));
    };
    fit({});
    for (Index index : element.faces) {
      const auto &face = mesh.faces[index];
      fit(face.owner == cell ? face.normal : -1.0 * face.normal);
    }
  }
  stencils_.swap(next);
  stencil_revision_ = mesh.geometry_token();
}

Vector UnstructuredReconstruction::reconstruct(const Mesh &mesh, std::span<const double> state,
                                               Index components, Index cell, const Face &face, double,
                                               std::span<const Vec3>) const {
  if (&mesh != mesh_ || cell >= mesh.cells.size() || !components || state.size() != mesh.cells.size() * components)
    throw Error("invalid unstructured reconstruction state");
  std::shared_lock lock(stencil_mutex_);
  if (stencil_revision_.stale()) {
    lock.unlock();
    std::unique_lock update(stencil_mutex_);
    if (stencil_revision_.stale())
      build_stencils(mesh);
    update.unlock();
    lock.lock();
  }
  auto center = state.subspan(cell * components, components);
  Vector result(center.begin(), center.end());
  const auto &patch = stencils_[cell];
  if (patch.empty())
    return result;
  Vec3 offset = face.center - mesh.cells[cell].center;
  std::vector<Vec3> gradients(patch.size());
  Vector smoothness(patch.size());
  for (Index component = 0; component < components; ++component) {
    double maximum = 0;
    for (Index index = 0; index < patch.size(); ++index) {
      Vec3 gradient{};
      for (const auto &[neighbor, coefficient] : patch[index])
        gradient = gradient + (state[neighbor * components + component] - center[component]) * coefficient;
      gradients[index] = gradient;
      smoothness[index] = dot(gradient, gradient);
      maximum = std::max(maximum, smoothness[index]);
    }
    if (maximum == 0)
      continue;
    double sum = 0;
    for (double &indicator : smoothness) {
      double ratio = 1 / (1e-12 + indicator / maximum);
      indicator = method_ == Reconstruction::weno ? ratio * ratio : std::pow(1 + ratio, 6);
      sum += indicator;
    }
    double correction = 0, total = 0;
    for (Index index = 0; index < patch.size(); ++index) {
      double weight = index == 0 ? 4 * static_cast<double>(patch.size()) : 1;
      if (method_ == Reconstruction::weno)
        weight *= smoothness[index];
      else if (smoothness[index] < 1e-5 * sum)
        continue;
      total += weight;
      correction += weight * dot(gradients[index], offset);
    }
    result[component] += correction / total;
  }
  return result;
}
}
