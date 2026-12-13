// SPDX-License-Identifier: MIT
#include <flotelle/overset.h>

namespace flotelle {
namespace {
Vec3 tensor_center(const Mesh &mesh, const Cell &cell) {
  if (cell.vertices.empty())
    throw Error("empty overset cell");
  Vec3 low = mesh.points[cell.vertices.front()].current, high = low;
  for (Index vertex : cell.vertices)
    for (Index axis = 0; axis < static_cast<Index>(mesh.dimension); ++axis) {
      double value = mesh.points[vertex].current[axis];
      low[axis] = std::min(low[axis], value);
      high[axis] = std::max(high[axis], value);
    }
  return 0.5 * (low + high);
}
}

CartesianOverset::CartesianOverset(const Mesh &patch, Mask background_mask, Mask patch_mask)
    : patch_(patch), masks_{std::move(background_mask), std::move(patch_mask)} {
  if (!masks_[0] || !masks_[1])
    throw Error("missing overset mask");
}

void CartesianOverset::update(Mesh &background) {
  if (background.dimension != patch_.dimension || &background == &patch_)
    throw Error("incompatible overset grids");
  std::array<const Mesh *, 2> grids{&background, &patch_};
  decltype(roles_) roles;
  decltype(stencils_) stencils;
  for (Index grid : {0u, 1u}) {
    const auto &mesh = *grids[grid];
    mesh.validate();
    for (const auto &cell : mesh.cells)
      roles[grid].push_back(masks_[grid](cell));
    for (const auto &face : mesh.faces) {
      auto neighbor = face.neighbor;
      if (face.periodic_partner)
        neighbor = mesh.faces.at(*face.periodic_partner).owner;
      if (!neighbor)
        continue;
      auto &left = roles[grid][face.owner], &right = roles[grid][*neighbor];
      if (left == OversetRole::hole && right == OversetRole::active)
        right = OversetRole::fringe;
      if (right == OversetRole::hole && left == OversetRole::active)
        left = OversetRole::fringe;
    }
  }
  for (Index grid : {0u, 1u}) {
    const auto &donor = *grids[1 - grid];
    Index dimension = static_cast<Index>(donor.dimension);
    std::array<Vector, 3> lines;
    std::map<Vec3, Index> ids;
    for (Index index = 0; index < donor.cells.size(); ++index) {
      const auto &cell = donor.cells[index];
      auto center = tensor_center(donor, cell);
      if (cell.type != (dimension == 2 ? CellType::quadrilateral : CellType::hexahedron) ||
          cell.faces.size() != 2 * dimension || !std::isfinite(norm(cell.center)) ||
          !ids.emplace(center, index).second)
        throw Error("invalid Cartesian overset donor");
      for (Index face : cell.faces) {
        auto normal = donor.faces[face].normal;
        if (std::max({std::abs(normal[0]), std::abs(normal[1]), std::abs(normal[2])}) < 1 - 1e-12)
          throw Error("overset donors must be axis aligned");
      }
      for (Index axis = 0; axis < dimension; ++axis)
        lines[axis].push_back(center[axis]);
    }
    Index expected = 1;
    for (Index axis = 0; axis < dimension; ++axis) {
      auto &line = lines[axis];
      std::ranges::sort(line);
      line.erase(std::unique(line.begin(), line.end()), line.end());
      expected *= line.size();
    }
    if (expected != ids.size())
      throw Error("overset donor is not a tensor grid");
    for (Index index = 0; index < roles[grid].size(); ++index) {
      if (roles[grid][index] != OversetRole::fringe)
        continue;
      auto point = tensor_center(*grids[grid], grids[grid]->cells[index]);
      if (!std::isfinite(norm(point)))
        throw Error("invalid overset receptor center");
      std::vector<std::pair<Vec3, double>> corners{{{}, 1}};
      for (Index axis = 0; axis < dimension; ++axis) {
        const auto &line = lines[axis];
        auto upper = std::lower_bound(line.begin(), line.end(), point[axis]);
        if (upper != line.end() && *upper == point[axis]) {
          for (auto &corner : corners)
            corner.first[axis] = *upper;
          continue;
        }
        if (upper == line.begin() || upper == line.end())
          throw Error("overset fringe outside donor centers");
        double lower = *std::prev(upper);
        double fraction = (point[axis] - lower) / (*upper - lower);
        Index count = corners.size();
        for (Index corner = 0; corner < count; ++corner) {
          auto [position, weight] = corners[corner];
          corners[corner].first[axis] = lower;
          corners[corner].second *= 1 - fraction;
          position[axis] = *upper;
          corners.emplace_back(position, weight * fraction);
        }
      }
      for (const auto &[position, weight] : corners) {
        auto found = ids.find(position);
        if (found == ids.end() || roles[1 - grid][found->second] != OversetRole::active)
          throw Error("missing active overset donor");
        stencils[grid][index].emplace_back(found->second, weight);
      }
    }
  }
  roles_ = std::move(roles);
  stencils_ = std::move(stencils);
  background_revision_ = background.geometry_token();
  patch_revision_ = patch_.geometry_token();
}

void CartesianOverset::interpolate(Index components, const auto &value) const {
  check();
  for (Index grid : {0u, 1u})
    for (const auto &[cell, stencil] : stencils_[grid])
      for (Index component = 0; component < components; ++component) {
        double sum = 0;
        for (auto [donor, weight] : stencil)
          sum += weight * value(1 - grid, donor, component);
        value(grid, cell, component) = sum;
      }
}

void CartesianOverset::synchronize(Field<> &background, Field<> &patch) const {
  std::array fields{&background, &patch};
  for (Index grid : {0u, 1u})
    if (roles_[grid].empty() || fields[grid]->location() != Location::cell ||
        fields[grid]->entities() != roles_[grid].size() || &background == &patch ||
        background.components() != patch.components() || background.time_levels() != patch.time_levels())
      throw Error("invalid overset fields");
  for (Index level = 0; level < background.time_levels(); ++level)
    interpolate(background.components(), [&](Index grid, Index cell, Index component) -> double & {
      return fields[grid]->value(cell, component, level);
    });
  for (auto *field : fields)
    field->touch();
}

void CartesianOverset::synchronize_conservative(Field<> &background, Field<> &patch,
                                                std::array<std::span<const double>, 2> volumes) const {
  check();
  if (&background == &patch)
    throw Error("aliased overset grids");
  std::array original{&background, &patch};
  std::array trial{background, patch};
  synchronize(trial[0], trial[1]);
  long double total = 0;
  for (Index g : {0u, 1u}) {
    if (volumes[g].size() != roles_[g].size())
      throw Error("missing overset integration volumes");
    for (Index i = 0; i < volumes[g].size(); ++i) {
      double v = volumes[g][i];
      if (!(v >= 0) || (roles_[g][i] == OversetRole::hole && v != 0))
        throw Error("invalid overset integration volume");
      total += v;
    }
  }
  if (!(total > 0 && std::isfinite(total)))
    throw Error("invalid overset measure");
  // A constant shift commutes with partition-of-unity fringe interpolation.
  for (Index t = 0; t < background.time_levels(); ++t)
    for (Index c = 0; c < background.components(); ++c) {
      long double delta = 0;
      for (Index g : {0u, 1u})
        for (Index i = 0; i < volumes[g].size(); ++i)
          if (volumes[g][i] != 0)
            delta += static_cast<long double>(volumes[g][i]) *
                     (original[g]->value(i, c, t) - trial[g].value(i, c, t));
      for (Index g : {0u, 1u})
        for (Index i = 0; i < volumes[g].size(); ++i)
          if (roles_[g][i] != OversetRole::hole) {
            double &x = trial[g].value(i, c, t);
            x += static_cast<double>(delta / total);
            if (!std::isfinite(x))
              throw Error("nonfinite overset correction");
          }
    }
  for (Index g : {0u, 1u})
    original[g]->replace_data(std::move(trial[g]));
}

void CartesianOverset::synchronize(std::span<double> state, Index components) const {
  if (!components || roles_[0].empty() || state.size() != (roles_[0].size() + roles_[1].size()) * components)
    throw Error("invalid overset state");
  interpolate(components, [&](Index grid, Index cell, Index component) -> double & {
    return state[(grid * roles_[0].size() + cell) * components + component];
  });
}

OversetOperator::OversetOperator(const OversetConnectivity &connection, const SpatialOperator &background,
                                 const SpatialOperator &patch, Index components)
    : connection_(connection), grids_{&background, &patch}, components_(components) {
  if (!components || !size())
    throw Error("empty overset operator");
  for (Index grid : {0u, 1u})
    if (grids_[grid]->size() != components * connection.roles(grid).size())
      throw Error("incompatible overset operators");
}

void OversetOperator::residual(std::span<const double> state, double time, std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("overset residual size mismatch");
  Vector work(state.begin(), state.end());
  connection_.synchronize(work, components_);
  Index offset = 0;
  for (Index grid : {0u, 1u}) {
    auto roles = connection_.roles(grid);
    if (roles.size() * components_ != grids_[grid]->size())
      throw Error("overset layout changed");
    auto result = out.subspan(offset, grids_[grid]->size());
    grids_[grid]->residual(std::span(work).subspan(offset, result.size()), time, result);
    for (Index cell = 0; cell < roles.size(); ++cell)
      if (roles[cell] != OversetRole::active)
        std::ranges::fill(result.subspan(cell * components_, components_), 0.0);
    offset += result.size();
  }
  connection_.synchronize(out, components_);
}
} // namespace flotelle
