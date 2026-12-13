// SPDX-License-Identifier: MIT
#include <flotelle/adaptation.h>
#include <flotelle/coupling.h>
#include <numeric>

namespace flotelle {
namespace {
struct Box {
  Vec3 low, high;
  auto operator<=>(const Box &) const = default;
  Box child(Index bits) const {
    Box result = *this;
    for (Index axis = 0; axis < 3; ++axis)
      ((bits >> axis) & 1 ? result.low : result.high)[axis] = std::midpoint(low[axis], high[axis]);
    return result;
  }
  Box side(Index axis, bool upper) const {
    Box result = *this;
    result.low[axis] = result.high[axis] = (upper ? high : low)[axis];
    return result;
  }
  std::vector<Vec3> corners() const {
    std::vector<Vec3> result;
    Index axes = 0;
    for (Index axis = 0; axis < 3; ++axis)
      if (low[axis] != high[axis])
        axes |= Index{1} << axis;
    for (Index bits : {0u, 1u, 3u, 2u, 4u, 5u, 7u, 6u}) {
      if (bits & ~axes)
        continue;
      Vec3 point = low;
      for (Index axis = 0; axis < 3; ++axis)
        if ((bits >> axis) & 1)
          point[axis] = high[axis];
      result.push_back(point);
    }
    if (axes == 5 || axes == 6)
      std::swap(result[2], result[3]);
    return result;
  }
};
Box bounds(const Mesh &mesh, const Cell &cell) {
  if (cell.vertices.size() != Index{1} << mesh.dimension ||
      cell.type != (mesh.dimension == 2 ? CellType::quadrilateral : CellType::hexahedron))
    throw Error("Cartesian adaptation requires quads or hexes");
  Vec3 first = mesh.points.at(cell.vertices.front()).current;
  Box result{first, first};
  std::set<Vec3> vertices;
  for (Index vertex : cell.vertices) {
    const auto &point = mesh.points.at(vertex);
    if (point.current != point.reference || point.velocity != Vec3{} || !std::isfinite(norm(point.current)))
      throw Error("Cartesian adaptation requires stationary points");
    vertices.insert(point.current);
    for (Index axis = 0; axis < 3; ++axis) {
      result.low[axis] = std::min(result.low[axis], point.current[axis]);
      result.high[axis] = std::max(result.high[axis], point.current[axis]);
    }
  }
  const auto corners = result.corners();
  if (corners.size() != cell.vertices.size() || vertices != std::set<Vec3>(corners.begin(), corners.end()) ||
      (mesh.dimension == 2 && result.low[2] != 0))
    throw Error("expected axis-aligned Cartesian cells");
  return result;
}
Index normal_axis(const Face &face) {
  for (Index axis = 0; axis < 3; ++axis)
    if (std::abs(face.normal[axis]) == 1)
      return axis;
  throw Error("non-Cartesian boundary");
}
using Fields = std::span<Field<double> *const>;
void migrate(Mesh &mesh, Mesh next, Fields fields, const auto &transfer) {
  std::vector<Field<double>> replacements;
  std::set<Field<double> *> unique;
  for (auto *field : fields) {
    if (!field || !unique.insert(field).second || field->location() != Location::cell ||
        field->entities() != mesh.cells.size())
      throw Error("adaptation requires distinct matching cell fields");
    auto &output =
        replacements.emplace_back(field->name(), field->location(), field->role(), next.cells.size(),
                                  field->components(), field->time_levels(), field->layout());
    transfer(*field, output, next);
  }
  for (Index index = 0; index < fields.size(); ++index)
    fields[index]->replace_data(std::move(replacements[index]));
  mesh = std::move(next);
}
} // namespace

CartesianAmr::CartesianAmr(const Mesh &mesh, Indicator mark, Index maximum_level)
    : roots_(mesh), mark_(std::move(mark)), maximum_level_(maximum_level) {
  mesh.validate();
  if (!mark_)
    throw Error("missing AMR indicator");
  for (const auto &cell : mesh.cells) {
    bounds(mesh, cell);
    if (cell.faces.size() != static_cast<Index>(2 * mesh.dimension))
      throw Error("AMR needs a conforming root mesh");
    leaves_.push_back({leaves_.size(), {}});
  }
}

Mesh CartesianAmr::rebuild(const std::vector<Leaf> &leaves) const {
  Mesh next;
  next.dimension = roots_.dimension;
  std::map<Vec3, Index> points;
  auto vertices = [&](const Box &region) {
    std::vector<Index> result;
    for (const auto &point : region.corners()) {
      auto [entry, inserted] = points.emplace(point, points.size());
      if (inserted)
        next.points.push_back({point, point, {}});
      result.push_back(entry->second);
    }
    return result;
  };
  auto add_face = [&](Box side, Index owner, std::optional<Index> neighbor, std::string boundary) {
    Index face = next.faces.size();
    next.faces.push_back({vertices(side), owner, neighbor, {}, {}, 0, std::move(boundary), {}});
    next.cells[owner].faces.push_back(face);
    if (neighbor)
      next.cells[*neighbor].faces.push_back(face);
    return face;
  };
  std::map<Box, Index> unmatched;
  std::map<std::pair<Index, std::vector<Index>>, Index> periodic;
  for (const auto &leaf : leaves) {
    const auto &root = roots_.cells[leaf.root];
    Box original = bounds(roots_, root), region = original;
    for (Index bits : leaf.path)
      region = region.child(bits);
    Index owner = next.cells.size();
    next.cells.push_back({root.type, vertices(region), {}, {}, 0, root.zone});
    for (Index face_id : root.faces) {
      const auto &face = roots_.faces[face_id];
      Index axis = normal_axis(face);
      bool upper = (face.normal[axis] > 0) == (face.owner == leaf.root);
      Box side = region.side(axis, upper);
      if (!face.neighbor && side.low[axis] == original.side(axis, upper).low[axis]) {
        Index id = add_face(side, owner, {}, face.boundary);
        if (face.periodic_partner) {
          auto path = leaf.path;
          for (auto &bits : path)
            bits &= ~(Index{1} << axis);
          auto partner = periodic.find({*face.periodic_partner, path});
          if (partner == periodic.end())
            periodic.emplace(std::make_pair(face_id, path), id);
          else {
            next.faces[id].periodic_partner = partner->second;
            next.faces[partner->second].periodic_partner = id;
            periodic.erase(partner);
          }
        }
      } else {
        auto [entry, inserted] = unmatched.emplace(side, owner);
        if (!inserted) {
          add_face(side, entry->second, owner, {});
          unmatched.erase(entry);
        }
      }
    }
  }
  if (!periodic.empty())
    throw Error("AMR periodic mismatch");
  for (auto entry = unmatched.begin(); entry != unmatched.end();) {
    const auto &[side, owner] = *entry;
    if (!unmatched.contains(side.child(0))) {
      ++entry;
      continue;
    }
    for (Index bits = 0; bits < (Index{1} << next.dimension); ++bits) {
      bool duplicate = false;
      for (Index axis = 0; axis < 3; ++axis)
        if (side.low[axis] == side.high[axis] && ((bits >> axis) & 1))
          duplicate = true;
      if (duplicate)
        continue;
      Box part = side.child(bits);
      auto fine = unmatched.find(part);
      if (fine == unmatched.end() || fine == entry)
        throw Error("incomplete AMR interface");
      add_face(part, owner, fine->second, {});
      unmatched.erase(fine);
    }
    entry = unmatched.erase(entry);
  }
  if (!unmatched.empty())
    throw Error("unmatched AMR interface");
  next.rebuild_geometry();
  return next;
}

void CartesianAmr::adapt(Mesh &mesh, Fields fields) {
  mesh.validate();
  if (mesh.dimension != roots_.dimension || mesh.cells.size() != leaves_.size())
    throw Error("AMR mesh layout changed");
  const Index children = Index{1} << mesh.dimension;
  std::vector<Index> target, family(leaves_.size());
  for (Index cell = 0; cell < leaves_.size(); ++cell) {
    const auto &leaf = leaves_[cell];
    const auto &root = roots_.cells[leaf.root];
    Box expected = bounds(roots_, root);
    for (Index bits : leaf.path)
      expected = expected.child(bits);
    if (bounds(mesh, mesh.cells[cell]) != expected || mesh.cells[cell].zone != root.zone)
      throw Error("AMR mesh geometry or zone changed");
    Index depth = level(cell);
    auto mark = mark_(cell, depth);
    target.push_back(mark == AdaptMark::refine && depth < maximum_level_ ? depth + 1
                     : mark == AdaptMark::coarsen && depth               ? depth - 1
                                                                         : depth);
    family[cell] = cell;
  }
  for (Index cell = 0; cell < leaves_.size(); ++cell) {
    if (!level(cell) || leaves_[cell].path.back() != 0 || cell + children > leaves_.size())
      continue;
    const auto &last = leaves_[cell + children - 1];
    auto sibling = leaves_[cell].path;
    sibling.back() = children - 1;
    if (last.root == leaves_[cell].root && last.path == sibling)
      std::fill_n(family.begin() + static_cast<std::ptrdiff_t>(cell), children, cell);
  }
  bool changed;
  do {
    changed = false;
    for (Index cell = 0; cell < leaves_.size(); ++cell) {
      if (target[cell] >= level(cell))
        continue;
      Index first = family[cell];
      if (first + children > leaves_.size() || family[first + children - 1] != first ||
          !std::all_of(target.begin() + static_cast<std::ptrdiff_t>(first),
                       target.begin() + static_cast<std::ptrdiff_t>(first + children),
                       [&](Index depth) { return depth < level(cell); })) {
        target[cell] = level(cell);
        changed = true;
      }
    }
    for (const auto &face : mesh.faces) {
      auto neighbor = face.neighbor;
      if (face.periodic_partner)
        neighbor = mesh.faces.at(*face.periodic_partner).owner;
      if (!neighbor)
        continue;
      Index &left = target[face.owner], &right = target[*neighbor];
      Index jump = face.periodic_partner ? 0 : 1;
      if (std::max(left, right) > std::min(left, right) + jump) {
        if (left < right)
          left = right - jump;
        else
          right = left - jump;
        changed = true;
      }
    }
  } while (changed);
  std::vector<Leaf> leaves;
  std::vector<std::pair<Index, Index>> sources;
  for (Index cell = 0; cell < leaves_.size();) {
    auto leaf = leaves_[cell];
    Index count = target[cell] < level(cell) ? children : 1;
    if (count > 1)
      leaf.path.pop_back();
    if (target[cell] > level(cell)) {
      for (Index bits = 0; bits < children; ++bits) {
        leaves.push_back(leaf);
        leaves.back().path.push_back(bits);
        sources.emplace_back(cell, 1);
      }
    } else {
      leaves.push_back(std::move(leaf));
      sources.emplace_back(cell, count);
    }
    cell += count;
  }
  migrate(mesh, rebuild(leaves), fields, [&](const auto &input, auto &output, const Mesh &) {
    for (Index cell = 0; cell < sources.size(); ++cell) {
      auto [first, count] = sources[cell];
      for (Index time = 0; time < input.time_levels(); ++time)
        for (Index component = 0; component < input.components(); ++component) {
          if (count == 1) {
            output.value(cell, component, time) = input.value(first, component, time);
            continue;
          }
          double sum = 0, volume = 0;
          for (Index source = first; source < first + count; ++source) {
            sum += mesh.cells[source].volume * input.value(source, component, time);
            volume += mesh.cells[source].volume;
          }
          output.value(cell, component, time) = sum / volume;
        }
    }
  });
  leaves_ = std::move(leaves);
}

void remesh_conservative(Mesh &mesh, Mesh replacement, Fields fields) {
  ConservativeCellTransfer projection(mesh, replacement);
  migrate(mesh, std::move(replacement), fields, [&](const auto &input, auto &output, const Mesh &) {
    projection.apply(input, output);
  });
}

void remesh_cartesian(Mesh &mesh, const std::array<Vector, 3> &coordinates, Fields fields) {
  mesh.validate();
  Index dimension = static_cast<Index>(mesh.dimension);
  std::array<Index, 3> counts{1, 1, 1};
  double volume = 1;
  for (Index axis = 0; axis < dimension; ++axis) {
    const auto &line = coordinates[axis];
    if (line.size() < 2 || !std::ranges::all_of(line, [](double value) { return std::isfinite(value); }) ||
        std::adjacent_find(line.begin(), line.end(), std::greater_equal<>()) != line.end())
      throw Error("invalid remeshing coordinates");
    counts[axis] = line.size() - 1;
    volume *= line.back() - line.front();
  }
  Index zone = mesh.cells.front().zone;
  double original_volume = 0;
  for (const auto &cell : mesh.cells) {
    bounds(mesh, cell);
    if (cell.zone != zone)
      throw Error("remeshing requires a single zone");
    original_volume += cell.volume;
  }
  if (std::abs(volume - original_volume) > 1e-10 * original_volume)
    throw Error("remeshing changed domain volume");
  using Patch = std::pair<std::string, bool>;
  std::map<std::pair<Index, bool>, Patch> patches;
  for (const auto &face : mesh.faces) {
    if (face.neighbor)
      continue;
    Index axis = normal_axis(face);
    bool upper = face.normal[axis] > 0;
    const auto &line = coordinates[axis];
    if (std::abs(face.center[axis] - (upper ? line.back() : line.front())) >
        1e-11 * (line.back() - line.front()))
      throw Error("remeshing changed boundary position");
    Patch patch{face.boundary, face.periodic_partner.has_value()};
    auto [entry, inserted] = patches.emplace(std::make_pair(axis, upper), patch);
    if (!inserted && entry->second != patch)
      throw Error("remeshing would merge boundary patches");
  }
  Mesh next = Mesh::cartesian(counts[0], counts[1], counts[2], {}, {1, 1, 1}, mesh.dimension);
  for (auto &point : next.points) {
    for (Index axis = 0; axis < dimension; ++axis) {
      Index node = static_cast<Index>(std::round(point.current[axis] * static_cast<double>(counts[axis])));
      point.current[axis] = coordinates[axis].at(node);
    }
    point.reference = point.current;
  }
  for (auto &cell : next.cells)
    cell.zone = zone;
  next.rebuild_geometry();
  for (auto &face : next.faces)
    if (!face.neighbor) {
      Index axis = normal_axis(face);
      face.boundary = patches.at({axis, face.normal[axis] > 0}).first;
    }
  for (Index axis = 0; axis < dimension; ++axis) {
    const auto &[lower, periodic] = patches.at({axis, false});
    const auto &[upper, paired] = patches.at({axis, true});
    if (periodic != paired)
      throw Error("invalid periodic boundary");
    if (periodic) {
      Vec3 translation{};
      translation[axis] = coordinates[axis].back() - coordinates[axis].front();
      next.pair_periodic(lower, upper, translation);
    }
  }
  migrate(mesh, std::move(next), fields, [&](const auto &input, auto &output, const Mesh &target) {
    ConservativeCartesianTransfer(mesh, target).apply(input, output);
  });
}
} // namespace flotelle
