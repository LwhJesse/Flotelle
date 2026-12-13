// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/mesh.h>
#include <flotelle/geometry.h>
#include <limits>
#include <map>

namespace flotelle {
bool Mesh::has_cell_metric(std::string_view name) const {
  auto found = cell_metrics_.find(std::string(name));
  if (found == cell_metrics_.end()) return false;
  auto &metric = found->second;
  if (metric.revision != geometry_revision) {
    if (!metric.generator) return false;
    metric.values = metric.generator(*this);
    if (metric.values.size() != cells.size()) throw Error("cell metric size mismatch: " + std::string(name));
    check_finite(metric.values);
    metric.revision = geometry_revision;
  }
  return metric.values.size() == cells.size();
}
std::span<const double> Mesh::cell_metric(std::string_view name) const {
  if (!has_cell_metric(name)) throw Error("missing or stale cell metric: " + std::string(name));
  return cell_metrics_.at(std::string(name)).values;
}
std::vector<std::string> Mesh::cell_metric_names() const {
  std::vector<std::string> names;
  for (const auto &[name, metric] : cell_metrics_)
    if (metric.revision == geometry_revision || metric.generator) names.push_back(name);
  std::sort(names.begin(), names.end());
  return names;
}
void Mesh::set_cell_metric(std::string name, Vector values, std::function<Vector(const Mesh &)> generator) {
  if (name.empty() || values.size() != cells.size()) throw Error("invalid cell metric: " + name);
  check_finite(values);
  cell_metrics_.insert_or_assign(std::move(name), CellMetric{geometry_revision, std::move(values), std::move(generator)});
}

void Mesh::validate() const {
  if (dimension != 2 && dimension != 3)
    throw Error("mesh dimension must be 2 or 3");
  if (cells.empty())
    throw Error("mesh has no cells");
  for (const auto &c : cells) {
    if (!(c.volume > 0) || !std::isfinite(c.volume))
      throw Error("nonpositive cell volume");
    for (auto v : c.vertices)
      if (v >= points.size())
        throw Error("cell vertex out of range");
    for (auto f : c.faces)
      if (f >= faces.size())
        throw Error("cell face out of range");
  }
  for (const auto &e : edges)
    if (e.vertices[0] >= points.size() || e.vertices[1] >= points.size() || e.length <= 0)
      throw Error("invalid edge");
  for (const auto &f : faces) {
    if (f.owner >= cells.size() || (f.neighbor && (*f.neighbor >= cells.size() || *f.neighbor == f.owner)))
      throw Error("invalid face adjacency");
    if (!(f.area > 0) || !std::isfinite(f.area))
      throw Error("nonpositive face area");
    if (std::abs(norm(f.normal) - 1) > 1e-10)
      throw Error("face normal is not unit length");
    for (auto v : f.vertices)
      if (v >= points.size())
        throw Error("face vertex out of range");
  }
}
void Mesh::revise() {
  std::uint64_t key = 14695981039346656037ull;
  auto mix = [&](Index value) { key = (key ^ value) * 1099511628211ull; };
  auto indices = [&](const auto &ids) { mix(ids.size()); for (auto id : ids) mix(id); };
  mix(static_cast<Index>(dimension));
  mix(points.size());
  mix(cells.size());
  for (const auto &cell : cells) {
    mix(static_cast<Index>(cell.type));
    mix(cell.zone);
    indices(cell.vertices);
    indices(cell.faces);
  }
  mix(faces.size());
  for (const auto &face : faces) {
    indices(face.vertices);
    mix(face.owner);
    mix(face.neighbor.value_or(cells.size()));
    mix(face.periodic_partner.value_or(faces.size()));
    mix(std::hash<std::string>{}(face.boundary));
  }
  if (key != connectivity_) topology_.renew();
  connectivity_ = key;
  geometry_.renew();
  ++geometry_revision;
}
std::vector<Vec3> face_area_weights(const Mesh &mesh, const Face &face, double interval) {
  const Index n = face.vertices.size();
  if (mesh.dimension == 2)
    return std::vector<Vec3>(2, (face.area / 2) * face.normal);
  std::vector<Vec3> weights(n);
  Vec3 velocity{}, center_weight{}, direction{};
  for (Index i : face.vertices)
    velocity = velocity + mesh.points[i].velocity / static_cast<double>(n);
  for (Index i = 0; i < n; ++i) {
    Index j = (i + 1) % n;
    const auto &a = mesh.points[face.vertices[i]], &b = mesh.points[face.vertices[j]];
    auto area = cross(a.current - face.center, b.current - face.center);
    direction = direction + area;
    // The linear time term integrates to zero on the symmetric interval.
    auto average = area + (interval * interval / 12) * cross(a.velocity - velocity, b.velocity - velocity);
    auto share = average / 6.;
    weights[i] = weights[i] + share;
    weights[j] = weights[j] + share;
    center_weight = center_weight + share;
  }
  const double sign = dot(direction, face.normal) < 0 ? -1. : 1.;
  for (auto &w : weights)
    w = sign * (w + center_weight / static_cast<double>(n));
  return weights;
}

double mesh_flux(const Mesh &mesh, const Face &face, double interval) {
  if (mesh.dimension == 2)
    return 0.5 * face.area *
           dot(mesh.points[face.vertices[0]].velocity + mesh.points[face.vertices[1]].velocity, face.normal);
  auto weights = face_area_weights(mesh, face, interval);
  double sum = 0;
  for (Index i = 0; i < weights.size(); ++i)
    sum += dot(weights[i], mesh.points[face.vertices[i]].velocity);
  return sum;
}

void Mesh::rebuild_geometry() {
  revise();
  for (auto &c : cells) {
    if (c.vertices.empty())
      throw Error("cell without vertices");
    c.center = {};
    for (auto v : c.vertices)
      c.center = c.center + points.at(v).current;
    c.center = c.center / static_cast<double>(c.vertices.size());
  }
  for (auto &f : faces) {
    if (f.vertices.size() < 2)
      throw Error("face without vertices");
    f.center = {};
    for (auto v : f.vertices)
      f.center = f.center + points.at(v).current;
    f.center = f.center / static_cast<double>(f.vertices.size());
    Vec3 n{};
    if (dimension == 2) {
      Vec3 e = points.at(f.vertices[1]).current - points.at(f.vertices[0]).current;
      n = {e[1], -e[0], 0};
      f.area = norm(e);
    } else {
      auto a = points.at(f.vertices[0]).current;
      for (Index j = 1; j + 1 < f.vertices.size(); ++j) {
        auto b = points.at(f.vertices[j]).current;
        auto c = points.at(f.vertices[j + 1]).current;
        n = n + cross(b - a, c - a);
      }
      f.area = 0.5 * norm(n);
    }
    if (f.area <= 0)
      throw Error("degenerate face");
    Vec3 direction = f.neighbor ? cells.at(*f.neighbor).center - cells.at(f.owner).center
                                : f.center - cells.at(f.owner).center;
    if (dot(n, direction) < 0)
      n = -1.0 * n;
    f.normal = unit(n);
  }
  for (Index ci = 0; ci < cells.size(); ++ci) {
    auto &c = cells[ci];
    if (c.quadratic()) continue;
    if (dimension == 2) {
      double twice_area = 0;
      for (Index j = 0; j < c.vertices.size(); ++j) {
        const auto a = points[c.vertices[j]].current;
        const auto b = points[c.vertices[(j + 1) % c.vertices.size()]].current;
        twice_area += a[0] * b[1] - a[1] * b[0];
      }
      c.volume = 0.5 * std::abs(twice_area);
    } else {
      double volume = 0;
      for (Index fi : c.faces) {
        const auto &f = faces[fi];
        // The face center belongs to every triangle of the center fan.
        volume += (f.owner == ci ? 1.0 : -1.0) * f.area * dot(f.normal, f.center - c.center) / 3.0;
      }
      c.volume = std::abs(volume);
    }
  }
  rebuild_curved_geometry(*this);
  compute_adjacency();
}
void Mesh::rebuild_adjacency() {
  revise();
  validate();
  compute_adjacency();
}
void Mesh::compute_adjacency() {
  edges.clear();
  std::map<std::array<Index, 2>, Index> edge_ids;
  for (Index fi = 0; fi < faces.size(); ++fi) {
    const auto &f = faces[fi];
    if (f.vertices.size() < 2) throw Error("face without vertices");
    Index edge_count = dimension == 2 ? 1 : f.vertices.size();
    for (Index j = 0; j < edge_count; ++j) {
      std::array<Index, 2> vertices = {f.vertices[j], f.vertices[(j + 1) % f.vertices.size()]};
      if (vertices[0] > vertices[1])
        std::swap(vertices[0], vertices[1]);
      auto [it, inserted] = edge_ids.emplace(vertices, edges.size());
      if (inserted) {
        Vec3 a = points[vertices[0]].current, b = points[vertices[1]].current;
        edges.push_back({vertices, 0.5 * (a + b), norm(b - a), {}});
      }
      edges[it->second].faces.push_back(fi);
    }
  }
  neighbors.assign(cells.size(), {});
  for (Index i = 0; i < faces.size(); ++i) {
    const auto &f = faces[i];
    if (f.neighbor) {
      neighbors[f.owner].push_back(*f.neighbor);
      neighbors[*f.neighbor].push_back(f.owner);
    }
  }
  for (auto &n : neighbors) {
    std::sort(n.begin(), n.end());
    n.erase(std::unique(n.begin(), n.end()), n.end());
  }
  validate();
}
Mesh Mesh::cartesian(Index nx, Index ny, Index nz, Vec3 lo, Vec3 hi, int requested_dimension) {
  int dimension = requested_dimension == 0 ? (nz == 1 ? 2 : 3) : requested_dimension;
  if (dimension != 2 && dimension != 3)
    throw Error("invalid Cartesian dimension");
  if (dimension == 2 && nz != 1)
    throw Error("2D Cartesian mesh requires nz=1");
  if (nx == 0 || ny == 0 || nz == 0 || hi[0] <= lo[0] || hi[1] <= lo[1] || (dimension == 3 && hi[2] <= lo[2]))
    throw Error("invalid Cartesian mesh dimensions");
  Mesh mesh;
  mesh.dimension = dimension;
  const Index vz = mesh.dimension == 2 ? 1 : nz + 1;
  const double dx = (hi[0] - lo[0]) / static_cast<double>(nx), dy = (hi[1] - lo[1]) / static_cast<double>(ny);
  const double dz = mesh.dimension == 2 ? 1 : (hi[2] - lo[2]) / static_cast<double>(nz);
  auto vertex = [&](Index i, Index j, Index k) { return (k * (ny + 1) + j) * (nx + 1) + i; };
  auto cell = [&](Index i, Index j, Index k) { return (k * ny + j) * nx + i; };
  for (Index k = 0; k < vz; ++k)
    for (Index j = 0; j <= ny; ++j)
      for (Index i = 0; i <= nx; ++i) {
        Vec3 p = {lo[0] + dx * static_cast<double>(i), lo[1] + dy * static_cast<double>(j),
                  mesh.dimension == 2 ? 0 : lo[2] + dz * static_cast<double>(k)};
        mesh.points.push_back({p, p, {}});
      }
  for (Index k = 0; k < nz; ++k)
    for (Index j = 0; j < ny; ++j)
      for (Index i = 0; i < nx; ++i) {
        Cell c;
        c.type = mesh.dimension == 2 ? CellType::quadrilateral : CellType::hexahedron;
        c.vertices = {vertex(i, j, k), vertex(i + 1, j, k), vertex(i + 1, j + 1, k), vertex(i, j + 1, k)};
        if (mesh.dimension == 3)
          for (auto v : std::array<Index, 4>{vertex(i, j, k + 1), vertex(i + 1, j, k + 1),
                                             vertex(i + 1, j + 1, k + 1), vertex(i, j + 1, k + 1)})
            c.vertices.push_back(v);
        c.volume = dx * dy * dz;
        mesh.cells.push_back(std::move(c));
      }
  auto addface = [&](std::vector<Index> vertices, Index owner, std::optional<Index> neighbor,
                     std::string boundary) {
    Index id = mesh.faces.size();
    mesh.faces.push_back({std::move(vertices), owner, neighbor, {}, {}, 0, std::move(boundary), {}});
    mesh.cells[owner].faces.push_back(id);
    if (neighbor)
      mesh.cells[*neighbor].faces.push_back(id);
  };
  for (Index k = 0; k < nz; ++k)
    for (Index j = 0; j < ny; ++j)
      for (Index i = 0; i <= nx; ++i) {
        Index owner = cell(i == 0 ? 0 : i - 1, j, k);
        auto neighbor = i == 0 || i == nx ? std::optional<Index>{} : std::optional<Index>{cell(i, j, k)};
        std::vector<Index> vs = {vertex(i, j, k), vertex(i, j + 1, k)};
        if (mesh.dimension == 3)
          vs = {vertex(i, j, k), vertex(i, j + 1, k), vertex(i, j + 1, k + 1), vertex(i, j, k + 1)};
        addface(vs, owner, neighbor, i == 0 ? "xmin" : i == nx ? "xmax" : "");
      }
  for (Index k = 0; k < nz; ++k)
    for (Index j = 0; j <= ny; ++j)
      for (Index i = 0; i < nx; ++i) {
        Index owner = cell(i, j == 0 ? 0 : j - 1, k);
        auto neighbor = j == 0 || j == ny ? std::optional<Index>{} : std::optional<Index>{cell(i, j, k)};
        std::vector<Index> vs = {vertex(i, j, k), vertex(i + 1, j, k)};
        if (mesh.dimension == 3)
          vs = {vertex(i, j, k), vertex(i + 1, j, k), vertex(i + 1, j, k + 1), vertex(i, j, k + 1)};
        addface(vs, owner, neighbor, j == 0 ? "ymin" : j == ny ? "ymax" : "");
      }
  if (mesh.dimension == 3)
    for (Index k = 0; k <= nz; ++k)
      for (Index j = 0; j < ny; ++j)
        for (Index i = 0; i < nx; ++i) {
          Index owner = cell(i, j, k == 0 ? 0 : k - 1);
          auto neighbor = k == 0 || k == nz ? std::optional<Index>{} : std::optional<Index>{cell(i, j, k)};
          addface({vertex(i, j, k), vertex(i + 1, j, k), vertex(i + 1, j + 1, k), vertex(i, j + 1, k)}, owner,
                  neighbor,
                  k == 0    ? "zmin"
                  : k == nz ? "zmax"
                            : "");
        }
  mesh.rebuild_geometry();
  return mesh;
}

Mesh Mesh::from_polyhedra(std::vector<Vec3> vertices,
                          std::vector<std::vector<std::vector<Index>>> cell_faces) {
  if (vertices.empty() || cell_faces.empty())
    throw Error("polyhedral mesh needs vertices and cells");
  Mesh mesh;
  mesh.dimension = 3;
  for (auto p : vertices)
    mesh.points.push_back({p, p, {}});
  std::map<std::vector<Index>, Index> face_ids;
  for (const auto &loops : cell_faces) {
    if (loops.size() < 4)
      throw Error("polyhedron needs at least four faces");
    Index cell_id = mesh.cells.size();
    Cell cell;
    cell.type = CellType::polyhedron;
    std::map<std::array<Index, 2>, Index> edge_use;
    for (const auto &loop : loops) {
      if (loop.size() < 3)
        throw Error("polyhedron face needs at least three vertices");
      auto key = loop;
      std::sort(key.begin(), key.end());
      if (std::adjacent_find(key.begin(), key.end()) != key.end() || key.back() >= vertices.size())
        throw Error("invalid polyhedron face vertices");
      for (Index j = 0; j < loop.size(); ++j) {
        std::array<Index, 2> edge = {loop[j], loop[(j + 1) % loop.size()]};
        if (edge[0] > edge[1])
          std::swap(edge[0], edge[1]);
        ++edge_use[edge];
      }
      cell.vertices.insert(cell.vertices.end(), loop.begin(), loop.end());
      auto [it, inserted] = face_ids.emplace(key, mesh.faces.size());
      if (inserted)
        mesh.faces.push_back({loop, cell_id, {}, {}, {}, 0, "boundary", {}});
      else {
        Face &shared = mesh.faces[it->second];
        if (shared.neighbor || shared.owner == cell_id)
          throw Error("nonmanifold polyhedron face");
        shared.neighbor = cell_id;
        shared.boundary.clear();
      }
      cell.faces.push_back(it->second);
    }
    for (const auto &[edge, count] : edge_use)
      if (count != 2)
        throw Error("polyhedron faces do not form a closed shell");
    std::sort(cell.vertices.begin(), cell.vertices.end());
    cell.vertices.erase(std::unique(cell.vertices.begin(), cell.vertices.end()), cell.vertices.end());
    mesh.cells.push_back(std::move(cell));
  }
  mesh.rebuild_geometry();
  return mesh;
}

} // namespace flotelle

namespace flotelle {
void Mesh::pair_periodic(const std::string &first, const std::string &second, Vec3 translation,
                         double tolerance) {
  std::vector<Index> a, b;
  for (Index i = 0; i < faces.size(); ++i) {
    if (faces[i].boundary == first)
      a.push_back(i);
    else if (faces[i].boundary == second)
      b.push_back(i);
  }
  if (a.empty() || a.size() != b.size())
    throw Error("periodic boundary face counts differ");
  std::vector<bool> used(b.size(), false);
  std::vector<std::pair<Index, Index>> pairs;
  for (Index fi : a) {
    bool matched = false;
    for (Index j = 0; j < b.size(); ++j)
      if (!used[j]) {
        Index fj = b[j];
        if (norm(faces[fi].center + translation - faces[fj].center) < tolerance &&
            std::abs(faces[fi].area - faces[fj].area) < tolerance &&
            norm(faces[fi].normal + faces[fj].normal) < tolerance) {
          pairs.emplace_back(fi, fj);
          used[j] = true;
          matched = true;
          break;
        }
      }
    if (!matched)
      throw Error("periodic face match failed");
  }
  for (auto [fi, fj] : pairs) {
    faces[fi].periodic_partner = fj;
    faces[fj].periodic_partner = fi;
  }
  revise();
}
} // namespace flotelle
