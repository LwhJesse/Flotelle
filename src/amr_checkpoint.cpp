// SPDX-License-Identifier: MIT
#include <flotelle/adaptation.h>
#include <algorithm>
#include "mesh_bytes.h"
#include <limits>

namespace flotelle {
namespace {
using detail::Reader;
using detail::Writer;
void write_mesh(Writer &out, const Mesh &mesh) {
  mesh.validate();
  out.integer(static_cast<Index>(mesh.dimension));
  out.integer(mesh.points.size());
  out.integer(mesh.faces.size());
  out.integer(mesh.cells.size());
  for (const auto &point : mesh.points) {
    out.vector(point.reference);
    out.vector(point.current);
    out.vector(point.velocity);
  }
  for (const auto &face : mesh.faces) {
    out.indices(face.vertices);
    out.integer(face.owner);
    out.integer(face.neighbor.value_or(mesh.cells.size()));
    out.integer(face.periodic_partner.value_or(mesh.faces.size()));
    out.string(face.boundary);
  }
  for (const auto &cell : mesh.cells) {
    out.integer(static_cast<Index>(cell.type));
    out.indices(cell.vertices);
    out.indices(cell.faces);
    out.integer(cell.zone);
  }
}
Mesh read_mesh(Reader &in) {
  Mesh mesh;
  mesh.dimension = static_cast<int>(in.count(3));
  Index points = in.count(), faces = in.count(), cells = in.count();
  if (mesh.dimension < 2 || !points || !faces || !cells)
    throw Error("invalid AMR root mesh dimensions");
  if (points > (in.data.size() - in.position) / 72)
    throw Error("truncated AMR root points");
  mesh.points.resize(points);
  mesh.faces.resize(faces);
  mesh.cells.resize(cells);
  for (auto &point : mesh.points) {
    point.reference = in.vector();
    point.current = in.vector();
    point.velocity = in.vector();
  }
  for (auto &face : mesh.faces) {
    face.vertices = in.indices(points);
    face.owner = in.count(cells - 1);
    Index neighbor = in.count(cells);
    if (neighbor != cells) face.neighbor = neighbor;
    Index partner = in.count(faces);
    if (partner != faces) face.periodic_partner = partner;
    face.boundary = in.string();
  }
  for (auto &cell : mesh.cells) {
    cell.type = static_cast<CellType>(in.count(static_cast<Index>(CellType::polyhedron)));
    cell.vertices = in.indices(points);
    cell.faces = in.indices(faces);
    cell.zone = in.count();
  }
  mesh.rebuild_geometry();
  mesh.validate();
  return mesh;
}
} // namespace

std::vector<std::uint8_t> AmrSnapshot::encode() const {
  if (root_ids.size() != paths.size())
    throw Error("AMR snapshot leaf count mismatch");
  Writer out;
  out.data.insert(out.data.end(), {'F', 'A', 'M', 'R', '1'});
  write_mesh(out, roots);
  out.integer(root_ids.size());
  for (Index leaf = 0; leaf < root_ids.size(); ++leaf) {
    out.integer(root_ids[leaf]);
    out.indices(paths[leaf]);
  }
  return std::move(out.data);
}

AmrSnapshot AmrSnapshot::decode(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 5 || !std::equal(bytes.begin(), bytes.begin() + 5, "FAMR1"))
    throw Error("invalid AMR snapshot format");
  Reader in{bytes.subspan(5)};
  AmrSnapshot result;
  result.roots = read_mesh(in);
  Index leaves = in.count();
  if (!leaves) throw Error("empty AMR snapshot");
  if (leaves > (in.data.size() - in.position) / 16)
    throw Error("truncated AMR leaves");
  result.root_ids.reserve(leaves);
  result.paths.reserve(leaves);
  for (Index leaf = 0; leaf < leaves; ++leaf) {
    result.root_ids.push_back(in.count(result.roots.cells.size() - 1));
    result.paths.push_back(in.indices(32));
  }
  if (in.position != in.data.size()) throw Error("trailing AMR snapshot data");
  return result;
}

AmrSnapshot CartesianAmr::snapshot() const {
  AmrSnapshot result;
  result.roots = roots_;
  for (const auto &leaf : leaves_) {
    result.root_ids.push_back(leaf.root);
    result.paths.push_back(leaf.path);
  }
  return result;
}

CartesianAmr CartesianAmr::restore(const Mesh &current, AmrSnapshot snapshot, Indicator mark,
                                   Index maximum_level) {
  current.validate();
  CartesianAmr result(snapshot.roots, std::move(mark), maximum_level);
  if (snapshot.root_ids.size() != snapshot.paths.size() ||
      snapshot.root_ids.size() != current.cells.size())
    throw Error("AMR checkpoint leaf count mismatch");
  result.leaves_.clear();
  for (Index leaf = 0; leaf < snapshot.root_ids.size(); ++leaf) {
    if (snapshot.root_ids[leaf] >= result.roots_.cells.size() ||
        snapshot.paths[leaf].size() > maximum_level ||
        !std::ranges::all_of(snapshot.paths[leaf], [&](Index child) {
          return child < (Index{1} << current.dimension);
        }))
      throw Error("invalid AMR checkpoint leaf path");
    result.leaves_.push_back({snapshot.root_ids[leaf], std::move(snapshot.paths[leaf])});
  }
  Mesh rebuilt = result.rebuild(result.leaves_);
  if (rebuilt.dimension != current.dimension || rebuilt.cells.size() != current.cells.size() ||
      rebuilt.faces.size() != current.faces.size())
    throw Error("AMR checkpoint mesh mismatch");
  for (Index cell = 0; cell < current.cells.size(); ++cell)
    if (rebuilt.cells[cell].type != current.cells[cell].type ||
        norm(rebuilt.cells[cell].center - current.cells[cell].center) > 1e-12 ||
        std::abs(rebuilt.cells[cell].volume - current.cells[cell].volume) > 1e-12 ||
        rebuilt.cells[cell].zone != current.cells[cell].zone)
      throw Error("AMR checkpoint cell mismatch");
  for (Index face = 0; face < current.faces.size(); ++face)
    if (rebuilt.faces[face].owner != current.faces[face].owner ||
        rebuilt.faces[face].neighbor != current.faces[face].neighbor ||
        rebuilt.faces[face].periodic_partner != current.faces[face].periodic_partner ||
        norm(rebuilt.faces[face].normal - current.faces[face].normal) > 1e-12 ||
        std::abs(rebuilt.faces[face].area - current.faces[face].area) > 1e-12 ||
        norm(rebuilt.faces[face].center - current.faces[face].center) > 1e-12 ||
        rebuilt.faces[face].boundary != current.faces[face].boundary ||
        rebuilt.faces[face].vertices.size() != current.faces[face].vertices.size())
      throw Error("AMR checkpoint face mismatch");
  return result;
}
} // namespace flotelle
