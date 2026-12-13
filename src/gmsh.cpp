// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/geometry.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace flotelle {
static std::vector<std::vector<Index>> local_faces(CellType type, const std::vector<Index> &v) {
  switch (type) {
  case CellType::triangle:
    return {{v[0], v[1]}, {v[1], v[2]}, {v[2], v[0]}};
  case CellType::quadrilateral:
    return {{v[0], v[1]}, {v[1], v[2]}, {v[2], v[3]}, {v[3], v[0]}};
  case CellType::tetrahedron:
    return {{v[0], v[2], v[1]}, {v[0], v[1], v[3]}, {v[1], v[2], v[3]}, {v[2], v[0], v[3]}};
  case CellType::hexahedron:
    return {{v[0], v[3], v[2], v[1]}, {v[4], v[5], v[6], v[7]}, {v[0], v[1], v[5], v[4]},
            {v[1], v[2], v[6], v[5]}, {v[2], v[3], v[7], v[6]}, {v[3], v[0], v[4], v[7]}};
  case CellType::prism:
    return {{v[0], v[2], v[1]},
            {v[3], v[4], v[5]},
            {v[0], v[1], v[4], v[3]},
            {v[1], v[2], v[5], v[4]},
            {v[2], v[0], v[3], v[5]}};
  case CellType::pyramid:
    return {{v[0], v[3], v[2], v[1]},
            {v[0], v[1], v[4]},
            {v[1], v[2], v[4]},
            {v[2], v[3], v[4]},
            {v[3], v[0], v[4]}};
  default:
    throw Error("polyhedron requires explicit face topology");
  }
}
static std::vector<Index> key(std::vector<Index> vertices) {
  std::sort(vertices.begin(), vertices.end());
  return vertices;
}
Mesh Mesh::from_gmsh(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw Error("cannot open Gmsh file: " + path);
  Mesh mesh;
  std::map<Index, Index> node_ids;
  struct Element {
    int type;
    Index physical;
    std::vector<Index> vertices;
  };
  std::vector<Element> elements;
  std::map<Index, std::string> physical_names;
  std::string token;
  while (in >> token) {
    if (token == "$MeshFormat") {
      double version;
      int binary, size;
      in >> version >> binary >> size;
      if (version < 2 || version >= 3 || binary != 0)
        throw Error("only ASCII Gmsh 2.x is supported");
    } else if (token == "$PhysicalNames") {
      Index count;
      in >> count;
      for (Index k = 0; k < count; ++k) {
        int dimension;
        Index tag;
        std::string name;
        in >> dimension >> tag >> std::quoted(name);
        if (name.size() >= 2 && name.front() == '"' && name.back() == '"')
          name = name.substr(1, name.size() - 2);
        physical_names[tag] = name;
      }
    } else if (token == "$Nodes") {
      Index count;
      in >> count;
      mesh.points.reserve(count);
      for (Index k = 0; k < count; ++k) {
        Index id;
        Vec3 p;
        in >> id >> p[0] >> p[1] >> p[2];
        node_ids[id] = mesh.points.size();
        mesh.points.push_back({p, p, {}});
      }
    } else if (token == "$Elements") {
      Index count;
      in >> count;
      std::string line;
      std::getline(in, line);
      for (Index k = 0; k < count; ++k) {
        std::getline(in, line);
        std::istringstream row(line);
        Index id, tags;
        int type;
        row >> id >> type >> tags;
        Index physical = 0;
        for (Index j = 0; j < tags; ++j) {
          Index tag;
          row >> tag;
          if (j == 0)
            physical = tag;
        }
        Element e{type, physical, {}};
        Index vertex;
        while (row >> vertex) {
          auto it = node_ids.find(vertex);
          if (it == node_ids.end())
            throw Error("Gmsh element references unknown node");
          e.vertices.push_back(it->second);
        }
        elements.push_back(std::move(e));
      }
    }
  }
  if (mesh.points.empty() || elements.empty())
    throw Error("empty Gmsh mesh");
  bool has_volume_elements = false;
  for (auto &e : elements)
    if (e.type == 4 || e.type == 5 || e.type == 6 || e.type == 7 || e.type == 11)
      has_volume_elements = true;
  mesh.dimension = has_volume_elements ? 3 : 2;
  std::map<std::vector<Index>, std::string> boundary_names;
  for (auto &e : elements) {
    bool boundary =
        mesh.dimension == 2 ? (e.type == 1 || e.type == 8) : (e.type == 2 || e.type == 3 || e.type == 9);
    if (boundary) {
      auto name = physical_names.find(e.physical);
      auto corners = e.vertices;
      if (e.type == 8 || e.type == 9)
        corners.resize(static_cast<Index>(mesh.dimension));
      boundary_names[key(corners)] = name == physical_names.end() ? std::to_string(e.physical) : name->second;
    }
  }
  std::map<std::vector<Index>, Index> face_ids;
  for (auto &e : elements) {
    CellType type;
    Index count = 0;
    if (mesh.dimension == 2) {
      if (e.type == 2 || e.type == 9) {
        type = CellType::triangle;
        count = e.type == 9 ? 6 : 3;
      } else if (e.type == 3) {
        type = CellType::quadrilateral;
        count = 4;
      } else
        continue;
    } else {
      if (e.type == 4 || e.type == 11) {
        type = CellType::tetrahedron;
        count = 4;
      } else if (e.type == 5) {
        type = CellType::hexahedron;
        count = 8;
      } else if (e.type == 6) {
        type = CellType::prism;
        count = 6;
      } else if (e.type == 7) {
        type = CellType::pyramid;
        count = 5;
      } else
        continue;
    }
    if (e.type == 11)
      count = 10;
    if (e.vertices.size() != count)
      throw Error("unsupported high-order Gmsh element");
    if (e.type == 11)
      std::swap(e.vertices[8], e.vertices[9]);
    Index cell_id = mesh.cells.size();
    Cell cell;
    cell.type = type;
    cell.vertices = e.vertices;
    cell.zone = e.physical;
    cell.volume = 1;
    mesh.cells.push_back(std::move(cell));
    for (auto face_vertices : local_faces(type, e.vertices)) {
      auto sorted = key(face_vertices);
      auto it = face_ids.find(sorted);
      if (it == face_ids.end()) {
        Index id = mesh.faces.size();
        face_ids.emplace(sorted, id);
        mesh.faces.push_back({std::move(face_vertices), cell_id, {}, {}, {}, 0, "", {}});
        mesh.cells.back().faces.push_back(id);
      } else {
        auto &f = mesh.faces[it->second];
        if (f.neighbor)
          throw Error("nonmanifold Gmsh face");
        f.neighbor = cell_id;
        mesh.cells.back().faces.push_back(it->second);
      }
    }
  }
  for (auto &f : mesh.faces)
    if (!f.neighbor) {
      auto it = boundary_names.find(key(f.vertices));
      f.boundary = it == boundary_names.end() ? "unmarked" : it->second;
    }
  mesh.rebuild_geometry();
  mesh.validate();
  return mesh;
}
void Mesh::write_gmsh(const std::string &path) const {
  validate();
  std::map<std::string, Index> tags;
  Index boundaries = 0;
  for (auto &f : faces)
    if (!f.neighbor) {
      tags.emplace(f.boundary, tags.size() + 1);
      ++boundaries;
    }
  for (auto &c : cells)
    if (c.type != (dimension == 2 ? CellType::triangle : CellType::tetrahedron))
      throw Error("Gmsh writer requires simplices");
  std::ofstream out(path);
  out << std::setprecision(17) << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n"
      << tags.size() << '\n';
  for (auto &[name, id] : tags)
    out << dimension - 1 << ' ' << id << ' ' << std::quoted(name) << '\n';
  out << "$EndPhysicalNames\n$Nodes\n" << points.size() << '\n';
  Index id = 0;
  for (auto &p : points)
    out << ++id << ' ' << p.current[0] << ' ' << p.current[1] << ' ' << p.current[2] << '\n';
  out << "$EndNodes\n$Elements\n" << cells.size() + boundaries << '\n';
  id = 0;
  auto emit = [&](int type, Index tag, std::vector<Index> nodes) {
    if (type == 11)
      std::swap(nodes[8], nodes[9]);
    out << ++id << ' ' << type << " 2 " << tag << " 1";
    for (auto v : nodes)
      out << ' ' << v + 1;
    out << '\n';
  };
  for (auto &f : faces)
    if (!f.neighbor) {
      bool p2 = cells[f.owner].quadratic();
      emit(dimension == 2 ? (p2 ? 8 : 1) : (p2 ? 9 : 2), tags.at(f.boundary), face_nodes(*this, f, f.owner));
    }
  for (auto &c : cells)
    emit(dimension == 2 ? (c.quadratic() ? 9 : 2) : (c.quadratic() ? 11 : 4), c.zone, c.vertices);
  out << "$EndElements\n";
  if (!out)
    throw Error("cannot write Gmsh mesh");
}
} // namespace flotelle
