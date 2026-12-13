// SPDX-License-Identifier: MIT
#include "archive_data.h"
#include <algorithm>
#include <cgnslib.h>
#include <flotelle/geometry.h>
#include <map>

namespace flotelle {
namespace {
void check(int code) {
  if (code != CG_OK)
    throw Error(std::string("CGNS: ") + cg_get_error());
}
struct File {
  int id = 0;
  File(const std::string &path, int mode) { check(cg_open(path.c_str(), mode, &id)); }
  ~File() { if (id) cg_close(id); }
  void finish() {
    int code = cg_close(id);
    id = 0;
    check(code);
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
};
using ElementType = CGNS_ENUMT(ElementType_t);
ElementType element_type(CellType type) {
  switch (type) {
  case CellType::triangle: return CGNS_ENUMV(TRI_3);
  case CellType::quadrilateral: return CGNS_ENUMV(QUAD_4);
  case CellType::tetrahedron: return CGNS_ENUMV(TETRA_4);
  case CellType::hexahedron: return CGNS_ENUMV(HEXA_8);
  case CellType::prism: return CGNS_ENUMV(PENTA_6);
  case CellType::pyramid: return CGNS_ENUMV(PYRA_5);
  default:
    throw Error("CGNS export supports standard cells only");
  }
}
std::pair<CellType, Index> cell_type(ElementType type, int dimension) {
  if (dimension == 2) {
    if (type == CGNS_ENUMV(TRI_6))
      return {CellType::triangle, 6};
    if (type == CGNS_ENUMV(TRI_3)) return {CellType::triangle, 3};
    if (type == CGNS_ENUMV(QUAD_4)) return {CellType::quadrilateral, 4};
  } else {
    if (type == CGNS_ENUMV(TETRA_10))
      return {CellType::tetrahedron, 10};
    if (type == CGNS_ENUMV(TETRA_4)) return {CellType::tetrahedron, 4};
    if (type == CGNS_ENUMV(HEXA_8)) return {CellType::hexahedron, 8};
    if (type == CGNS_ENUMV(PENTA_6)) return {CellType::prism, 6};
    if (type == CGNS_ENUMV(PYRA_5)) return {CellType::pyramid, 5};
  }
  throw Error("unsupported CGNS cell type");
}
std::vector<std::vector<Index>> cell_faces(CellType type, const std::vector<Index> &v) {
  switch (type) {
  case CellType::triangle: return {{v[0],v[1]},{v[1],v[2]},{v[2],v[0]}};
  case CellType::quadrilateral: return {{v[0],v[1]},{v[1],v[2]},{v[2],v[3]},{v[3],v[0]}};
  case CellType::tetrahedron: return {{v[0],v[2],v[1]},{v[0],v[1],v[3]},
                                      {v[1],v[2],v[3]},{v[2],v[0],v[3]}};
  case CellType::hexahedron: return {{v[0],v[3],v[2],v[1]},{v[4],v[5],v[6],v[7]},
                                     {v[0],v[1],v[5],v[4]},{v[1],v[2],v[6],v[5]},
                                     {v[2],v[3],v[7],v[6]},{v[3],v[0],v[4],v[7]}};
  case CellType::prism: return {{v[0],v[2],v[1]},{v[3],v[4],v[5]},
                                {v[0],v[1],v[4],v[3]},{v[1],v[2],v[5],v[4]},
                                {v[2],v[0],v[3],v[5]}};
  case CellType::pyramid: return {{v[0],v[3],v[2],v[1]},{v[0],v[1],v[4]},
                                  {v[1],v[2],v[4]},{v[2],v[3],v[4]},
                                  {v[3],v[0],v[4]}};
  default: throw Error("unsupported CGNS topology");
  }
}
std::vector<Index> sorted(std::vector<Index> v) {
  std::sort(v.begin(), v.end());
  return v;
}
struct Element {
  ElementType type;
  std::vector<Index> vertices;
  cgsize_t id;
  std::string section;
};
} // namespace

void Mesh::write_cgns(const std::string &path) const {
  validate();
  File file(path, CG_MODE_WRITE);
  int base = 0, zone = 0, coordinate = 0, section = 0;
  check(cg_base_write(file.id, "Flotelle", dimension, dimension, &base));
  cgsize_t size[3] = {static_cast<cgsize_t>(points.size()), static_cast<cgsize_t>(cells.size()), 0};
  check(cg_zone_write(file.id, base, "Mesh", size, CGNS_ENUMV(Unstructured), &zone));
  for (int axis = 0; axis < dimension; ++axis) {
    std::vector<double> values;
    values.reserve(points.size());
    for (const auto &point : points)
      values.push_back(point.current[static_cast<Index>(axis)]);
    const char *name = axis == 0 ? "CoordinateX" : axis == 1 ? "CoordinateY" : "CoordinateZ";
    check(cg_coord_write(file.id, base, zone, CGNS_ENUMV(RealDouble), name, values.data(), &coordinate));
  }
  std::vector<cgsize_t> connectivity;
  std::vector<cgsize_t> offsets{0};
  for (const auto &cell : cells) {
    auto type = cell.quadratic() ? (dimension == 2 ? CGNS_ENUMV(TRI_6) : CGNS_ENUMV(TETRA_10))
                                 : element_type(cell.type);
    int count = 0;
    check(cg_npe(type, &count));
    if (cell.vertices.size() != static_cast<Index>(count))
      throw Error("invalid CGNS cell vertex count");
    connectivity.push_back(static_cast<cgsize_t>(type));
    for (Index vertex : cell.vertices)
      connectivity.push_back(static_cast<cgsize_t>(vertex + 1));
    offsets.push_back(static_cast<cgsize_t>(connectivity.size()));
  }
  check(cg_poly_section_write(file.id, base, zone, "Volume", CGNS_ENUMV(MIXED), 1,
                              static_cast<cgsize_t>(cells.size()), 0, connectivity.data(),
                              offsets.data(), &section));
  std::map<std::string, std::vector<const Face *>> boundaries;
  for (const auto &face : faces)
    if (!face.neighbor)
      boundaries[face.boundary.empty() ? "unmarked" : face.boundary].push_back(&face);
  cgsize_t first = static_cast<cgsize_t>(cells.size()) + 1;
  for (const auto &[name, group] : boundaries) {
    if (name.size() > 32)
      throw Error("CGNS boundary name exceeds 32 characters");
    connectivity.clear();
    offsets = {0};
    for (const Face *face : group) {
      auto nodes = face_nodes(*this, *face, face->owner);
      ElementType type = cells[face->owner].quadratic()
                             ? (dimension == 2 ? CGNS_ENUMV(BAR_3) : CGNS_ENUMV(TRI_6))
                         : dimension == 2             ? CGNS_ENUMV(BAR_2)
                         : face->vertices.size() == 3 ? CGNS_ENUMV(TRI_3)
                                                      : CGNS_ENUMV(QUAD_4);
      int count = 0;
      check(cg_npe(type, &count));
      if (nodes.size() != static_cast<Index>(count))
        throw Error("invalid CGNS boundary connectivity");
      connectivity.push_back(static_cast<cgsize_t>(type));
      for (Index vertex : nodes)
        connectivity.push_back(static_cast<cgsize_t>(vertex + 1));
      offsets.push_back(static_cast<cgsize_t>(connectivity.size()));
    }
    cgsize_t last = first + static_cast<cgsize_t>(group.size()) - 1;
    check(cg_poly_section_write(file.id, base, zone, name.c_str(), CGNS_ENUMV(MIXED),
                                first, last, 0, connectivity.data(), offsets.data(), &section));
    cgsize_t range[2] = {first, last};
    int bc = 0;
    check(cg_boco_write(file.id, base, zone, name.c_str(), CGNS_ENUMV(BCTypeUserDefined),
                        CGNS_ENUMV(ElementRange), 2, range, &bc));
    first = last + 1;
  }
  file.finish();
}

Mesh Mesh::from_cgns(const std::string &path) {
  File file(path, CG_MODE_READ);
  int bases = 0, zones = 0;
  check(cg_nbases(file.id, &bases));
  if (bases != 1) throw Error("CGNS import requires one base");
  char name[256]{};
  int dimension = 0, physical = 0;
  check(cg_base_read(file.id, 1, name, &dimension, &physical));
  if ((dimension != 2 && dimension != 3) || physical != dimension)
    throw Error("CGNS import requires a 2D or 3D Cartesian base");
  check(cg_nzones(file.id, 1, &zones));
  if (zones != 1) throw Error("CGNS import requires one zone");
  CGNS_ENUMT(ZoneType_t) zone_type;
  check(cg_zone_type(file.id, 1, 1, &zone_type));
  if (zone_type != CGNS_ENUMV(Unstructured)) throw Error("CGNS import requires an unstructured zone");
  cgsize_t size[3]{};
  check(cg_zone_read(file.id, 1, 1, name, size));
  if (size[0] < 1 || size[1] < 1) throw Error("empty CGNS zone");
  Mesh mesh;
  mesh.dimension = dimension;
  mesh.points.resize(static_cast<Index>(size[0]));
  cgsize_t first = 1, last = size[0];
  for (int axis = 0; axis < dimension; ++axis) {
    std::vector<double> values(mesh.points.size());
    const char *coordinate = axis == 0 ? "CoordinateX" : axis == 1 ? "CoordinateY" : "CoordinateZ";
    check(cg_coord_read(file.id, 1, 1, coordinate, CGNS_ENUMV(RealDouble), &first, &last, values.data()));
    for (Index i = 0; i < mesh.points.size(); ++i)
      mesh.points[i].reference[static_cast<Index>(axis)] =
          mesh.points[i].current[static_cast<Index>(axis)] = values[i];
  }
  std::vector<Element> volume, boundary;
  int sections = 0;
  check(cg_nsections(file.id, 1, 1, &sections));
  for (int s = 1; s <= sections; ++s) {
    ElementType section_type;
    cgsize_t start = 0, end = 0, data_size = 0;
    int nbndry = 0, parent = 0;
    check(cg_section_read(file.id, 1, 1, s, name, &section_type, &start, &end, &nbndry, &parent));
    check(cg_ElementDataSize(file.id, 1, 1, s, &data_size));
    std::vector<cgsize_t> data(static_cast<Index>(data_size));
    if (section_type == CGNS_ENUMV(MIXED)) {
      std::vector<cgsize_t> offsets(static_cast<Index>(end - start + 2));
      check(cg_poly_elements_read(file.id, 1, 1, s, data.data(), offsets.data(), nullptr));
    } else {
      check(cg_elements_read(file.id, 1, 1, s, data.data(), nullptr));
    }
    Index offset = 0;
    for (cgsize_t id = start; id <= end; ++id) {
      ElementType type = section_type;
      if (type == CGNS_ENUMV(MIXED)) {
        if (offset >= data.size()) throw Error("truncated CGNS mixed section");
        type = static_cast<ElementType>(data[offset++]);
      }
      int count = 0;
      check(cg_npe(type, &count));
      if (count <= 0 || offset + static_cast<Index>(count) > data.size())
        throw Error("unsupported CGNS element or truncated connectivity");
      Element element{type, {}, id, name};
      for (int j = 0; j < count; ++j) {
        cgsize_t vertex = data[offset++];
        if (vertex < 1 || vertex > size[0]) throw Error("CGNS vertex out of range");
        element.vertices.push_back(static_cast<Index>(vertex - 1));
      }
      (id <= size[1] ? volume : boundary).push_back(std::move(element));
    }
    if (offset != data.size()) throw Error("CGNS section connectivity length mismatch");
  }
  std::sort(volume.begin(), volume.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
  if (volume.size() != static_cast<Index>(size[1])) throw Error("CGNS volume element count mismatch");
  std::map<std::vector<Index>, Index> face_ids;
  for (Index i = 0; i < volume.size(); ++i) {
    if (volume[i].id != static_cast<cgsize_t>(i + 1)) throw Error("CGNS volume element numbering gap");
    auto [type, count] = cell_type(volume[i].type, dimension);
    if (volume[i].vertices.size() != count) throw Error("CGNS cell vertex count mismatch");
    mesh.cells.push_back({type, volume[i].vertices, {}, {}, 0, 0});
    for (auto vertices : cell_faces(type, volume[i].vertices)) {
      auto key = sorted(vertices);
      auto [it, inserted] = face_ids.emplace(key, mesh.faces.size());
      if (inserted) {
        mesh.cells.back().faces.push_back(mesh.faces.size());
        mesh.faces.push_back({std::move(vertices), i, {}, {}, {}, 0, "", {}});
      } else {
        auto &face = mesh.faces[it->second];
        if (face.neighbor) throw Error("nonmanifold CGNS face");
        face.neighbor = i;
        mesh.cells.back().faces.push_back(it->second);
      }
    }
  }
  std::map<cgsize_t, std::string> bc_names;
  int count = 0;
  check(cg_nbocos(file.id, 1, 1, &count));
  for (int bc = 1; bc <= count; ++bc) {
    CGNS_ENUMT(BCType_t) bc_type;
    CGNS_ENUMT(PointSetType_t) point_type;
    CGNS_ENUMT(DataType_t) normal_type;
    cgsize_t points = 0, normal_size = 0;
    int normal_index[3]{}, datasets = 0;
    check(cg_boco_info(file.id, 1, 1, bc, name, &bc_type, &point_type, &points,
                       normal_index, &normal_size, &normal_type, &datasets));
    if (point_type != CGNS_ENUMV(ElementRange) || points != 2) continue;
    cgsize_t range[2]{};
    check(cg_boco_read(file.id, 1, 1, bc, range, nullptr));
    for (cgsize_t id = range[0]; id <= range[1]; ++id)
      bc_names[id] = name;
  }
  for (const auto &element : boundary) {
    auto corners = element.vertices;
    bool quadratic = element.type == (dimension == 2 ? CGNS_ENUMV(BAR_3) : CGNS_ENUMV(TRI_6));
    if (quadratic)
      corners.resize(Index(dimension));
    ElementType expected = quadratic                      ? element.type
                           : dimension == 2               ? CGNS_ENUMV(BAR_2)
                           : element.vertices.size() == 3 ? CGNS_ENUMV(TRI_3)
                                                          : CGNS_ENUMV(QUAD_4);
    if (element.type != expected) throw Error("unsupported CGNS boundary element");
    auto it = face_ids.find(sorted(corners));
    if (it == face_ids.end() || mesh.faces[it->second].neighbor)
      throw Error("CGNS boundary element does not match an exterior face");
    auto &face = mesh.faces[it->second];
    if (sorted(face_nodes(mesh, face, face.owner)) != sorted(element.vertices))
      throw Error("CGNS boundary nodes mismatch");
    if (!face.boundary.empty()) throw Error("duplicate CGNS boundary element");
    auto bc = bc_names.find(element.id);
    face.boundary = bc == bc_names.end() ? element.section : bc->second;
  }
  for (auto &face : mesh.faces)
    if (!face.neighbor && face.boundary.empty()) face.boundary = "unmarked";
  mesh.rebuild_geometry();
  mesh.validate();
  file.finish();
  return mesh;
}
namespace {
template <class T> constexpr auto array_type() {
  if constexpr (std::is_same_v<T, double>)
    return CGNS_ENUMV(RealDouble);
  if constexpr (sizeof(T) == 8)
    return CGNS_ENUMV(LongInteger);
  return CGNS_ENUMV(Character);
}
void zone_data(int id) { check(cg_goto(id, 1, "Zone_t", 1, "end")); }
} // namespace
void CgnsArchive::write(const std::string &path, const Checkpoint &cp) const {
  cp.mesh.write_cgns(path);
  File file(path, CG_MODE_MODIFY);
  zone_data(file.id);
  check(cg_user_data_write("FlotelleCheckpoint"));
  check(cg_goto(file.id, 1, "Zone_t", 1, "UserDefinedData_t", 1, "end"));
  archive::encode(cp, [&]<class T>(const std::string &name, const std::vector<T> &data) {
    if (data.empty())
      return;
    auto n = static_cast<cgsize_t>(data.size());
    check(cg_array_write(name.c_str(), array_type<T>(), 1, &n, data.data()));
  });
  file.finish();
}
Checkpoint CgnsArchive::read(const std::string &path) const {
  auto mesh = Mesh::from_cgns(path);
  File file(path, CG_MODE_READ);
  zone_data(file.id);
  int count = 0;
  check(cg_nuser_data(&count));
  char name[33]{};
  for (int i = 1; i <= count; ++i) {
    check(cg_user_data_read(i, name));
    if (std::string_view(name) != "FlotelleCheckpoint")
      continue;
    check(cg_goto(file.id, 1, "Zone_t", 1, "UserDefinedData_t", i, "end"));
    int arrays = 0;
    check(cg_narrays(&arrays));
    auto cp = archive::decode([&]<class T>(const std::string &key) {
      for (int k = 1; k <= arrays; ++k) {
        CGNS_ENUMT(DataType_t) type;
        int dim = 0;
        cgsize_t shape[12]{};
        check(cg_array_info(k, name, &type, &dim, shape));
        if (key != name)
          continue;
        if (dim != 1 || type != array_type<T>() || shape[0] < 1 || shape[0] > 100000000)
          throw Error("invalid CGNS checkpoint array");
        std::vector<T> data(static_cast<Index>(shape[0]));
        check(cg_array_read(k, data.data()));
        return data;
      }
      if (key == "state" || key == "previous_state")
        return std::vector<T>{};
      throw Error("missing CGNS checkpoint array");
    });
    if (cp.mesh.points.size() != mesh.points.size() || cp.mesh.cells.size() != mesh.cells.size() ||
        cp.mesh.dimension != mesh.dimension)
      throw Error("CGNS mesh size mismatch");
    for (Index j = 0; j < mesh.cells.size(); ++j)
      if (mesh.cells[j].vertices != cp.mesh.cells[j].vertices || mesh.cells[j].type != cp.mesh.cells[j].type)
        throw Error("CGNS topology mismatch");
    for (Index j = 0; j < mesh.points.size(); ++j)
      for (Index axis = 0; axis < Index(mesh.dimension); ++axis)
        if (mesh.points[j].current[axis] != cp.mesh.points[j].current[axis])
          throw Error("CGNS coordinate mismatch");
    return cp;
  }
  Checkpoint cp;
  cp.mesh = std::move(mesh);
  return cp;
}
} // namespace flotelle
