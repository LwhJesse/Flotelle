// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace flotelle {
enum class CellType { triangle, quadrilateral, tetrahedron, hexahedron, prism, pyramid, polyhedron };
struct Point {
  Vec3 reference{}, current{}, velocity{};
};
struct Edge {
  std::array<Index, 2> vertices{};
  Vec3 center{};
  double length = 0;
  std::vector<Index> faces;
};
struct Face {
  std::vector<Index> vertices;
  Index owner = 0;
  std::optional<Index> neighbor;
  Vec3 center{}, normal{}; // Unit normal points out of owner.
  double area = 0;
  std::string boundary;
  std::optional<Index> periodic_partner;
};
struct Cell {
  CellType type = CellType::polyhedron;
  std::vector<Index> vertices, faces;
  Vec3 center{};
  double volume = 0;
  Index zone = 0;
  bool quadratic() const {
    return (type == CellType::triangle && vertices.size() == 6) ||
           (type == CellType::tetrahedron && vertices.size() == 10);
  }
};
struct Mesh;
// Integrated nodal area vectors, averaged in time about the current midpoint for linear motion.
std::vector<Vec3> face_area_weights(const Mesh &, const Face &, double interval = 0);
double mesh_flux(const Mesh &, const Face &, double interval = 0);
class MeshRevision {
  std::shared_ptr<const int> stamp_ = std::make_shared<int>();
public:
  MeshRevision() = default;
  MeshRevision(const MeshRevision &) : MeshRevision() {}
  MeshRevision &operator=(const MeshRevision &) { renew(); return *this; }
  MeshRevision(MeshRevision &&) noexcept = default;
  MeshRevision &operator=(MeshRevision &&) noexcept = default;
  void renew() { stamp_ = std::make_shared<int>(); }
  struct Token {
    std::weak_ptr<const int> stamp;
    bool stale() const { return stamp.expired(); }
    void check() const { if (stale()) throw Error("stale mesh dependency"); }
  };
  Token token() const { return {stamp_}; }
};
struct Mesh {
  int dimension = 2;
  std::vector<Point> points;
  std::vector<Edge> edges;
  std::vector<Face> faces;
  std::vector<Cell> cells;
  std::vector<std::vector<Index>> neighbors;
  std::uint64_t geometry_revision = 0;
  std::optional<Index> available_ghost_layers; // Unset on complete meshes.
  // Partition builders put owned cells first. Ghost stencils can be incomplete.
  std::optional<Index> owned_prefix;
  Index owned_cell_count() const { return owned_prefix.value_or(cells.size()); }
  void require_ghost_layers(Index layers) const {
    if (available_ghost_layers && *available_ghost_layers < layers)
      throw Error("insufficient ghost layers: need " + std::to_string(layers));
  }
  MeshRevision::Token geometry_token() const { return geometry_.token(); }
  MeshRevision::Token topology_token() const { return topology_.token(); }
  // Geometry-derived, cell-centered scalar data. Values are tied to the
  // current geometry revision. A serial mesh may attach a lazy generator so
  // moving geometry refreshes on demand; partitioned meshes carry concrete
  // values and fail clearly if geometry changes without a distributed refresh.
  bool has_cell_metric(std::string_view name) const;
  std::span<const double> cell_metric(std::string_view name) const;
  std::vector<std::string> cell_metric_names() const;
  void set_cell_metric(std::string name, Vector values,
                       std::function<Vector(const Mesh &)> generator = {});
  void validate() const;
  void rebuild_geometry();
  void rebuild_adjacency();
  void pair_periodic(const std::string &first, const std::string &second, Vec3 translation,
                     double tolerance = 1e-10);
  static Mesh cartesian(Index nx, Index ny, Index nz = 1, Vec3 lower = {0, 0, 0}, Vec3 upper = {1, 1, 1},
                        int dimension = 0);
  static Mesh cartesian_3d(Index nx, Index ny, Index nz, Vec3 lower = {0, 0, 0}, Vec3 upper = {1, 1, 1}) {
    return cartesian(nx, ny, nz, lower, upper, 3);
  }
  void write_gmsh(const std::string &path) const;
  static Mesh from_gmsh(const std::string &path);
#ifdef FLOTELLE_USE_CGNS
  static Mesh from_cgns(const std::string &path);
  void write_cgns(const std::string &path) const;
#endif
  // Each cell is given by outward or inward polygon vertex loops. Shared faces
  // are identified by their vertex sets; loops must describe closed polyhedra.
  static Mesh from_polyhedra(std::vector<Vec3> vertices,
                             std::vector<std::vector<std::vector<Index>>> cell_faces);
private:
  struct CellMetric {
    mutable std::uint64_t revision = 0;
    mutable Vector values;
    std::function<Vector(const Mesh &)> generator;
  };
  mutable std::unordered_map<std::string, CellMetric> cell_metrics_;
  MeshRevision topology_, geometry_;
  std::uint64_t connectivity_ = 0;
  void revise();
  void compute_adjacency();
};
struct MeshMotion {
  virtual ~MeshMotion() = default;
  virtual void move(Mesh &, double) = 0;
};
template <class Scalar> class Field;
struct MeshAdaptation {
  virtual ~MeshAdaptation() = default;
  virtual void adapt(Mesh &, std::span<Field<double> *const> fields = {}) = 0;
};
enum class OversetRole { active, fringe, hole };
struct OversetConnectivity {
  virtual ~OversetConnectivity() = default;
  virtual void update(Mesh &) = 0;
  virtual std::span<const OversetRole> roles(Index grid) const = 0;
  virtual void synchronize(std::span<double> state, Index components) const = 0;
};
struct MeshPartition {
  std::vector<Index> owner_rank;
  std::vector<Index> ghosts;
};
} // namespace flotelle
