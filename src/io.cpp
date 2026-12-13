// SPDX-License-Identifier: MIT
#include <cstdint>
#include <filesystem>
#include <flotelle/io.h>
#include <flotelle/parallel.h>
#include "collective.h"
#include <fstream>
#include <iomanip>
#include <ostream>

namespace flotelle {
static std::string xml_escape(std::string_view value) {
  std::string escaped;
  for (char ch : value) {
    switch (ch) {
    case '&':
      escaped += "&amp;";
      break;
    case '<':
      escaped += "&lt;";
      break;
    case '>':
      escaped += "&gt;";
      break;
    case '"':
      escaped += "&quot;";
      break;
    case '\'':
      escaped += "&apos;";
      break;
    default:
      escaped += ch;
    }
  }
  return escaped;
}
static void write_vtu_mesh(std::ostream &out, const Mesh &mesh) {
  out << std::setprecision(17);
  out << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n";
  out << "<Piece NumberOfPoints=\"" << mesh.points.size() << "\" NumberOfCells=\"" << mesh.cells.size()
      << "\">\n";
  out << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  for (auto &p : mesh.points)
    out << p.current[0] << ' ' << p.current[1] << ' ' << p.current[2] << ' ';
  out << "\n</DataArray></Points>\n<Cells>\n<DataArray type=\"Int64\" Name=\"connectivity\" "
         "format=\"ascii\">\n";
  for (auto &c : mesh.cells)
    for (auto v : c.vertices)
      out << v << ' ';
  out << "\n</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
  Index offset = 0;
  bool has_polyhedra = false;
  for (auto &c : mesh.cells) {
    offset += c.vertices.size();
    out << offset << ' ';
  }
  out << "\n</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
  for (auto &c : mesh.cells) {
    int code = 0;
    switch (c.type) {
    case CellType::triangle:
      code = c.quadratic() ? 22 : 5;
      break;
    case CellType::quadrilateral:
      code = 9;
      break;
    case CellType::tetrahedron:
      code = c.quadratic() ? 24 : 10;
      break;
    case CellType::hexahedron:
      code = 12;
      break;
    case CellType::prism:
      code = 13;
      break;
    case CellType::pyramid:
      code = 14;
      break;
    case CellType::polyhedron:
      code = 42;
      has_polyhedra = true;
      break;
    }
    out << code << ' ';
  }
  if (has_polyhedra) {
    out << "\n</DataArray>\n<DataArray type=\"Int64\" Name=\"faces\" format=\"ascii\">\n";
    for (Index ci = 0; ci < mesh.cells.size(); ++ci)
      if (mesh.cells[ci].type == CellType::polyhedron) {
        const auto &cell = mesh.cells[ci];
        out << cell.faces.size() << ' ';
        for (Index fi : cell.faces) {
          const auto &face = mesh.faces.at(fi);
          out << face.vertices.size() << ' ';
          Vec3 a = mesh.points.at(face.vertices[0]).current;
          Vec3 b = mesh.points.at(face.vertices[1]).current;
          Vec3 c = mesh.points.at(face.vertices[2]).current;
          Vec3 outward = face.owner == ci ? face.normal : -1.0 * face.normal;
          if (dot(cross(b - a, c - a), outward) >= 0)
            for (Index v : face.vertices)
              out << v << ' ';
          else
            for (auto it = face.vertices.rbegin(); it != face.vertices.rend(); ++it)
              out << *it << ' ';
        }
      }
    out << "\n</DataArray>\n<DataArray type=\"Int64\" Name=\"faceoffsets\" format=\"ascii\">\n";
    Index face_offset = 0;
    for (const auto &cell : mesh.cells) {
      if (cell.type != CellType::polyhedron) {
        out << "-1 ";
        continue;
      }
      ++face_offset;
      for (Index fi : cell.faces)
        face_offset += 1 + mesh.faces.at(fi).vertices.size();
      out << face_offset << ' ';
    }
  }
  out << "\n</DataArray></Cells>\n";
}
static void write_vtu_footer(std::ostream &out) {
  out << "</Piece></UnstructuredGrid></VTKFile>\n";
  if (!out)
    throw Error("VTU write failed");
}
void write_vtu(const std::string &path, const Mesh &mesh, std::span<const double> state, Index components,
               const std::string &field_name) {
  if (components == 0 || state.size() != mesh.cells.size() * components)
    throw Error("VTU field size mismatch");
  std::ofstream out(path);
  if (!out)
    throw Error("cannot open VTU file: " + path);
  write_vtu_mesh(out, mesh);
  out << "<CellData Scalars=\"" << xml_escape(field_name) << "\"><DataArray type=\"Float64\" Name=\""
      << xml_escape(field_name) << "\" NumberOfComponents=\"" << components << "\" format=\"ascii\">\n";
  for (double v : state)
    out << v << ' ';
  out << "\n</DataArray></CellData>\n";
  write_vtu_footer(out);
}
static void write_field_array(std::ostream &out, const Field<double> &field, Index level) {
  out << "<DataArray type=\"Float64\" Name=\"" << xml_escape(field.name()) << "\" NumberOfComponents=\""
      << field.components() << "\" format=\"ascii\">\n";
  for (Index entity = 0; entity < field.entities(); ++entity)
    for (Index component = 0; component < field.components(); ++component)
      out << field.value(entity, component, level) << ' ';
  out << "\n</DataArray>\n";
}
void write_vtu(const std::string &path, const Mesh &mesh, const FieldRegistry &fields, Index time_level) {
  for (const auto &[name, pointer] : fields.all()) {
    const auto &field = *pointer;
    if (time_level >= field.time_levels())
      throw Error("VTU time level unavailable for field: " + name);
    Index expected = 0;
    switch (field.location()) {
    case Location::vertex:
      expected = mesh.points.size();
      break;
    case Location::edge:
      expected = mesh.edges.size();
      break;
    case Location::face:
      expected = mesh.faces.size();
      break;
    case Location::cell:
      expected = mesh.cells.size();
      break;
    case Location::quadrature:
    case Location::element_node:
      expected = field.entities();
      break;
    }
    if (field.entities() != expected)
      throw Error("VTU entity count mismatch for field: " + name);
  }
  std::ofstream out(path);
  if (!out)
    throw Error("cannot open VTU file: " + path);
  write_vtu_mesh(out, mesh);
  for (auto location : {Location::vertex, Location::cell, Location::edge}) {
    if (location == Location::edge) {
      out << "<FieldData>\n";
      for (const auto &[name, pointer] : fields.all())
        if (pointer->location() == Location::face || pointer->location() == Location::edge ||
            pointer->location() == Location::quadrature || pointer->location() == Location::element_node)
          write_field_array(out, *pointer, time_level);
      out << "</FieldData>\n";
      continue;
    }
    out << (location == Location::vertex ? "<PointData>\n" : "<CellData>\n");
    for (const auto &[name, pointer] : fields.all())
      if (pointer->location() == location)
        write_field_array(out, *pointer, time_level);
    out << (location == Location::vertex ? "</PointData>\n" : "</CellData>\n");
  }
  write_vtu_footer(out);
}
static void write_size(std::ostream &o, Index n) {
  std::uint64_t x = static_cast<std::uint64_t>(n);
  o.write(reinterpret_cast<const char *>(&x), sizeof x);
}
static Index read_size(std::istream &i) {
  std::uint64_t x = 0;
  i.read(reinterpret_cast<char *>(&x), sizeof x);
  if (!i || x > 100000000)
    throw Error("invalid checkpoint size");
  return static_cast<Index>(x);
}
template <class T> static void write_value(std::ostream &o, const T &value) {
  o.write(reinterpret_cast<const char *>(&value), sizeof value);
}
template <class T> static T read_value(std::istream &i) {
  T v{};
  i.read(reinterpret_cast<char *>(&v), sizeof v);
  if (!i)
    throw Error("truncated checkpoint");
  return v;
}
static void write_string(std::ostream &o, const std::string &s) {
  write_size(o, s.size());
  o.write(s.data(), static_cast<std::streamsize>(s.size()));
}
static std::string read_string(std::istream &i) {
  std::string s(read_size(i), '\0');
  i.read(s.data(), static_cast<std::streamsize>(s.size()));
  if (!i)
    throw Error("truncated checkpoint");
  return s;
}
static void write_indices(std::ostream &o, const std::vector<Index> &v) {
  write_size(o, v.size());
  for (auto x : v)
    write_size(o, x);
}
static std::vector<Index> read_indices(std::istream &i) {
  std::vector<Index> v(read_size(i));
  for (auto &x : v)
    x = read_size(i);
  return v;
}
static void write_vec(std::ostream &o, Vec3 v) {
  for (double x : v)
    write_value(o, x);
}
static Vec3 read_vec(std::istream &i) {
  return {read_value<double>(i), read_value<double>(i), read_value<double>(i)};
}
void NativeArchive::write(const std::string &path, const Checkpoint &c) const {
  c.mesh.validate();
  std::ofstream o(path, std::ios::binary);
  if (!o)
    throw Error("cannot open checkpoint");
  o.write("FLOTELLE5", 9);
  write_value(o, c.time);
  write_value(o, c.mesh.dimension);
  write_size(o, c.mesh.points.size());
  write_size(o, c.mesh.faces.size());
  write_size(o, c.mesh.cells.size());
  for (auto &p : c.mesh.points) {
    write_vec(o, p.reference);
    write_vec(o, p.current);
    write_vec(o, p.velocity);
  }
  for (auto &f : c.mesh.faces) {
    write_indices(o, f.vertices);
    write_size(o, f.owner);
    write_value(o, static_cast<std::uint8_t>(f.neighbor.has_value()));
    if (f.neighbor)
      write_size(o, *f.neighbor);
    write_vec(o, f.center);
    write_vec(o, f.normal);
    write_value(o, f.area);
    write_string(o, f.boundary);
    write_value(o, static_cast<std::uint8_t>(f.periodic_partner.has_value()));
    if (f.periodic_partner)
      write_size(o, *f.periodic_partner);
  }
  for (auto &cell : c.mesh.cells) {
    write_value(o, static_cast<int>(cell.type));
    write_indices(o, cell.vertices);
    write_indices(o, cell.faces);
    write_vec(o, cell.center);
    write_value(o, cell.volume);
    write_size(o, cell.zone);
  }
  write_size(o, c.state.size());
  for (double x : c.state)
    write_value(o, x);
  write_size(o, c.previous_state.size());
  for (double x : c.previous_state)
    write_value(o, x);
  write_value(o, c.previous_dt);
  write_size(o, c.steps);
  write_size(o, c.fields.size());
  for (const auto &[name, pointer] : c.fields.all()) {
    const auto &field = *pointer;
    write_string(o, name);
    write_value(o, static_cast<std::uint8_t>(field.location()));
    write_value(o, static_cast<std::uint8_t>(field.role()));
    write_value(o, static_cast<std::uint8_t>(field.layout()));
    write_size(o, field.entities());
    write_size(o, field.components());
    write_size(o, field.time_levels());
    for (Index level = 0; level < field.time_levels(); ++level)
      for (Index entity = 0; entity < field.entities(); ++entity)
        for (Index component = 0; component < field.components(); ++component)
          write_value(o, field.value(entity, component, level));
  }
  write_value(o, static_cast<std::uint8_t>(c.amr.has_value()));
  if (c.amr) {
    auto bytes = c.amr->encode();
    write_size(o, bytes.size());
    o.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  write_size(o, c.identity.size());
  for (const auto &[key, value] : c.identity) {
    write_string(o, key);
    write_string(o, value);
  }
  if (!o) throw Error("checkpoint write failed");
}
Checkpoint NativeArchive::read(const std::string &path) const {
  std::ifstream i(path, std::ios::binary);
  if (!i)
    throw Error("cannot open checkpoint");
  char magic[9];
  i.read(magic, 9);
  std::string_view version(magic, 9);
  if (!i || (version != "FLOTELLE2" && version != "FLOTELLE3" && version != "FLOTELLE4" && version != "FLOTELLE5"))
    throw Error("invalid checkpoint format");
  bool has_fields = version != "FLOTELLE2";
  Checkpoint c;
  c.time = read_value<double>(i);
  c.mesh.dimension = read_value<int>(i);
  Index np = read_size(i), nf = read_size(i), nc = read_size(i);
  c.mesh.points.resize(np);
  c.mesh.faces.resize(nf);
  c.mesh.cells.resize(nc);
  for (auto &p : c.mesh.points) {
    p.reference = read_vec(i);
    p.current = read_vec(i);
    p.velocity = read_vec(i);
  }
  for (auto &f : c.mesh.faces) {
    f.vertices = read_indices(i);
    f.owner = read_size(i);
    if (read_value<std::uint8_t>(i))
      f.neighbor = read_size(i);
    f.center = read_vec(i);
    f.normal = read_vec(i);
    f.area = read_value<double>(i);
    f.boundary = read_string(i);
    if (read_value<std::uint8_t>(i))
      f.periodic_partner = read_size(i);
  }
  for (auto &cell : c.mesh.cells) {
    cell.type = static_cast<CellType>(read_value<int>(i));
    cell.vertices = read_indices(i);
    cell.faces = read_indices(i);
    cell.center = read_vec(i);
    cell.volume = read_value<double>(i);
    cell.zone = read_size(i);
  }
  c.state.resize(read_size(i));
  for (auto &x : c.state)
    x = read_value<double>(i);
  c.previous_state.resize(read_size(i));
  for (auto &x : c.previous_state)
    x = read_value<double>(i);
  c.previous_dt = read_value<double>(i);
  c.steps = read_size(i);
  if (has_fields) {
    Index field_count = read_size(i);
    if (field_count > 100000)
      throw Error("invalid checkpoint field count");
    for (Index index = 0; index < field_count; ++index) {
      std::string name = read_string(i);
      auto location = read_value<std::uint8_t>(i);
      auto role = read_value<std::uint8_t>(i);
      auto layout = read_value<std::uint8_t>(i);
      Index entities = read_size(i), components = read_size(i), levels = read_size(i);
      if (name.empty() || location > static_cast<std::uint8_t>(Location::element_node) ||
          role > static_cast<std::uint8_t>(FieldRole::auxiliary) ||
          layout > static_cast<std::uint8_t>(DataLayout::soa) || components == 0 || levels == 0 ||
          components > 100000 || levels > 100000 || entities > 100000000 / components / levels)
        throw Error("invalid checkpoint field metadata");
      auto field =
          std::make_unique<Field<double>>(name, static_cast<Location>(location), static_cast<FieldRole>(role),
                                          entities, components, levels, static_cast<DataLayout>(layout));
      for (Index level = 0; level < levels; ++level)
        for (Index entity = 0; entity < entities; ++entity)
          for (Index component = 0; component < components; ++component)
            field->value(entity, component, level) = read_value<double>(i);
      field->touch();
      c.fields.add(std::move(field));
    }
  }
  if (version >= "FLOTELLE4") {
    auto present = read_value<std::uint8_t>(i);
    if (present > 1) throw Error("invalid AMR checkpoint flag");
    if (present) {
      std::vector<std::uint8_t> bytes(read_size(i));
      i.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      if (!i) throw Error("truncated AMR checkpoint");
      c.amr = AmrSnapshot::decode(bytes);
    }
  }
  if (version >= "FLOTELLE5") {
    for (Index remaining = read_size(i); remaining; --remaining) {
      auto key = read_string(i);
      if (!c.identity.emplace(key, read_string(i)).second) throw Error("duplicate restart identity key");
    }
  }
  c.mesh.rebuild_geometry();
  c.mesh.validate();
  return c;
}

void save_fields(const std::string &path, const FieldRegistry &fields) {
  std::ofstream out(path);
  if (!out)
    throw Error("cannot open field file: " + path);
  out << "FLOTELLE_FIELDS_1\n" << fields.size() << '\n' << std::setprecision(17);
  for (const auto &[name, pointer] : fields.all()) {
    const auto &field = *pointer;
    out << std::quoted(name) << ' ' << static_cast<int>(field.location()) << ' '
        << static_cast<int>(field.role()) << ' ' << static_cast<int>(field.layout()) << ' '
        << field.entities() << ' ' << field.components() << ' ' << field.time_levels() << '\n';
    for (Index level = 0; level < field.time_levels(); ++level) {
      for (Index entity = 0; entity < field.entities(); ++entity)
        for (Index component = 0; component < field.components(); ++component)
          out << field.value(entity, component, level) << ' ';
      out << '\n';
    }
  }
  if (!out)
    throw Error("field write failed");
}

FieldRegistry load_fields(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw Error("cannot open field file: " + path);
  std::string magic;
  Index count = 0;
  if (!(in >> magic >> count) || magic != "FLOTELLE_FIELDS_1" || count > 100000)
    throw Error("invalid field file header");
  FieldRegistry fields;
  for (Index i = 0; i < count; ++i) {
    std::string name;
    int location = -1, role = -1, layout = -1;
    Index entities = 0, components = 0, levels = 0;
    if (!(in >> std::quoted(name) >> location >> role >> layout >> entities >> components >> levels) ||
        name.empty() || location < 0 || location > static_cast<int>(Location::element_node) || role < 0 ||
        role > static_cast<int>(FieldRole::auxiliary) || layout < 0 ||
        layout > static_cast<int>(DataLayout::soa) || entities > 100000000 || components == 0 ||
        components > 100000 || levels == 0 || levels > 100000 || entities > 100000000 / components / levels)
      throw Error("invalid field metadata");
    auto field =
        std::make_unique<Field<double>>(name, static_cast<Location>(location), static_cast<FieldRole>(role),
                                        entities, components, levels, static_cast<DataLayout>(layout));
    for (Index level = 0; level < levels; ++level)
      for (Index entity = 0; entity < entities; ++entity)
        for (Index component = 0; component < components; ++component)
          if (!(in >> field->value(entity, component, level)))
            throw Error("truncated or invalid field data");
    field->touch();
    fields.add(std::move(field));
  }
  in >> std::ws;
  if (!in.eof())
    throw Error("trailing field file data");
  return fields;
}

static std::string rank_path(const std::string &prefix, Index rank, std::string_view extension) {
  return prefix + ".rank" + std::to_string(rank) + std::string(extension);
}
void write_parallel_vtu(const std::string &prefix, const DistributedMesh &partition,
                        std::span<const double> state, Index components, const Runtime &runtime,
                        const std::string &field_name) {
  if (components == 0 || state.size() != partition.local.cells.size() * components)
    throw Error("parallel VTU state size mismatch");
  Mesh owned = partition.local;
  owned.cells.resize(partition.owned_cells);
  write_vtu(rank_path(prefix, runtime.rank(), ".vtu"), owned, state.first(partition.owned_cells * components),
            components, field_name);
  runtime.barrier();
  if (runtime.rank() == 0) {
    std::ofstream out(prefix + ".pvtu");
    if (!out)
      throw Error("cannot open parallel VTU manifest");
    out << "<?xml version=\"1.0\"?>\n"
           "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
           "<PUnstructuredGrid GhostLevel=\"0\">\n"
           "<PPoints><PDataArray type=\"Float64\" NumberOfComponents=\"3\"/></PPoints>\n"
        << "<PCellData Scalars=\"" << xml_escape(field_name) << "\">"
        << "<PDataArray type=\"Float64\" Name=\"" << xml_escape(field_name) << "\" NumberOfComponents=\""
        << components << "\"/></PCellData>\n";
    for (Index rank = 0; rank < runtime.size(); ++rank)
      out << "<Piece Source=\""
          << xml_escape(std::filesystem::path(rank_path(prefix, rank, ".vtu")).filename().string())
          << "\"/>\n";
    out << "</PUnstructuredGrid></VTKFile>\n";
    if (!out)
      throw Error("parallel VTU manifest write failed");
  }
  runtime.barrier();
}
namespace {
auto partition_identity(const DistributedMesh &mesh, const Runtime &runtime) {
  std::string ids;
  for (auto id : mesh.global_cell_ids) ids += std::to_string(id) + " ";
  return std::map<std::string, std::string>{{"rank", std::to_string(runtime.rank())},
      {"ranks", std::to_string(runtime.size())}, {"owned", std::to_string(mesh.owned_cells)},
      {"components", std::to_string(mesh.halo.components)}, {"cells", std::move(ids)}};
}
void refresh_partition(const DistributedMesh &mesh, const Runtime &runtime, Checkpoint &cp) {
  collective(runtime, [&] {
    auto width = mesh.halo.components;
    if (mesh.halo.stale() || !width || mesh.local.cells.size() > Vector{}.max_size() / width ||
        cp.state.size() != mesh.local.cells.size() * width ||
        (!cp.previous_state.empty() && cp.previous_state.size() != cp.state.size()))
      throw Error("partition checkpoint state size or halo mismatch");
  });
  if (runtime.maximum(cp.previous_state.empty()) != 0 && runtime.maximum(!cp.previous_state.empty()) != 0)
    throw Error("partition checkpoint history mismatch");
  auto exchange = [&](const Runtime &halo) {
    halo.exchange(cp.state);
    if (!cp.previous_state.empty()) halo.exchange(cp.previous_state);
  };
#ifdef FLOTELLE_USE_MPI
  if (auto mpi = dynamic_cast<const MpiRuntime *>(&runtime))
    return exchange(MpiRuntime(mpi->communicator(), mesh.halo));
#endif
  exchange(runtime);
}
void partition_archive(const std::string &path, const DistributedMesh &mesh, const Runtime &runtime,
                       const auto &action) {
  std::string issue;
  try {
    auto suffix = std::filesystem::path(path).extension().string();
    action(rank_path(path.substr(0, path.size() - suffix.size()), runtime.rank(), suffix),
           mesh.local.cells.size() * mesh.halo.components);
  } catch (const std::exception &error) { issue = std::string("partition archive: ") + error.what(); }
    catch (...) { issue = "partition archive failed"; }
  if (runtime.maximum(!issue.empty()) != 0) throw Error(issue.empty() ? "remote partition archive failed" : issue);
}
}
void save_partition_checkpoint(const ModuleCatalog &catalog, const std::string &path,
    const DistributedMesh &mesh, const PartitionCheckpoint &data, const Runtime &runtime) {
  Checkpoint cp;
  cp.state = data.state;
  cp.previous_state = data.previous_state;
  refresh_partition(mesh, runtime, cp);
  partition_archive(path, mesh, runtime, [&](const auto &file, Index) {
    cp.mesh = mesh.local;
    cp.time = data.time;
    cp.previous_dt = data.previous_dt;
    cp.steps = data.steps;
    cp.identity = partition_identity(mesh, runtime);
    if (!data.cell_layout.empty()) cp.identity["cell_layout"] = data.cell_layout;
    for (const auto &[key, value] : data.identity) cp.identity["case." + key] = value;
    save_checkpoint(catalog, file, cp);
  });
}
PartitionCheckpoint load_partition_checkpoint(const ModuleCatalog &catalog, const std::string &path,
    const DistributedMesh &mesh, const Runtime &runtime) {
  Checkpoint cp;
  PartitionCheckpoint data;
  partition_archive(path, mesh, runtime, [&](const auto &file, Index size) {
    cp = load_checkpoint(catalog, file);
    if (auto node = cp.identity.extract("cell_layout")) data.cell_layout = std::move(node.mapped());
    std::erase_if(cp.identity, [&](const auto &item) {
      if (!item.first.starts_with("case.")) return false;
      data.identity.emplace(item.first.substr(5), item.second);
      return true;
    });
    if (cp.identity != partition_identity(mesh, runtime) || cp.state.size() != size)
      throw Error("partition checkpoint layout mismatch");
  });
  refresh_partition(mesh, runtime, cp);
  return {std::move(cp.state), std::move(cp.previous_state), cp.time, cp.previous_dt, cp.steps,
          std::move(data.identity), std::move(data.cell_layout)};
}
void save_partition_checkpoint(const std::string &prefix, const DistributedMesh &partition,
                               const PartitionCheckpoint &checkpoint, const Runtime &runtime) {
  Index components = partition.halo.components;
  if (!checkpoint.identity.empty() || !checkpoint.cell_layout.empty())
    throw Error("use a registered partition archive for case metadata");
  Index expected = partition.local.cells.size() * components;
  if (checkpoint.state.size() != expected ||
      (!checkpoint.previous_state.empty() && checkpoint.previous_state.size() != expected))
    throw Error("partition checkpoint state size mismatch");
  std::ofstream out(rank_path(prefix, runtime.rank(), ".pchk"), std::ios::binary);
  if (!out)
    throw Error("cannot open partition checkpoint");
  constexpr std::string_view magic = "FLOTELLE_PART1";
  out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  write_size(out, runtime.rank());
  write_size(out, runtime.size());
  write_size(out, components);
  write_size(out, partition.owned_cells);
  write_value(out, checkpoint.time);
  write_value(out, checkpoint.previous_dt);
  write_size(out, checkpoint.steps);
  write_value(out, static_cast<std::uint8_t>(!checkpoint.previous_state.empty()));
  for (Index c = 0; c < partition.owned_cells; ++c)
    write_size(out, partition.global_cell_ids[c]);
  for (Index c = 0; c < partition.owned_cells * components; ++c)
    write_value(out, checkpoint.state[c]);
  if (!checkpoint.previous_state.empty())
    for (Index c = 0; c < partition.owned_cells * components; ++c)
      write_value(out, checkpoint.previous_state[c]);
  if (!out)
    throw Error("partition checkpoint write failed");
  out.close();
  runtime.barrier();
  if (runtime.rank() == 0) {
    std::ofstream manifest(prefix + ".manifest");
    manifest << "FLOTELLE_PART1 " << runtime.size() << ' ' << components << '\n';
    if (!manifest)
      throw Error("partition checkpoint manifest write failed");
  }
  runtime.barrier();
}
PartitionCheckpoint load_partition_checkpoint(const std::string &prefix, const DistributedMesh &partition,
                                              const Runtime &runtime) {
  std::ifstream manifest(prefix + ".manifest");
  std::string magic;
  Index ranks = 0, components = 0;
  if (!(manifest >> magic >> ranks >> components) || magic != "FLOTELLE_PART1" || ranks != runtime.size() ||
      components != partition.halo.components)
    throw Error("partition checkpoint manifest mismatch");
  std::ifstream in(rank_path(prefix, runtime.rank(), ".pchk"), std::ios::binary);
  if (!in)
    throw Error("cannot open partition checkpoint");
  constexpr std::string_view file_magic = "FLOTELLE_PART1";
  std::string header(file_magic.size(), '\0');
  in.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (!in || header != file_magic || read_size(in) != runtime.rank() || read_size(in) != runtime.size() ||
      read_size(in) != components || read_size(in) != partition.owned_cells)
    throw Error("partition checkpoint header mismatch");
  PartitionCheckpoint checkpoint;
  checkpoint.time = read_value<double>(in);
  checkpoint.previous_dt = read_value<double>(in);
  checkpoint.steps = read_size(in);
  bool has_previous = read_value<std::uint8_t>(in) != 0;
  for (Index c = 0; c < partition.owned_cells; ++c)
    if (read_size(in) != partition.global_cell_ids[c])
      throw Error("partition checkpoint cell mapping mismatch");
  Index full_size = partition.local.cells.size() * components;
  checkpoint.state.assign(full_size, 0);
  for (Index c = 0; c < partition.owned_cells * components; ++c)
    checkpoint.state[c] = read_value<double>(in);
  if (has_previous) {
    checkpoint.previous_state.assign(full_size, 0);
    for (Index c = 0; c < partition.owned_cells * components; ++c)
      checkpoint.previous_state[c] = read_value<double>(in);
  }
  runtime.exchange(checkpoint.state);
  if (has_previous)
    runtime.exchange(checkpoint.previous_state);
  return checkpoint;
}
} // namespace flotelle
