// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <flotelle/io.h>
namespace flotelle::archive {
using Words = std::vector<std::uint64_t>;
struct Metadata {
  Words data;
  Index cursor = 0;
  Index take(Index limit = 100000000) {
    if (cursor == data.size() || data[cursor] > limit)
      throw Error("invalid archive metadata");
    return static_cast<Index>(data[cursor++]);
  }
  template <class Sequence> void pack(const Sequence &values) {
    data.push_back(values.size());
    for (auto value : values) {
      if constexpr (std::is_same_v<decltype(value), char>)
        data.push_back(static_cast<unsigned char>(value));
      else
        data.push_back(value);
    }
  }
  template <class Sequence> void unpack(Sequence &values, Index bound) {
    Index length = take(data.size() - cursor);
    if (length > data.size() - cursor)
      throw Error("truncated archive metadata");
    values.resize(length);
    for (auto &value : values)
      value = static_cast<typename Sequence::value_type>(take(bound));
  }
};
template <class Put> void encode(const Checkpoint &checkpoint, Put put) {
  const auto &mesh = checkpoint.mesh;
  put("state", checkpoint.state);
  put("previous_state", checkpoint.previous_state);
  put("time_and_previous_dt", Vector{checkpoint.time, checkpoint.previous_dt});
  Vector coordinates;
  for (const auto &point : mesh.points)
    for (auto group : {point.reference, point.current, point.velocity})
      coordinates.insert(coordinates.end(), group.begin(), group.end());
  put("points", coordinates);
  Metadata metadata{{4, static_cast<Index>(mesh.dimension), checkpoint.steps, mesh.faces.size(),
                     mesh.cells.size(), checkpoint.fields.size(), checkpoint.state.size(),
                     checkpoint.previous_state.size(), mesh.available_ghost_layers.value_or(0)}};
  if (mesh.available_ghost_layers) {
    // Outermost ghosts have only the faces required by the local stencil.
    Vector volumes;
    for (const auto &cell : mesh.cells)
      volumes.push_back(cell.volume);
    put("partition_volumes", volumes);
  }
  for (const auto &face : mesh.faces) {
    metadata.pack(face.vertices);
    metadata.data.insert(metadata.data.end(), {face.owner, face.neighbor.value_or(mesh.cells.size()),
                                               face.periodic_partner.value_or(mesh.faces.size())});
    metadata.pack(face.boundary);
  }
  for (const auto &cell : mesh.cells) {
    metadata.data.insert(metadata.data.end(), {static_cast<Index>(cell.type), cell.zone});
    metadata.pack(cell.vertices);
    metadata.pack(cell.faces);
  }
  Index index = 0;
  for (const auto &[name, field] : checkpoint.fields.all()) {
    metadata.pack(name);
    metadata.data.insert(metadata.data.end(),
                         {static_cast<Index>(field->location()), static_cast<Index>(field->role()),
                          static_cast<Index>(field->layout()), field->entities(), field->components(),
                          field->time_levels()});
    Vector values;
    for (Index level = 0; level < field->time_levels(); ++level) {
      auto data = field->values(level);
      values.insert(values.end(), data.begin(), data.end());
    }
    put("field_" + std::to_string(index++), values);
  }
  metadata.data.push_back(checkpoint.amr.has_value());
  if (checkpoint.amr)
    put("amr_snapshot", checkpoint.amr->encode());
  metadata.data.push_back(checkpoint.identity.size());
  for (const auto &[key, value] : checkpoint.identity) {
    metadata.pack(key);
    metadata.pack(value);
  }
  put("flotelle_metadata", metadata.data);
}
template <class Get> Checkpoint decode(Get get) {
  Metadata metadata{get.template operator()<std::uint64_t>("flotelle_metadata")};
  auto coordinates = get.template operator()<double>("points");
  auto time = get.template operator()<double>("time_and_previous_dt");
  Index version = metadata.take(4);
  if (!version || time.size() != 2 || coordinates.empty() || coordinates.size() % 9)
    throw Error("invalid archive checkpoint");
  Checkpoint checkpoint;
  checkpoint.time = time[0];
  checkpoint.previous_dt = time[1];
  auto &mesh = checkpoint.mesh;
  mesh.dimension = static_cast<int>(metadata.take(3));
  checkpoint.steps = metadata.take(std::numeric_limits<Index>::max());
  Index faces = metadata.take(metadata.data.size() / 5), cells = metadata.take(metadata.data.size() / 4);
  Index fields = metadata.take(100000);
  if (mesh.dimension < 2 || !cells || !faces)
    throw Error("invalid archive mesh");
  checkpoint.state = get.template operator()<double>("state");
  checkpoint.previous_state = get.template operator()<double>("previous_state");
  auto finite = [](double v) { return std::isfinite(v); };
  if (!std::ranges::all_of(coordinates, finite) || !std::ranges::all_of(time, finite) ||
      !std::ranges::all_of(checkpoint.state, finite) || !std::ranges::all_of(checkpoint.previous_state, finite))
    throw Error("nonfinite archive data");
  if (version >= 4) {
    if (metadata.take() != checkpoint.state.size() || metadata.take() != checkpoint.previous_state.size())
      throw Error("archive state extent mismatch");
    if (auto layers = metadata.take())
      mesh.available_ghost_layers = layers;
  }
  mesh.points.resize(coordinates.size() / 9);
  Index position = 0;
  for (auto &point : mesh.points)
    for (auto group : {&point.reference, &point.current, &point.velocity})
      for (double &value : *group)
        value = coordinates[position++];
  mesh.faces.resize(faces);
  for (auto &face : mesh.faces) {
    metadata.unpack(face.vertices, mesh.points.size() - 1);
    face.owner = metadata.take(cells - 1);
    if (Index neighbor = metadata.take(cells); neighbor != cells)
      face.neighbor = neighbor;
    if (Index partner = metadata.take(faces); partner != faces)
      face.periodic_partner = partner;
    metadata.unpack(face.boundary, 255);
  }
  mesh.cells.resize(cells);
  for (auto &cell : mesh.cells) {
    cell.type = static_cast<CellType>(metadata.take(static_cast<Index>(CellType::polyhedron)));
    cell.zone = metadata.take(std::numeric_limits<Index>::max());
    metadata.unpack(cell.vertices, mesh.points.size() - 1);
    metadata.unpack(cell.faces, faces - 1);
  }
  for (Index i = 0; i < faces; ++i)
    if (auto j = mesh.faces[i].periodic_partner)
      if (*j == i || mesh.faces[i].neighbor || mesh.faces[*j].periodic_partner != i)
        throw Error("invalid periodic archive pair");
  mesh.rebuild_geometry();
  if (mesh.available_ghost_layers) {
    auto volumes = get.template operator()<double>("partition_volumes");
    if (volumes.size() != cells)
      throw Error("invalid partition volumes");
    for (Index c = 0; c < cells; ++c)
      mesh.cells[c].volume = volumes[c];
  }
  mesh.validate();
  for (Index index = 0; index < fields; ++index) {
    std::string name;
    metadata.unpack(name, 255);
    auto location = static_cast<Location>(metadata.take(static_cast<Index>(Location::element_node)));
    auto role = static_cast<FieldRole>(metadata.take(static_cast<Index>(FieldRole::auxiliary)));
    auto layout = static_cast<DataLayout>(metadata.take(1));
    Index entities = metadata.take(), components = metadata.take(100000), levels = metadata.take(100000);
    auto values = get.template operator()<double>("field_" + std::to_string(index));
    if (name.empty() || !levels || !components || entities > 100000000 / levels / components ||
        values.size() != entities * components * levels || !std::ranges::all_of(values, finite))
      throw Error("invalid archive field");
    auto field = std::make_unique<Field<>>(name, location, role, entities, components, levels, layout);
    for (Index level = 0; level < levels; ++level)
      std::copy_n(values.data() + level * entities * components, entities * components,
                  field->values(level).begin());
    field->touch();
    checkpoint.fields.add(std::move(field));
  }
  if (version >= 2 && metadata.take(1))
    checkpoint.amr = AmrSnapshot::decode(get.template operator()<std::uint8_t>("amr_snapshot"));
  if (version >= 3) {
    for (Index remaining = metadata.take(); remaining; --remaining) {
      std::string key, value;
      metadata.unpack(key, 255);
      metadata.unpack(value, 255);
      if (!checkpoint.identity.emplace(key, value).second)
        throw Error("duplicate restart identity key");
    }
  }
  if (metadata.cursor != metadata.data.size())
    throw Error("unexpected archive metadata");
  return checkpoint;
}
} // namespace flotelle::archive
