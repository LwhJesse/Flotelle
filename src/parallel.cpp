// SPDX-License-Identifier: MIT
#include <algorithm>
#include <climits>
#include <exception>
#include <flotelle/memory.h>
#include <flotelle/parallel.h>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace flotelle {
std::vector<Index> balanced_owners(const Mesh &mesh, Index ranks, std::span<const double> costs) {
  mesh.validate();
  Index count = mesh.cells.size();
  if (!ranks || ranks > count || (!costs.empty() && costs.size() != count))
    throw Error("invalid partition size");
  auto weight = [&](Index cell) { return costs.empty() ? 1.0 : costs[cell]; };
  std::vector<Index> order(count), owners(count);
  std::iota(order.begin(), order.end(), Index{});
  double total = 0;
  for (Index cell : order) {
    total += weight(cell);
    if (!(weight(cell) > 0) || !std::isfinite(total) || !std::isfinite(norm(mesh.cells[cell].center)))
      throw Error("invalid cell weight or center");
  }
  auto split = [&](auto &&recurse, std::span<Index> cells, Index first, Index parts) -> void {
    if (parts == 1) {
      for (Index cell : cells)
        owners[cell] = first;
      return;
    }
    Vec3 low = mesh.cells[cells.front()].center, high = low;
    double sum = 0;
    for (Index cell : cells) {
      sum += weight(cell);
      for (Index axis = 0; axis < static_cast<Index>(mesh.dimension); ++axis) {
        low[axis] = std::min(low[axis], mesh.cells[cell].center[axis]);
        high[axis] = std::max(high[axis], mesh.cells[cell].center[axis]);
      }
    }
    Vec3 extent = high - low;
    Index axis = static_cast<Index>(std::ranges::max_element(extent) - extent.begin());
    std::ranges::sort(cells, [&](Index left, Index right) {
      return std::pair{mesh.cells[left].center[axis], left} < std::pair{mesh.cells[right].center[axis], right};
    });
    Index left_parts = parts / 2, best = left_parts;
    double target = sum * (static_cast<double>(left_parts) / static_cast<double>(parts));
    double prefix = 0, distance = std::numeric_limits<double>::infinity();
    for (Index end = 1; end <= cells.size() - (parts - left_parts); ++end) {
      prefix += weight(cells[end - 1]);
      if (end >= left_parts && std::abs(prefix - target) < distance) {
        best = end;
        distance = std::abs(prefix - target);
      }
    }
    recurse(recurse, cells.first(best), first, left_parts);
    recurse(recurse, cells.subspan(best), first + left_parts, parts - left_parts);
  };
  split(split, order, 0, ranks);
  return owners;
}

DistributedMesh partition_mesh(const Mesh &global, std::span<const Index> owner_rank, Index rank, Index ranks,
                               Index components, Index ghost_layers) {
  global.validate();
  if (owner_rank.size() != global.cells.size() || ranks == 0 || ranks > INT_MAX || rank >= ranks ||
      components == 0 || ghost_layers == 0)
    throw Error("invalid mesh partition arguments");
  for (Index owner : owner_rank)
    if (owner >= ranks)
      throw Error("cell owner rank out of range");
  DistributedMesh result;
  result.local.dimension = global.dimension;
  result.ghost_layers = ghost_layers;
  result.local.available_ghost_layers = ghost_layers;
  result.halo.components = components;
  std::vector<std::vector<Index>> adjacency(global.cells.size());
  for (Index index = 0; index < global.faces.size(); ++index) {
    const auto &face = global.faces[index];
    if (face.periodic_partner) {
      Index partner = *face.periodic_partner;
      if (face.neighbor || partner >= global.faces.size() || partner == index ||
          global.faces[partner].periodic_partner != index)
        throw Error("invalid periodic partition connectivity");
      adjacency[face.owner].push_back(global.faces[partner].owner);
    }
    if (face.neighbor) {
      adjacency[face.owner].push_back(*face.neighbor);
      adjacency[*face.neighbor].push_back(face.owner);
    }
  }
  auto depths = [&](Index target_rank) {
    std::vector<Index> depth(global.cells.size(), ghost_layers + 1);
    std::vector<Index> frontier;
    for (Index c = 0; c < global.cells.size(); ++c)
      if (owner_rank[c] == target_rank) {
        depth[c] = 0;
        frontier.push_back(c);
      }
    for (Index layer = 1; layer <= ghost_layers; ++layer) {
      std::vector<Index> next;
      for (Index cell : frontier)
        for (Index neighbor : adjacency[cell])
          if (depth[neighbor] > layer) {
            depth[neighbor] = layer;
            next.push_back(neighbor);
          }
      frontier = std::move(next);
    }
    return depth;
  };
  auto depth = depths(rank);
  for (Index cell = 0; cell < global.cells.size(); ++cell)
    if (owner_rank[cell] == rank)
      result.global_cell_ids.push_back(cell);
  result.owned_cells = result.global_cell_ids.size();
  result.local.owned_prefix = result.owned_cells;
  if (result.owned_cells == 0)
    throw Error("mesh partition has no owned cells");
  for (Index cell = 0; cell < global.cells.size(); ++cell)
    if (owner_rank[cell] != rank && depth[cell] <= ghost_layers)
      result.global_cell_ids.push_back(cell);
  std::map<Index, Index> cell_map, point_map, face_map;
  for (Index local = 0; local < result.global_cell_ids.size(); ++local)
    cell_map.emplace(result.global_cell_ids[local], local);
  for (Index global_cell : result.global_cell_ids)
    for (Index vertex : global.cells[global_cell].vertices)
      point_map.emplace(vertex, 0);
  for (auto &[global_point, local_point] : point_map) {
    result.global_point_ids.push_back(global_point);
    local_point = result.local.points.size();
    result.local.points.push_back(global.points[global_point]);
  }
  for (Index global_cell : result.global_cell_ids) {
    Cell cell = global.cells[global_cell];
    cell.faces.clear();
    for (Index &vertex : cell.vertices)
      vertex = point_map.at(vertex);
    result.local.cells.push_back(std::move(cell));
  }
  for (Index global_face = 0; global_face < global.faces.size(); ++global_face) {
    const Face &original = global.faces[global_face];
    auto adjacent = original.neighbor;
    if (original.periodic_partner)
      adjacent = global.faces[*original.periodic_partner].owner;
    if (depth[original.owner] >= ghost_layers && (!adjacent || depth[*adjacent] >= ghost_layers))
      continue;
    Face face = original;
    face.owner = cell_map.at(original.owner);
    if (original.neighbor)
      face.neighbor = cell_map.at(*original.neighbor);
    for (Index &vertex : face.vertices)
      vertex = point_map.at(vertex);
    Index local_face = result.local.faces.size();
    result.local.faces.push_back(std::move(face));
    result.local.cells[result.local.faces.back().owner].faces.push_back(local_face);
    if (result.local.faces.back().neighbor)
      result.local.cells[*result.local.faces.back().neighbor].faces.push_back(local_face);
    face_map.emplace(global_face, local_face);
    result.global_face_ids.push_back(global_face);
  }
  for (auto &face : result.local.faces)
    if (face.periodic_partner)
      face.periodic_partner = face_map.at(*face.periodic_partner);
  result.local.rebuild_adjacency();
  for (const auto &name : global.cell_metric_names()) {
    auto source = global.cell_metric(name);
    Vector local_metric;
    local_metric.reserve(result.global_cell_ids.size());
    for (Index global_cell : result.global_cell_ids) local_metric.push_back(source[global_cell]);
    result.local.set_cell_metric(name, std::move(local_metric));
  }
  result.halo.topology = result.local.topology_token();
  std::map<Index, std::pair<std::set<Index>, std::set<Index>>> peers;
  for (Index cell : result.global_cell_ids)
    if (owner_rank[cell] != rank)
      peers[owner_rank[cell]].second.insert(cell);
  for (Index other_rank = 0; other_rank < ranks; ++other_rank)
    if (other_rank != rank) {
      auto other_depth = depths(other_rank);
      for (Index cell : result.global_cell_ids)
        if (owner_rank[cell] == rank && other_depth[cell] <= ghost_layers)
          peers[other_rank].first.insert(cell);
    }
  for (const auto &[peer_rank, lists] : peers) {
    HaloPeer peer;
    peer.rank = static_cast<int>(peer_rank);
    for (Index global_cell : lists.first)
      peer.send_entities.push_back(cell_map.at(global_cell));
    for (Index global_cell : lists.second)
      peer.receive_entities.push_back(cell_map.at(global_cell));
    result.halo.peers.push_back(std::move(peer));
  }
  result.local.validate();
  return result;
}
void exchange_field(const Runtime &runtime, Field<double> &field, Index level) {
  if (level >= field.time_levels())
    throw Error("field exchange time level out of range");
  Vector packed(field.entities() * field.components());
  for (Index entity = 0; entity < field.entities(); ++entity)
    for (Index component = 0; component < field.components(); ++component)
      packed[entity * field.components() + component] = field.value(entity, component, level);
  runtime.exchange(packed);
  for (Index entity = 0; entity < field.entities(); ++entity)
    for (Index component = 0; component < field.components(); ++component)
      field.value(entity, component, level) = packed[entity * field.components() + component];
  field.touch();
}
#ifdef FLOTELLE_USE_MPI


MpiSession::MpiSession(int *argc, char ***argv) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    if (MPI_Init(argc, argv) != MPI_SUCCESS)
      throw Error("MPI_Init failed");
    owns_ = true;
  }
}
MpiSession::~MpiSession() {
  if (owns_)
    MPI_Finalize();
}
MpiRuntime::MpiRuntime(MPI_Comm communicator, HaloPlan plan) : comm_(communicator), plan_(std::move(plan)) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized)
    throw Error("MPI is not initialized");
  if (plan_.components == 0)
    throw Error("halo component count is zero");
}
double MpiRuntime::sum(double local) const {
  double global = 0;
  if (MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm_) != MPI_SUCCESS)
    throw Error("MPI sum failed");
  return global;
}
double MpiRuntime::maximum(double local) const {
  double global = 0;
  if (MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm_) != MPI_SUCCESS)
    throw Error("MPI max failed");
  return global;
}
Index MpiRuntime::rank() const {
  int r = 0;
  MPI_Comm_rank(comm_, &r);
  return static_cast<Index>(r);
}
Index MpiRuntime::size() const {
  int s = 1;
  MPI_Comm_size(comm_, &s);
  return static_cast<Index>(s);
}
void MpiRuntime::barrier() const {
  if (MPI_Barrier(comm_) != MPI_SUCCESS)
    throw Error("MPI barrier failed");
}
void MpiRuntime::exchange(std::span<double> field) const { exchange_impl(field, nullptr); }
void MpiRuntime::accumulate_ghosts(std::span<double> values) const {
  const Index width = plan_.components;
  if (values.size() % width)
    throw Error("invalid transpose halo width");
  HaloPlan reverse = plan_;
  Index offset = values.size() / width;
  // Each peer receives into disjoint scratch, even for shared owners.
  for (auto &peer : reverse.peers) {
    std::swap(peer.send_entities, peer.receive_entities);
    for (auto &id : peer.receive_entities) {
      if (id >= values.size() / width)
        throw Error("invalid transpose halo index");
      id = offset++;
    }
    for (auto id : peer.send_entities)
      if (id >= values.size() / width)
        throw Error("invalid ghost index");
  }
  Vector scratch(values.begin(), values.end());
  scratch.resize(offset * width);
  MpiRuntime(comm_, std::move(reverse)).exchange(scratch);
  offset = values.size();
  for (auto &peer : plan_.peers) {
    for (auto id : peer.send_entities)
      for (Index k = 0; k < width; ++k)
        values[id * width + k] += scratch[offset++];
    for (auto id : peer.receive_entities)
      std::fill_n(values.data() + id * width, width, 0.);
  }
}
Index MpiRuntime::exchange_staged(std::span<double> field, DeviceMemory &device) const {
  device.synchronize();
  auto bytes = exchange_impl(field, &device);
  device.synchronize();
  return bytes;
}
Index MpiRuntime::exchange_impl(std::span<double> field, DeviceMemory *device) const {
  Index bytes = 0, width = plan_.components;
  if (plan_.stale()) throw Error("stale mesh halo");
  std::vector<std::vector<double>> send(plan_.peers.size()), receive(plan_.peers.size());
  std::vector<MPI_Request> requests;
  requests.reserve(2 * plan_.peers.size());
  for (Index j = 0; j < plan_.peers.size(); ++j) {
    const auto &peer = plan_.peers[j];
    send[j].resize(peer.send_entities.size() * plan_.components);
    receive[j].resize(peer.receive_entities.size() * plan_.components);
    for (auto index : peer.receive_entities)
      if (index >= field.size() / width)
        throw Error("halo receive index out of range");
    for (Index i = 0; i < peer.send_entities.size(); ++i) {
      if (peer.send_entities[i] >= field.size() / width)
        throw Error("halo send index out of range");
      auto src = field.data() + peer.send_entities[i] * width;
      auto dst = send[j].data() + i * width;
      if (device)
        device->copy_to_host(dst, src, width * sizeof(double));
      else
        std::copy_n(src, width, dst);
    }
    bytes += (send[j].size() + receive[j].size()) * sizeof(double);
  }
  for (Index j = 0; j < plan_.peers.size(); ++j) {
    MPI_Request request;
    if (MPI_Irecv(receive[j].data(), static_cast<int>(receive[j].size()), MPI_DOUBLE, plan_.peers[j].rank, 17,
                  comm_, &request) != MPI_SUCCESS)
      throw Error("halo receive failed");
    requests.push_back(request);
  }
  for (Index j = 0; j < plan_.peers.size(); ++j) {
    MPI_Request request;
    if (MPI_Isend(send[j].data(), static_cast<int>(send[j].size()), MPI_DOUBLE, plan_.peers[j].rank, 17,
                  comm_, &request) != MPI_SUCCESS)
      throw Error("halo send failed");
    requests.push_back(request);
  }
  if (MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
    throw Error("halo exchange failed");
  for (Index j = 0; j < plan_.peers.size(); ++j) {
    const auto &peer = plan_.peers[j];
    for (Index i = 0; i < peer.receive_entities.size(); ++i) {
      auto dst = field.data() + peer.receive_entities[i] * width;
      auto src = receive[j].data() + i * width;
      if (device)
        device->copy_to_device(dst, src, width * sizeof(double));
      else
        std::copy_n(src, width, dst);
    }
  }
  return bytes;
}
#endif
#ifdef _OPENMP
void OpenMpBackend::for_each(Index n, const std::function<void(Index)> &f) const {
  std::exception_ptr failure;
#pragma omp parallel for schedule(static)
  for (Index index = 0; index < n; ++index) {
    try {
      f(index);
    } catch (...) {
#pragma omp critical(flotelle_backend_error)
      {
        if (!failure)
          failure = std::current_exception();
      }
    }
  }
  if (failure)
    std::rethrow_exception(failure);
}
#endif
} // namespace flotelle
