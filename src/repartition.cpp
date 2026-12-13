// SPDX-License-Identifier: MIT
#include "exchange.h"
#include "mesh_bytes.h"
#include <numeric>

namespace flotelle {
namespace {
using Bytes = std::vector<std::uint8_t>;
using Fields = std::span<Field<> *const>;
using detail::Messages;

// Preserve rank-local ordering. Only the rank containing a target weight
// needs to search its local prefixes for the nearest cell boundary.
std::vector<Index> destinations(const MpiRuntime &rt, std::span<const double> costs) {
  Vector prefix(costs.size() + 1), totals(rt.size());
  std::partial_sum(costs.begin(), costs.end(), prefix.begin() + 1);
  std::vector<std::uint64_t> sizes(rt.size()), cuts(rt.size() - 1);
  std::uint64_t size = costs.size();
  auto comm = rt.communicator();
  int ranks = static_cast<int>(rt.size());
  if (MPI_Allgather(&size, 1, MPI_UINT64_T, sizes.data(), 1, MPI_UINT64_T, comm) != MPI_SUCCESS ||
      MPI_Allgather(&prefix.back(), 1, MPI_DOUBLE, totals.data(), 1, MPI_DOUBLE, comm) != MPI_SUCCESS)
    throw Error("rebalance totals failed");
  std::partial_sum(totals.begin(), totals.end(), totals.begin());
  if (!std::isfinite(totals.back()))
    throw Error("invalid total weight");
  std::partial_sum(sizes.begin(), sizes.end(), sizes.begin());
  Index rank = rt.rank(), start = rank ? sizes[rank - 1] : 0;
  double before = rank ? totals[rank - 1] : 0;
  for (Index k = 1; k < rt.size(); ++k) {
    double target = totals.back() * (static_cast<double>(k) / ranks);
    if (target > before && target <= totals[rank]) {
      double local = target - before;
      auto it = std::lower_bound(prefix.begin(), prefix.end() - 1, local);
      if (it != prefix.begin() && local - it[-1] <= *it - local)
        --it;
      cuts[k - 1] = start + static_cast<Index>(it - prefix.begin());
    }
  }
  if (MPI_Allreduce(MPI_IN_PLACE, cuts.data(), ranks - 1, MPI_UINT64_T, MPI_MAX, comm) != MPI_SUCCESS)
    throw Error("rebalance boundaries failed");
  std::uint64_t last = 0;
  for (Index i = 0; i < cuts.size(); ++i)
    last = cuts[i] = std::clamp(cuts[i], last + 1, sizes.back() - cuts.size() + i);
  std::vector<Index> result(size);
  for (Index i = 0; i < size; ++i)
    result[i] = static_cast<Index>(std::upper_bound(cuts.begin(), cuts.end(), start + i) - cuts.begin());
  return result;
}

struct Record {
  Cell cell;
  std::map<Index, Point> points;
  std::map<Index, Face> faces;
  std::set<Index> adjacent;
  std::map<std::string, double> metrics;
  Vector values;
  Bytes wire;
};
void append(Bytes &out, const Bytes &data) { out.insert(out.end(), data.begin(), data.end()); }
Bytes pack(const DistributedMesh &p, Index i, Fields fields) {
  const auto &m = p.local;
  const auto &c = m.cells[i];
  detail::Writer w;
  w.integer(p.global_cell_ids[i]);
  w.integer(static_cast<Index>(c.type));
  w.integer(c.zone);
  w.vector(c.center);
  w.real(c.volume);
  auto vertices = [&](const auto &ids) {
    w.integer(ids.size());
    for (auto v : ids) {
      const auto &point = m.points.at(v);
      w.integer(p.global_point_ids.at(v));
      w.vector(point.reference);
      w.vector(point.current);
      w.vector(point.velocity);
    }
  };
  vertices(c.vertices);
  w.integer(c.faces.size());
  for (auto fi : c.faces) {
    const auto &f = m.faces.at(fi);
    w.integer(p.global_face_ids.at(fi));
    w.integer(p.global_cell_ids.at(f.owner));
    w.integer(f.neighbor.has_value());
    if (f.neighbor)
      w.integer(p.global_cell_ids.at(*f.neighbor));
    w.integer(f.periodic_partner.has_value());
    if (f.periodic_partner) {
      w.integer(p.global_face_ids.at(*f.periodic_partner));
      w.integer(p.global_cell_ids.at(m.faces.at(*f.periodic_partner).owner));
    }
    w.vector(f.center);
    w.vector(f.normal);
    w.real(f.area);
    w.string(f.boundary);
    vertices(f.vertices);
  }
  auto metric_names = m.cell_metric_names();
  w.integer(metric_names.size());
  for (const auto &name : metric_names) {
    w.string(name);
    w.real(m.cell_metric(name)[i]);
  }
  for (auto *field : fields)
    for (Index l = 0; l < field->time_levels(); ++l)
      for (Index j = 0; j < field->components(); ++j)
        w.real(field->value(i, j, l));
  return std::move(w.data);
}
void collect(const Runtime &rt, Messages<std::uint8_t> &send, std::map<Index, Record> &records, Index width) {
  auto incoming = detail::route(rt, send);
  bool failed = false;
  try {
    for (auto &bytes : incoming) {
      detail::Reader r{bytes};
      while (r.position < bytes.size()) {
        Index begin = r.position, id = r.integer();
        auto [it, ok] = records.try_emplace(id);
        if (!ok)
          throw Error("duplicate cell");
        auto &a = it->second;
        auto &c = a.cell;
        c.type = static_cast<CellType>(r.integer());
        c.zone = r.integer();
        c.center = r.vector();
        c.volume = r.real();
        auto vertices = [&](auto &ids) {
          ids.resize(r.count());
          for (auto &v : ids) {
            v = r.integer();
            a.points[v] = {r.vector(), r.vector(), r.vector()};
          }
        };
        vertices(c.vertices);
        for (Index n = r.count(); n; --n) {
          auto &f = a.faces[r.integer()];
          f.owner = r.integer();
          if (r.integer()) {
            f.neighbor = r.integer();
            a.adjacent.insert(f.owner == id ? *f.neighbor : f.owner);
          }
          if (r.integer()) {
            f.periodic_partner = r.integer();
            a.adjacent.insert(r.integer());
          }
          f.center = r.vector();
          f.normal = r.vector();
          f.area = r.real();
          f.boundary = r.string();
          vertices(f.vertices);
        }
        for (Index n = r.count(); n; --n) {
          auto name = r.string();
          if (name.empty() || !a.metrics.emplace(std::move(name), r.real()).second)
            throw Error("invalid migrated cell metric");
        }
        a.values.resize(width);
        for (auto &v : a.values)
          v = r.real();
        auto wire = r.data.subspan(begin, r.position - begin);
        a.wire.assign(wire.begin(), wire.end());
      }
    }
  } catch (const std::exception &) {
    failed = true;
  }
  if (rt.maximum(failed) != 0)
    throw Error("invalid migrated cell data");
}

void assemble(DistributedMesh &p, const std::map<Index, Record> &records, const std::set<Index> &interior) {
  auto &m = p.local;
  std::map<Index, Index> points, faces, cells;
  std::map<Index, Face> selected;
  for (auto id : p.global_cell_ids) {
    auto &a = records.at(id);
    cells[id] = m.cells.size();
    auto &c = m.cells.emplace_back(a.cell);
    for (auto &[v, x] : a.points)
      if (points.emplace(v, m.points.size()).second) {
        m.points.push_back(x);
        p.global_point_ids.push_back(v);
      }
    for (auto &v : c.vertices)
      v = points.at(v);
    for (auto &[fi, f] : a.faces)
      if (interior.contains(id))
        selected.emplace(fi, f);
  }
  // The outermost periodic ghost must also supply the reverse face.
  for (auto &[fi, f] : selected)
    if (f.periodic_partner && !selected.contains(*f.periodic_partner)) {
      auto &a = records.at(f.owner);
      for (auto other : a.adjacent) {
        auto &candidate = records.at(other).faces;
        if (candidate.contains(*f.periodic_partner))
          selected.emplace(*f.periodic_partner, candidate.at(*f.periodic_partner));
      }
    }
  for (auto &[fi, f] : selected) {
    Index local = m.faces.size();
    faces.emplace(fi, local);
    p.global_face_ids.push_back(fi);
    for (auto &v : f.vertices)
      v = points.at(v);
    f.owner = cells.at(f.owner);
    m.cells[f.owner].faces.push_back(local);
    if (f.neighbor) {
      f.neighbor = cells.at(*f.neighbor);
      m.cells[*f.neighbor].faces.push_back(local);
    }
    m.faces.push_back(std::move(f));
  }
  for (auto &f : m.faces)
    if (f.periodic_partner)
      f.periodic_partner = faces.at(*f.periodic_partner);
  m.rebuild_adjacency();
  if (!p.global_cell_ids.empty()) {
    const auto &reference = records.at(p.global_cell_ids.front()).metrics;
    for (auto id : p.global_cell_ids) {
      const auto &metrics = records.at(id).metrics;
      if (metrics.size() != reference.size()) throw Error("inconsistent migrated cell metrics");
      for (const auto &[name, value] : reference)
        if (!metrics.contains(name)) throw Error("inconsistent migrated cell metrics");
    }
    for (const auto &[name, ignored] : reference) {
      (void)ignored;
      Vector values;
      values.reserve(p.global_cell_ids.size());
      for (auto id : p.global_cell_ids) values.push_back(records.at(id).metrics.at(name));
      m.set_cell_metric(name, std::move(values));
    }
  }
  p.halo.topology = m.topology_token();
}
} // namespace

void rebalance(DistributedMesh &p, const MpiRuntime &rt, std::span<const double> costs, Fields fields) {
  auto same = [&](Index n) {
    double x = static_cast<double>(n);
    double high = rt.maximum(x);
    return high == -rt.maximum(-x);
  };
  if (!same(fields.size()) || !same(p.ghost_layers) || !same(p.halo.components) ||
      !same(static_cast<Index>(p.local.dimension)) ||
      rt.maximum(!p.ghost_layers || !p.owned_cells || p.halo.stale() || costs.size() != p.owned_cells ||
                 p.owned_cells > p.global_cell_ids.size() ||
                 p.global_cell_ids.size() != p.local.cells.size() ||
                 p.global_point_ids.size() != p.local.points.size() ||
                 p.global_face_ids.size() != p.local.faces.size() ||
                 std::ranges::any_of(costs, [](double x) { return !(x > 0 && std::isfinite(x)); })) != 0)
    throw Error("invalid rebalance layout or weights");
  Index width = 0;
  std::set<Field<> *> unique;
  for (auto *f : fields) {
    if (rt.maximum(!f || !unique.insert(f).second || f->location() != Location::cell ||
                   f->entities() != p.local.cells.size()) != 0 ||
        !same(f->components()) || !same(f->time_levels()) || !same(static_cast<Index>(f->role())) ||
        !same(f->name().size()) || rt.maximum(f->name().size() > INT_MAX) != 0)
      throw Error("incompatible rebalance fields");
    auto name = f->name();
    if (MPI_Bcast(name.data(), static_cast<int>(name.size()), MPI_CHAR, 0, rt.communicator()) !=
            MPI_SUCCESS ||
        rt.maximum(name != f->name()) != 0)
      throw Error("inconsistent field names");
    width += f->components() * f->time_levels();
  }
  auto dest = destinations(rt, costs);
  Messages<std::uint8_t> send(rt.size());
  bool invalid = false;
  try {
    p.local.validate();
    for (Index i = 0; i < p.owned_cells; ++i)
      append(send[dest[i]], pack(p, i, fields));
  } catch (const std::exception &) {
    invalid = true;
  }
  if (rt.maximum(invalid) != 0)
    throw Error("invalid partition connectivity");
  std::map<Index, Record> records;
  collect(rt, send, records, width);
  DistributedMesh next;
  next.local.dimension = p.local.dimension;
  next.ghost_layers = p.ghost_layers;
  next.local.available_ghost_layers = p.ghost_layers;
  next.halo.components = p.halo.components;
  std::map<Index, Index> local;
  for (auto &[id, a] : records) {
    local[id] = next.global_cell_ids.size();
    next.global_cell_ids.push_back(id);
  }
  next.owned_cells = records.size();
  next.local.owned_prefix = next.owned_cells;
  detail::Directory owners(rt, next.global_cell_ids);
  std::map<Index, HaloPeer> peers;
  std::set<Index> interior;
  Index first = 0;
  for (Index layer = 0; layer < p.ghost_layers; ++layer) {
    std::set<Index> missing;
    for (Index j = first; j < next.global_cell_ids.size(); ++j) {
      auto id = next.global_cell_ids[j];
      interior.insert(id);
      for (auto other : records.at(id).adjacent)
        if (!local.contains(other))
          missing.insert(other);
    }
    first = next.global_cell_ids.size();
    Messages<Index> requests(rt.size());
    for (auto [id, rank] : owners.lookup(missing)) {
      requests[rank].push_back(id);
      peers[rank].receive_entities.push_back(next.global_cell_ids.size());
      local[id] = next.global_cell_ids.size();
      next.global_cell_ids.push_back(id);
    }
    auto incoming = detail::route(rt, requests);
    for (Index rank = 0; rank < rt.size(); ++rank) {
      send[rank].clear();
      for (auto id : incoming[rank]) {
        peers[rank].send_entities.push_back(local.at(id));
        append(send[rank], records.at(id).wire);
      }
    }
    collect(rt, send, records, width);
  }
  for (auto &[rank, peer] : peers) {
    peer.rank = static_cast<int>(rank);
    next.halo.peers.push_back(std::move(peer));
  }
  std::vector<Field<>> staged;
  try {
    assemble(next, records, interior);
    for (auto *f : fields)
      staged.emplace_back(f->name(), f->location(), f->role(), records.size(), f->components(),
                          f->time_levels(), f->layout());
    for (auto &[id, a] : records) {
      Index k = 0;
      for (auto &f : staged)
        for (Index l = 0; l < f.time_levels(); ++l)
          for (Index j = 0; j < f.components(); ++j)
            f.value(local.at(id), j, l) = a.values.at(k++);
    }
  } catch (const std::exception &) {
    invalid = true;
  }
  if (rt.maximum(invalid) != 0)
    throw Error("failed to rebuild migrated partition");
  for (Index i = 0; i < fields.size(); ++i)
    fields[i]->replace_data(std::move(staged[i]));
  p = std::move(next);
}
void rebalance(DistributedMesh &p, const MpiRuntime &rt, std::span<const double> costs,
               FieldRegistry &registry) {
  std::vector<Field<> *> fields;
  for (auto &[name, f] : registry.all())
    fields.push_back(f.get());
  rebalance(p, rt, costs, fields);
}
} // namespace flotelle
