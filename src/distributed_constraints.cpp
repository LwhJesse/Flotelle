// SPDX-License-Identifier: MIT
#include "exchange.h"
#include <bit>
#include <flotelle/distributed_dof.h>

namespace flotelle {
namespace {
using Key = std::array<Index, 4>;
Key key(FieldDof x) { return {x.block, x.entity, x.component, x.local}; }
using detail::Messages;
using detail::route;
template <class T>
std::map<Index, T> fetch(const detail::Directory &directory, const std::map<Index, T> &data,
                         const std::set<Index> &ids) {
  auto &rt = directory.runtime;
  Messages<Index> queries(rt.size());
  for (auto [id, rank] : directory.lookup(ids))
    queries[rank].push_back(id);
  auto incoming = route(rt, queries);
  Messages<T> answers(rt.size());
  for (Index k = 0; k < rt.size(); ++k)
    for (auto id : incoming[k])
      answers[k].push_back(data.at(id));
  auto values = route(rt, answers);
  std::map<Index, T> result;
  for (Index k = 0; k < rt.size(); ++k)
    for (Index i = 0; i < queries[k].size(); ++i)
      result.emplace(queries[k][i], values[k][i]);
  return result;
}
struct Link {
  Index id;
  bool resolved;
};
struct Fixed {
  double value = 0;
  bool prescribed = false;
};
} // namespace
ConstrainedDistributedSystem assemble_distributed_system(const DistributedMixedDofMap &fields,
                                                         std::span<const MatrixContribution> entries,
                                                         std::span<const LoadContribution> loads,
                                                         const Runtime &rt) {
  std::map<Key, Index> ids;
  std::vector<Index> owned;
  std::map<Index, Link> links;
  bool invalid = false;
  for (auto &[dof, id, master, value] : fields.owned) {
    invalid |= !ids.emplace(key(dof), id).second || (value && !std::isfinite(*value));
    owned.push_back(id);
    links.emplace(id, Link{master.value_or(id), !master});
  }
  std::set<Index> ghosts;
  for (auto &[dof, id] : fields.ghosts) {
    invalid |= !ids.emplace(key(dof), id).second || links.contains(id) || !ghosts.insert(id).second;
  }
  for (auto &[row, col, v] : entries)
    invalid |= !ids.contains(key(row)) || !ids.contains(key(col)) || !std::isfinite(v);
  for (auto &[row, v] : loads)
    invalid |= !ids.contains(key(row)) || !std::isfinite(v);
  if (rt.maximum(invalid) != 0)
    throw Error("invalid distributed field contribution or layout");
  detail::Directory directory(rt, owned);
  // Each round doubles the distance covered, even across rank boundaries.
  auto rounds = std::bit_width(distribute_rows(owned.size(), rt).offsets.back());
  for (;;) {
    std::set<Index> pending;
    for (auto &[id, link] : links)
      if (!link.resolved)
        pending.insert(link.id);
    if (rt.maximum(!pending.empty()) == 0)
      break;
    if (!rounds--)
      throw Error("cyclic distributed masters");
    auto targets = fetch(directory, links, pending);
    for (auto &[id, link] : links)
      if (!link.resolved)
        link = targets.at(link.id);
  }
  auto remote = fetch(directory, links, ghosts);
  links.insert(remote.begin(), remote.end());
  std::vector<Index> roots;
  for (auto id : owned)
    roots.push_back(links.at(id).id);
  for (auto &[dof, id] : fields.ghosts)
    roots.push_back(links.at(id).id);
  std::set<Index> needed(roots.begin(), roots.end());
  auto owners = directory.lookup(needed);
  Messages<RowLoad> prescribed(rt.size());
  std::map<Index, Fixed> fixed;
  for (auto &[dof, id, master, value] : fields.owned) {
    auto root = links.at(id).id;
    if (value)
      prescribed[owners.at(root)].push_back({root, *value});
    fixed.emplace(id, Fixed{});
  }
  for (auto &list : route(rt, prescribed))
    for (auto [id, v] : list) {
      auto &f = fixed.at(id);
      invalid |= f.prescribed && std::abs(v - f.value) > 1e-12;
      f = {v, true};
    }
  if (rt.maximum(invalid) != 0)
    throw Error("conflicting distributed fixed values");
  auto known = fetch(directory, fixed, needed);
  auto root = [&](FieldDof dof) { return links.at(ids.at(key(dof))).id; };
  std::vector<SparseContribution> matrix;
  std::vector<RowLoad> rhs;
  for (auto &[a, b, v] : entries) {
    Index row = root(a), col = root(b);
    if (known.at(row).prescribed)
      continue;
    if (auto f = known.at(col); f.prescribed)
      rhs.push_back({row, -v * f.value});
    else
      matrix.push_back({row, col, v});
  }
  for (auto &[a, v] : loads)
    if (!known.at(root(a)).prescribed)
      rhs.push_back({root(a), v});
  for (auto id : owned)
    if (links.at(id).id != id || fixed.at(id).prescribed) {
      matrix.push_back({id, id, 1});
      rhs.push_back({id, fixed.at(id).value});
    }
  return {assemble_rows(owned, matrix, rhs, rt), std::move(roots)};
}
Vector ConstrainedDistributedSystem::recover(const DistributedVector &x, const Runtime &rt) const {
  if (rt.maximum(x.owned_size() != system.matrix.owned_rows ||
                 !std::ranges::equal(x.global_ids(), system.matrix.global_ids)) != 0)
    throw Error("distributed recovery layout mismatch");
  auto owned = x.global_ids().first(x.owned_size());
  std::map<Index, double> data;
  for (Index i = 0; i < owned.size(); ++i)
    data[owned[i]] = x.values()[i];
  auto values = fetch(detail::Directory(rt, owned), data, {roots.begin(), roots.end()});
  Vector result;
  for (auto id : roots)
    result.push_back(values.at(id));
  return result;
}
} // namespace flotelle
