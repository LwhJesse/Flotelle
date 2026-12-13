// SPDX-License-Identifier: MIT
#pragma once
#include <climits>
#include <flotelle/parallel.h>
#include <map>
#include <set>

namespace flotelle::detail {
template <class Packet> using Messages = std::vector<std::vector<Packet>>;
template <class Packet> Messages<Packet> route(const Runtime &runtime, const Messages<Packet> &outgoing) {
  static_assert(std::is_trivially_copyable_v<Packet>);
  if (runtime.size() == 1)
    return outgoing;
#ifdef FLOTELLE_USE_MPI
  auto mpi = dynamic_cast<const MpiRuntime *>(&runtime);
  if (!mpi)
    throw Error("distributed assembly requires MPI runtime");
  Index ranks = outgoing.size();
  std::vector<int> send_counts(ranks), receive_counts(ranks), send_offsets(ranks), receive_offsets(ranks);
  Index sent = 0;
  constexpr Index limit = INT_MAX / sizeof(Packet);
  for (Index rank = 0; rank < ranks; ++rank) {
    if (outgoing[rank].size() > limit - sent) {
      sent = limit + 1;
      break;
    }
    send_offsets[rank] = static_cast<int>(sent * sizeof(Packet));
    send_counts[rank] = static_cast<int>(outgoing[rank].size() * sizeof(Packet));
    sent += outgoing[rank].size();
  }
  if (runtime.maximum(sent > limit) != 0)
    throw Error("assembly send buffer exceeds MPI count limit");
  if (MPI_Alltoall(send_counts.data(), 1, MPI_INT, receive_counts.data(), 1, MPI_INT, mpi->communicator()) !=
      MPI_SUCCESS)
    throw Error("assembly size exchange failed");
  Index received = 0;
  for (Index rank = 0; rank < ranks; ++rank) {
    receive_offsets[rank] = static_cast<int>(received * sizeof(Packet));
    received += static_cast<Index>(receive_counts[rank]) / sizeof(Packet);
    if (received > limit)
      break;
  }
  if (runtime.maximum(received > limit) != 0)
    throw Error("assembly receive buffer exceeds MPI count limit");
  std::vector<Packet> send, receive(received);
  send.reserve(sent);
  for (const auto &packets : outgoing)
    send.insert(send.end(), packets.begin(), packets.end());
  if (MPI_Alltoallv(send.data(), send_counts.data(), send_offsets.data(), MPI_BYTE, receive.data(),
                    receive_counts.data(), receive_offsets.data(), MPI_BYTE,
                    mpi->communicator()) != MPI_SUCCESS)
    throw Error("assembly exchange failed");
  Messages<Packet> incoming(ranks);
  for (Index rank = 0; rank < ranks; ++rank) {
    auto first = receive.begin() + receive_offsets[rank] / static_cast<int>(sizeof(Packet));
    incoming[rank].assign(first, first + receive_counts[rank] / static_cast<int>(sizeof(Packet)));
  }
  return incoming;
#else
  throw Error("distributed assembly requires MPI support");
#endif
}

struct Directory {
  const Runtime &runtime;
  std::map<Index, Index> shard;
  Index bucket(Index id) const {
    std::uint64_t x = id;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (x ^ (x >> 31)) % runtime.size();
  }
  Directory(const Runtime &rt, std::span<const Index> owned) : runtime(rt) {
    Messages<Index> records(rt.size());
    for (auto id : owned)
      records[bucket(id)].push_back(id);
    auto incoming = route(rt, records);
    bool duplicate = false;
    for (Index rank = 0; rank < rt.size(); ++rank)
      for (auto id : incoming[rank])
        duplicate |= !shard.emplace(id, rank).second;
    if (rt.maximum(duplicate) != 0)
      throw Error("duplicate distributed ownership");
  }
  std::map<Index, Index> lookup(const std::set<Index> &ids) const {
    Messages<Index> queries(runtime.size());
    for (auto id : ids)
      queries[bucket(id)].push_back(id);
    auto replies = route(runtime, queries);
    bool missing = false;
    for (auto &list : replies)
      for (auto &id : list) {
        auto it = shard.find(id);
        if (it == shard.end())
          missing = true;
        else
          id = it->second;
      }
    if (runtime.maximum(missing) != 0)
      throw Error("missing distributed owner");
    auto answers = route(runtime, replies);
    std::map<Index, Index> result;
    for (Index rank = 0; rank < runtime.size(); ++rank)
      for (Index i = 0; i < queries[rank].size(); ++i)
        result.emplace(queries[rank][i], answers[rank][i]);
    return result;
  }
};
} // namespace flotelle::detail
