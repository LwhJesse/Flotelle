// SPDX-License-Identifier: MIT
#include <flotelle/distributed_dof.h>

namespace flotelle {
namespace {
std::shared_ptr<Runtime> level_runtime(const Runtime &runtime, const HaloPlan &halo) {
#ifdef FLOTELLE_USE_MPI
  if (auto mpi = dynamic_cast<const MpiRuntime *>(&runtime))
    return std::make_shared<MpiRuntime>(mpi->communicator(), halo);
#endif
  if (runtime.size() != 1 || !halo.peers.empty())
    throw Error("distributed AMG requires MPI");
  return std::make_shared<Runtime>();
}

void combine(Vector &values, const Runtime &runtime) {
  if (runtime.size() == 1)
    return;
#ifdef FLOTELLE_USE_MPI
  const auto &mpi = dynamic_cast<const MpiRuntime &>(runtime);
  if (MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM,
                    mpi.communicator()) != MPI_SUCCESS)
    throw Error("AMG terminal reduction failed");
#else
  (void)values;
  throw Error("distributed AMG requires MPI");
#endif
}

Vector smoother(const DistributedSparseMatrix &matrix, const Runtime &runtime) {
  bool invalid = false;
  try {
    matrix.local.validate();
  } catch (const Error &) {
    invalid = true;
  }
  if (runtime.maximum(invalid || matrix.local.n != matrix.global_ids.size() ||
                      matrix.owned_rows > matrix.local.n || matrix.halo.components != 1) != 0)
    throw Error("invalid AMG partition");
  const auto &local = matrix.local;
  auto diagonal = local.diagonal();
  diagonal.resize(matrix.owned_rows);
  double bound = 0;
  for (Index row = 0; row < diagonal.size(); ++row) {
    double total = 0;
    for (Index entry = local.offsets[row]; entry < local.offsets[row + 1]; ++entry)
      total += std::abs(local.entries[entry]);
    if (!(diagonal[row] > 0) || !std::isfinite(total))
      invalid = true;
    else
      bound = std::max(bound, total / diagonal[row]);
  }
  if (runtime.maximum(invalid) != 0)
    throw Error("distributed AMG requires finite entries and positive diagonal");
  double damping = std::min(2.0 / 3, 4.0 / (3 * runtime.maximum(bound)));
  for (double &value : diagonal)
    value = damping / value;
  return diagonal;
}

std::unique_ptr<BlockJacobi> terminal_inverse(const DistributedSparseMatrix &matrix, Index count,
                                              const Runtime &runtime, Index offset) {
  Vector values(count * count);
  const auto &local = matrix.local;
  Vector ids(local.n);
  for (Index row = 0; row < matrix.owned_rows; ++row)
    ids[row] = static_cast<double>(offset + row);
  runtime.exchange(ids);
  for (Index row = 0; row < matrix.owned_rows; ++row)
    for (Index entry = local.offsets[row]; entry < local.offsets[row + 1]; ++entry)
      values[(offset + row) * count + static_cast<Index>(ids[local.columns[entry]])] +=
          local.entries[entry];
  combine(values, runtime);
  SparseMatrix coarse;
  coarse.n = count;
  coarse.offsets.push_back(0);
  for (Index row = 0; row < count; ++row) {
    for (Index column = 0; column < count; ++column)
      if (double value = values[row * count + column]; value != 0) {
        coarse.columns.push_back(column);
        coarse.entries.push_back(value);
      }
    coarse.offsets.push_back(coarse.entries.size());
  }
  return std::make_unique<BlockJacobi>(coarse, count);
}

// A deterministic priority makes seed selection independent of the partition and row order.
std::uint64_t priority(std::uint64_t id) {
  id = (id ^ (id >> 30)) * 0xbf58476d1ce4e5b9ull;
  id = (id ^ (id >> 27)) * 0x94d049bb133111ebull;
  return id ^ (id >> 31);
}

void aggregate_rows(const DistributedSparseMatrix &fine, const Runtime &runtime, double strength,
                    std::vector<Index> &groups, std::vector<Index> &seeds) {
  const auto &a = fine.local;
  auto key = [&](Index i) { return priority(fine.global_ids[i]); };
  Vector seed(a.n, 1), threshold(fine.owned_rows);
  for (Index i = 0; i < fine.owned_rows; ++i) {
    for (Index p = a.offsets[i]; p < a.offsets[i + 1]; ++p)
      if (a.columns[p] != i)
        threshold[i] = std::max(threshold[i], std::abs(a.entries[p]) * strength);
    for (Index p = a.offsets[i]; p < a.offsets[i + 1]; ++p)
      if (a.entries[p] != 0 && std::abs(a.entries[p]) >= threshold[i] && key(a.columns[p]) > key(i))
        seed[i] = 0;
  }
  runtime.exchange(seed);
  for (Index i = 0; i < fine.owned_rows; ++i) {
    Index best = i;
    double weight = 0;
    if (seed[i] == 0)
      for (Index p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
        Index j = a.columns[p];
        double w = std::abs(a.entries[p]);
        if (seed[j] != 0 && w > 0 && w >= threshold[i] && (w > weight || (w == weight && key(j) > key(best)))) {
          best = j;
          weight = w;
        }
      }
    // Uncovered vertices remain singletons. Every group has exactly one owner.
    if (best == i)
      seeds.push_back(i);
    groups.push_back(best);
  }
}
} // namespace

DistributedAmg::DistributedAmg(DistributedSparseMatrix matrix, const Runtime &runtime,
                               AggregationOptions options)
    : smoothing_steps_(options.smoothing_steps) {
  if (runtime.maximum(options.block_size != 1 || !options.max_levels || !options.coarse_size || !smoothing_steps_ ||
                      !(options.strength > 0 && options.strength <= 1)) != 0)
    throw Error("invalid distributed AMG options");
  for (double value : {static_cast<double>(options.max_levels), static_cast<double>(options.coarse_size),
                       static_cast<double>(smoothing_steps_), options.strength})
    if (runtime.maximum(value) != -runtime.maximum(-value))
      throw Error("inconsistent distributed AMG options");
  Index count = distribute_rows(matrix.owned_rows, runtime).offsets.back();
  if (!count || static_cast<double>(count) >= 0x1p53)
    throw Error("invalid distributed AMG size");
  for (;;) {
    auto halo = level_runtime(runtime, matrix.halo);
    auto weights = smoother(matrix, runtime);
    auto &level = levels_.emplace_back();
    level.matrix = std::move(matrix);
    level.runtime = halo;
    level.smoother = std::move(weights);
    const auto &fine = level.matrix;
    if (count <= options.coarse_size || levels_.size() == options.max_levels)
      break;
    aggregate_rows(fine, *halo, options.strength, level.groups, level.seeds);
    auto layout = distribute_rows(level.seeds.size(), runtime);
    if (layout.offsets.back() == count)
      break;
    count = layout.offsets.back();
    // For P^T each peer needs separate receive slots, even for a shared seed.
    HaloPlan reverse;
    for (const auto &peer : fine.halo.peers) {
      auto &back = reverse.peers.emplace_back(peer.rank, peer.receive_entities, std::vector<Index>{});
      for (Index row : peer.send_entities) {
        back.receive_entities.push_back(fine.local.n + level.incoming.size());
        level.incoming.push_back(row);
      }
    }
    level.reverse = level_runtime(runtime, reverse);
    Vector roots(fine.local.n), ids(fine.local.n);
    for (Index i = 0; i < level.seeds.size(); ++i)
      roots[level.seeds[i]] = static_cast<double>(layout.offsets[runtime.rank()] + i);
    halo->exchange(roots);
    for (Index row = 0; row < fine.owned_rows; ++row)
      ids[row] = roots[level.groups[row]];
    halo->exchange(ids);
    std::vector<SparseContribution> contributions;
    const auto &local = fine.local;
    for (Index row = 0; row < fine.owned_rows; ++row)
      for (Index entry = local.offsets[row]; entry < local.offsets[row + 1]; ++entry)
        contributions.push_back({static_cast<Index>(ids[row]), static_cast<Index>(ids[local.columns[entry]]),
                                 local.entries[entry]});
    matrix = assemble_rows(layout, contributions, {}, runtime).matrix;
  }
  terminal_size_ = count;
  if (count <= 128) {
    const auto &last = levels_.back();
    terminal_offset_ = distribute_rows(last.matrix.owned_rows, runtime).offsets[runtime.rank()];
    terminal_ = terminal_inverse(last.matrix, count, *last.runtime, terminal_offset_);
  }
}

void DistributedAmg::apply(std::span<const double> rhs, std::span<double> solution) const {
  const auto &level = levels_.front();
  if (level.runtime->maximum(rhs.size() != level.matrix.owned_rows || solution.size() != rhs.size()) != 0)
    throw Error("distributed AMG size mismatch");
  cycle(0, rhs, solution);
}

void DistributedAmg::cycle(Index depth, std::span<const double> rhs, std::span<double> solution) const {
  const auto &level = levels_[depth];
  const auto &matrix = level.matrix;
  const auto &runtime = *level.runtime;
  bool last = depth + 1 == levels_.size();
  if (last && terminal_) {
    Vector load(terminal_size_), correction(terminal_size_);
    for (Index row = 0; row < rhs.size(); ++row)
      load[terminal_offset_ + row] = rhs[row];
    combine(load, runtime);
    terminal_->apply(load, correction);
    for (Index row = 0; row < rhs.size(); ++row)
      solution[row] = correction[terminal_offset_ + row];
    return;
  }
  std::ranges::fill(solution, 0.0);
  Vector product(rhs.size());
  auto smooth = [&](Index steps) {
    for (Index step = 0; step < steps; ++step) {
      matrix.apply(solution, product, runtime);
      for (Index row = 0; row < rhs.size(); ++row)
        solution[row] += level.smoother[row] * (rhs[row] - product[row]);
    }
  };
  smooth(last ? 16 : smoothing_steps_);
  if (last)
    return;
  matrix.apply(solution, product, runtime);
  Vector sums(matrix.local.n + level.incoming.size());
  for (Index row = 0; row < rhs.size(); ++row)
    sums[level.groups[row]] += rhs[row] - product[row];
  level.reverse->exchange(sums);
  for (Index i = 0; i < level.incoming.size(); ++i)
    sums[level.incoming[i]] += sums[matrix.local.n + i];
  Vector load(level.seeds.size()), correction(load.size());
  for (Index i = 0; i < load.size(); ++i)
    load[i] = sums[level.seeds[i]];
  cycle(depth + 1, load, correction);
  Vector lifted(matrix.local.n);
  for (Index i = 0; i < correction.size(); ++i)
    lifted[level.seeds[i]] = correction[i];
  runtime.exchange(lifted);
  for (Index row = 0; row < rhs.size(); ++row)
    solution[row] += lifted[level.groups[row]];
  smooth(smoothing_steps_);
}
} // namespace flotelle
