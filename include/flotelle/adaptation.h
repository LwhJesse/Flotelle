// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/checkpoint.h>
#include <flotelle/registry.h>

namespace flotelle {
enum class AdaptMark { keep, refine, coarsen };
using AdaptIndicator = std::function<AdaptMark(Index cell, Index level)>;
using AdaptationModels = Registry<MeshAdaptation, const Mesh &, AdaptIndicator, Index>;
class CartesianAmr final : public MeshAdaptation {
public:
  using Indicator = AdaptIndicator;
  CartesianAmr(const Mesh &mesh, Indicator mark, Index maximum_level = 12);
  void adapt(Mesh &mesh, std::span<Field<double> *const> fields = {}) override;
  Index level(Index cell) const { return leaves_.at(cell).path.size(); }
  AmrSnapshot snapshot() const;
  static CartesianAmr restore(const Mesh &current, AmrSnapshot snapshot, Indicator mark,
                              Index maximum_level = 12);

private:
  struct Leaf {
    Index root;
    std::vector<Index> path;
  };
  Mesh rebuild(const std::vector<Leaf> &leaves) const;
  Mesh roots_;
  Indicator mark_;
  Index maximum_level_;
  std::vector<Leaf> leaves_;
};

// Coincident domains with convex cells and planar faces. Transfer all cell histories together.
void remesh_conservative(Mesh &mesh, Mesh replacement, std::span<Field<double> *const> fields);

void remesh_cartesian(Mesh &mesh, const std::array<Vector, 3> &coordinates,
                      std::span<Field<double> *const> fields = {});
} // namespace flotelle
