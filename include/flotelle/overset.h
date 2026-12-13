// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/field.h>
#include <flotelle/mesh.h>
#include <flotelle/operator.h>
#include <flotelle/registry.h>

namespace flotelle {
using OversetMask = std::function<OversetRole(const Cell &)>;
using OversetConnections = Registry<OversetConnectivity, const Mesh &, OversetMask, OversetMask>;
class CartesianOverset final : public OversetConnectivity {
public:
  using Mask = OversetMask;
  CartesianOverset(const Mesh &patch, Mask background_mask, Mask patch_mask);
  void update(Mesh &background) override;
  std::span<const OversetRole> roles(Index grid) const override { check(); return roles_.at(grid); }
  void synchronize(Field<> &background, Field<> &patch) const;
  // Supply physical integration volumes (zero for holes, split overlaps between grids).
  void synchronize_conservative(Field<> &background, Field<> &patch,
                                std::array<std::span<const double>, 2> volumes) const;
  void synchronize(std::span<double> state, Index components) const override;

private:
  const Mesh &patch_;
  MeshRevision::Token background_revision_, patch_revision_;
  void check() const { background_revision_.check(); patch_revision_.check(); }
  std::array<Mask, 2> masks_;
  std::array<std::vector<OversetRole>, 2> roles_;
  using Stencil = std::vector<std::pair<Index, double>>;
  std::array<std::map<Index, Stencil>, 2> stencils_;
  void interpolate(Index components, const auto &value) const;
};

class OversetOperator final : public SpatialOperator {
public:
  OversetOperator(const OversetConnectivity &connection, const SpatialOperator &background,
                  const SpatialOperator &patch, Index components);
  Index size() const override { return grids_[0]->size() + grids_[1]->size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;

private:
  const OversetConnectivity &connection_;
  std::array<const SpatialOperator *, 2> grids_;
  Index components_;
};
} // namespace flotelle
