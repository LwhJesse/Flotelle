// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/transport.h>
#include <flotelle/registry.h>

namespace flotelle {
struct MassActionReaction {
  std::vector<Index> reactants, products;
  double rate = 0;
};
// Cell-local species concentrations, ordered [cell][species].
struct ReactionModel : SpatialOperator, StableTimeStep {
  virtual Index species() const = 0;
};
using ReactionModels = Registry<ReactionModel, Index, std::vector<double>, std::vector<MassActionReaction>>;
class ReactionNetwork final : public ReactionModel {
public:
  ReactionNetwork(Index cells, std::vector<double> species_masses,
                  std::vector<MassActionReaction> reactions);
  Index size() const override { return cells_ * masses_.size(); }
  Index species() const override { return masses_.size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;
  double stable_step(std::span<const double> state, double cfl) const override;

private:
  Index cells_;
  std::vector<double> masses_;
  std::vector<MassActionReaction> reactions_;
};
// AoS species transport and local reactions on the same cell mesh.
class ReactiveTransport final : public SpatialOperator {
public:
  ReactiveTransport(const Mesh &mesh, ReactionNetwork network, ScalarTransport::Velocity velocity,
                    std::vector<double> diffusivities,
                    std::map<std::string, ScalarBoundary> boundaries = {});
  ReactiveTransport(const Mesh &, std::shared_ptr<const ReactionModel>, ScalarTransport::Velocity,
                    std::vector<double>, std::map<std::string, ScalarBoundary> = {});
  Index size() const override { return network_->size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;

private:
  std::shared_ptr<const ReactionModel> network_;
  std::vector<ScalarTransport> transport_;
};
} // namespace flotelle
