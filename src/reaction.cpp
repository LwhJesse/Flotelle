// SPDX-License-Identifier: MIT
#include <flotelle/reaction.h>
#include <algorithm>
#include <limits>

namespace flotelle {
ReactionNetwork::ReactionNetwork(Index cells, std::vector<double> species_masses,
                                 std::vector<MassActionReaction> reactions)
    : cells_(cells), masses_(std::move(species_masses)), reactions_(std::move(reactions)) {
  if (!cells_ || masses_.empty() || !std::ranges::all_of(masses_, [](double mass) {
        return mass > 0 && std::isfinite(mass);
      }))
    throw Error("invalid reaction network dimensions or species mass");
  for (const auto &reaction : reactions_) {
    if (reaction.reactants.size() != species() || reaction.products.size() != species() ||
        !(reaction.rate >= 0 && std::isfinite(reaction.rate)))
      throw Error("invalid mass action reaction");
    double balance = 0, scale = 0;
    bool consumed = false;
    for (Index s = 0; s < species(); ++s) {
      if (reaction.reactants[s] > 16 || reaction.products[s] > 16)
        throw Error("reaction order exceeds supported limit");
      balance += masses_[s] * static_cast<double>(reaction.products[s]) -
                 masses_[s] * static_cast<double>(reaction.reactants[s]);
      scale += masses_[s] * static_cast<double>(reaction.products[s] + reaction.reactants[s]);
      consumed |= reaction.reactants[s] != 0;
    }
    if (!consumed || std::abs(balance) > 1e-12 * scale)
      throw Error("reaction does not conserve species mass");
  }
}

void ReactionNetwork::residual(std::span<const double> state, double,
                               std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("reaction state size mismatch");
  std::fill(out.begin(), out.end(), 0);
  for (Index cell = 0; cell < cells_; ++cell) {
    auto concentrations = state.subspan(cell * species(), species());
    for (double value : concentrations)
      if (!(value >= 0 && std::isfinite(value)))
        throw Error("invalid species concentration");
    for (const auto &reaction : reactions_) {
      double progress = reaction.rate;
      for (Index s = 0; s < species(); ++s)
        if (reaction.reactants[s])
          progress *= std::pow(concentrations[s], static_cast<double>(reaction.reactants[s]));
      if (!std::isfinite(progress))
        throw Error("nonfinite reaction rate");
      for (Index s = 0; s < species(); ++s)
        out[cell * species() + s] += progress *
            (static_cast<double>(reaction.products[s]) - static_cast<double>(reaction.reactants[s]));
    }
  }
}

double ReactionNetwork::stable_step(std::span<const double> state, double cfl) const {
  if (!(cfl > 0 && std::isfinite(cfl)))
    throw Error("invalid reaction CFL");
  Vector checked(size()), destruction(size());
  residual(state, 0, checked);
  double maximum = 0;
  for (Index cell = 0; cell < cells_; ++cell) {
    for (const auto &reaction : reactions_) {
      double progress = reaction.rate;
      for (Index s = 0; s < species(); ++s)
        if (reaction.reactants[s])
          progress *= std::pow(state[cell * species() + s], static_cast<double>(reaction.reactants[s]));
      for (Index s = 0; s < species(); ++s)
        if (reaction.reactants[s] > reaction.products[s])
          destruction[cell * species() + s] +=
              progress * static_cast<double>(reaction.reactants[s] - reaction.products[s]);
    }
    for (Index s = 0; s < species(); ++s) {
      Index entry = cell * species() + s;
      if (destruction[entry] > 0 && state[entry] > 0)
        maximum = std::max(maximum, destruction[entry] / state[entry]);
    }
  }
  return maximum == 0 ? std::numeric_limits<double>::infinity() : cfl / maximum;
}

ReactiveTransport::ReactiveTransport(const Mesh &mesh, ReactionNetwork network,
                                     ScalarTransport::Velocity velocity,
                                     std::vector<double> diffusivities,
                                     std::map<std::string, ScalarBoundary> boundaries)
    : ReactiveTransport(mesh, std::make_shared<ReactionNetwork>(std::move(network)), std::move(velocity),
                        std::move(diffusivities), std::move(boundaries)) {}
ReactiveTransport::ReactiveTransport(const Mesh &mesh, std::shared_ptr<const ReactionModel> network,
                                     ScalarTransport::Velocity velocity, std::vector<double> diffusivities,
                                     std::map<std::string, ScalarBoundary> boundaries)
    : network_(std::move(network)) {
  if (!network_ || !network_->species()) throw Error("invalid reaction model");
  if (network_->size() != mesh.cells.size() * network_->species() ||
      diffusivities.size() != network_->species())
    throw Error("reactive transport layout mismatch");
  for (double diffusion : diffusivities)
    transport_.emplace_back(mesh, velocity, diffusion, ScalarTransport::Source{}, boundaries);
}

void ReactiveTransport::residual(std::span<const double> state, double time,
                                 std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("reactive transport state size mismatch");
  network_->residual(state, time, out);
  Index species = network_->species(), cells = size() / species;
  Vector values(cells), rate(cells);
  for (Index s = 0; s < species; ++s) {
    for (Index cell = 0; cell < cells; ++cell)
      values[cell] = state[cell * species + s];
    transport_[s].residual(values, time, rate);
    for (Index cell = 0; cell < cells; ++cell)
      out[cell * species + s] += rate[cell];
  }
}
} // namespace flotelle
