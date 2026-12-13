// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/kinematics.h>
#include <flotelle/physics.h>
#include <limits>
#include <optional>

namespace flotelle {
struct VanDerWaalsGas final : Material, EquationOfState {
  double gas_constant = 1, heat_capacity = 1, attraction = 0, excluded_volume = 0;
  bool isentropic_inversion() const override { return true; }
  bool thermal_derivatives() const override { return true; }
  ThermalProperties thermal(double rho, double energy) const override {
    double free = 1 - excluded_volume * rho;
    double stability = 1 - 2 * attraction * rho * free * free / (gas_constant * temperature(rho, energy));
    if (!(stability > 0))
      throw Error("unstable van der Waals heat capacity");
    return {attraction / heat_capacity, 1 / heat_capacity, heat_capacity + gas_constant / stability};
  }
  double temperature(double density, double energy) const override {
    if (!(density > 0 && std::isfinite(density) && std::isfinite(energy) && gas_constant > 0 &&
          std::isfinite(gas_constant) && heat_capacity > 0 && std::isfinite(heat_capacity) &&
          attraction >= 0 && excluded_volume >= 0 && density * excluded_volume < 1))
      throw Error("invalid van der Waals state");
    double result = (energy + attraction * density) / heat_capacity;
    if (!(result > 0 && std::isfinite(result)))
      throw Error("invalid van der Waals temperature");
    return result;
  }
  double internal_energy(double density, double pressure_value) const override {
    if (!(density > 0 && pressure_value > 0 && gas_constant > 0 && heat_capacity > 0))
      throw Error("invalid van der Waals primitive state");
    double energy = heat_capacity * (pressure_value + attraction * density * density) *
                        (1 - excluded_volume * density) / (gas_constant * density) - attraction * density;
    temperature(density, energy);
    return energy;
  }
  double energy_at_temperature(double density, double temperature_value) const override {
    if (!(density > 0 && std::isfinite(density) && temperature_value > 0 &&
          std::isfinite(temperature_value)))
      throw Error("invalid van der Waals temperature state");
    double energy = heat_capacity * temperature_value - attraction * density;
    temperature(density, energy);
    return energy;
  }
  double sound_speed(double density, double energy) const override {
    double free_volume = 1 - excluded_volume * density;
    double squared = (1 + gas_constant / heat_capacity) * gas_constant * temperature(density, energy) /
                         (free_volume * free_volume) - 2 * attraction * density;
    if (!(squared > 0 && std::isfinite(squared)))
      throw Error("nonhyperbolic van der Waals state");
    return std::sqrt(squared);
  }
  double pressure(double density, double energy) const override {
    double result = gas_constant * density * temperature(density, energy) / (1 - excluded_volume * density) -
                    attraction * density * density;
    if (!std::isfinite(result))
      throw Error("nonfinite van der Waals pressure");
    return result;
  }
};

struct NeoHookean final : Material, ConstitutiveModel {
  std::string stress_name() const override { return "first_piola"; }
  Tensor3 response(const Kinematics &motion, double, ConstitutiveState &) const override {
    return first_piola(motion.deformation_gradient());
  }
  double shear = 1, lambda = 1;
  double log_volume(const Tensor3 &deformation) const {
    double volume = determinant(deformation);
    if (!(shear > 0 && std::isfinite(shear) && lambda >= 0 && std::isfinite(lambda) && volume > 0 &&
          std::isfinite(volume)))
      throw Error("invalid neo-Hookean parameters or deformation");
    return std::log(volume);
  }
  double energy_density(const Tensor3 &deformation) const {
    double logarithm = log_volume(deformation);
    double trace = 0;
    for (auto row : deformation)
      trace += dot(row, row);
    double energy = 0.5 * shear * (trace - 3 - 2 * logarithm) + 0.5 * lambda * logarithm * logarithm;
    if (!std::isfinite(energy))
      throw Error("nonfinite neo-Hookean energy");
    return energy;
  }
  Tensor3 first_piola(const Tensor3 &deformation) const {
    double scale = (lambda * log_volume(deformation) - shear) / determinant(deformation);
    Tensor3 result;
    for (Index axis = 0; axis < 3; ++axis) {
      result[axis] = shear * deformation[axis] +
                     scale * cross(deformation[(axis + 1) % 3], deformation[(axis + 2) % 3]);
      for (double value : result[axis])
        if (!std::isfinite(value))
          throw Error("nonfinite neo-Hookean stress");
    }
    return result;
  }
};

struct J2Plasticity final : Material, SmallStrainModel {
  std::pair<std::string, Index> history_layout() const override { return {"j2_history", 7}; }
  void validate_history(std::span<const double> values) const override {
    if (values.size() != 7 || values[6] < 0) throw Error("invalid equivalent plastic strain");
  }
  double shear = 1, bulk = 1, yield = 1, hardening = 0;
  Index stress_components(int dimension) const override {
    if (dimension != 2 && dimension != 3)
      throw Error("J2 plasticity requires two or three dimensions");
    return dimension == 2 ? 3 : 6;
  }
  void stress(std::span<const double> strain, std::span<double> result, ConstitutiveState &state) const override {
    if (strain.size() != result.size() || (strain.size() != 3 && strain.size() != 6) ||
        !(shear > 0 && bulk > 0 && yield > 0 && hardening >= 0 && std::isfinite(shear + bulk + yield + hardening)))
      throw Error("invalid J2 strain or material");
    Vector history = state.internal_variables;
    if (history.empty())
      history.resize(7);
    if (history.size() != 7 || history[6] < 0 ||
        !std::ranges::all_of(history, [](double value) { return std::isfinite(value); }))
      throw Error("invalid J2 history");
    std::array<double, 6> elastic{};
    if (strain.size() == 3)
      elastic = {strain[0], strain[1], 0, strain[2], 0, 0};
    else
      std::copy(strain.begin(), strain.end(), elastic.begin());
    for (Index component = 0; component < 6; ++component)
      elastic[component] -= history[component];
    double trace = elastic[0] + elastic[1] + elastic[2];
    std::array<double, 6> deviator{};
    double squared = 0;
    for (Index component = 0; component < 6; ++component) {
      double value = 2 * shear * (elastic[component] - (component < 3 ? trace / 3 : 0));
      deviator[component] = value;
      squared += (component < 3 ? 1 : 2) * value * value;
    }
    double equivalent = std::sqrt(1.5 * squared);
    if (!std::isfinite(equivalent) || !std::isfinite(bulk * trace))
      throw Error("invalid J2 trial stress");
    double excess = equivalent - yield - hardening * history[6];
    if (excess > 0) {
      double increment = excess / (3 * shear + hardening);
      for (Index component = 0; component < 6; ++component) {
        double plastic = 1.5 * increment * deviator[component] / equivalent;
        history[component] += plastic;
        deviator[component] -= 2 * shear * plastic;
      }
      history[6] += increment;
    }
    for (Index axis = 0; axis < 3; ++axis)
      deviator[axis] += bulk * trace;
    std::copy_n(deviator.begin(), result.size(), result.begin());
    if (strain.size() == 3)
      result[2] = deviator[3];
    state.internal_variables = std::move(history);
  }
};

struct MaxwellSolid final : Material, ConstitutiveModel {
  std::pair<std::string, Index> history_layout() const override { return {"maxwell_history", 9}; }
  void validate_history(std::span<const double> v) const override {
    if (v.size() != 9 || v[1] != v[3] || v[2] != v[6] || v[5] != v[7])
      throw Error("asymmetric Maxwell history");
  }
  Tensor3 response(const Kinematics &motion, double dt, ConstitutiveState &state) const override {
    return advance(motion.small_strain(), dt, state);
  }
  double shear = 1, bulk = 1, relaxation_time = 1;
  Tensor3 advance(const Tensor3 &total_strain, double dt, ConstitutiveState &state) const {
    if (!(dt > 0 && shear > 0 && bulk > 0 && relaxation_time > 0 &&
          std::isfinite(dt + shear + bulk + relaxation_time)))
      throw Error("invalid Maxwell parameters or time step");
    Vector history = state.internal_variables;
    if (history.empty())
      history.resize(9);
    if (history.size() != 9)
      throw Error("invalid Maxwell history size");
    double trace = total_strain[0][0] + total_strain[1][1] + total_strain[2][2];
    double fraction = -std::expm1(-dt / relaxation_time);
    double decay = std::exp(-dt / relaxation_time);
    Tensor3 stress{};
    for (Index row = 0; row < 3; ++row)
      for (Index column = 0; column < 3; ++column) {
        if (std::abs(total_strain[row][column] - total_strain[column][row]) > 1e-12)
          throw Error("Maxwell strain must be symmetric");
        double deviator = total_strain[row][column] - (row == column ? trace / 3 : 0);
        double &viscous = history[3 * row + column];
        double difference = deviator - viscous;
        viscous += fraction * difference;
        stress[row][column] = 2 * shear * decay * difference + (row == column ? bulk * trace : 0);
        if (!std::isfinite(stress[row][column]) || !std::isfinite(viscous))
          throw Error("nonfinite Maxwell stress");
      }
    state.internal_variables = std::move(history);
    return stress;
  }
};

class MaterialTable final : public MultiMaterialAssignment {
public:
  explicit MaterialTable(Index cells) : assignment_(cells, unassigned()) {}
  Index add(std::shared_ptr<const Material> material) {
    if (!material)
      throw Error("null material");
    Index id = materials_.size();
    materials_.push_back(std::move(material));
    return id;
  }
  void assign(Index cell, Index material) {
    if (material >= materials_.size())
      throw Error("material id out of range");
    assignment_.at(cell) = material;
  }
  Index material_at(Index cell) const override {
    Index id = assignment_.at(cell);
    if (id == unassigned())
      throw Error("cell has no material");
    return id;
  }
  const Material &at(Index cell) const { return *materials_.at(material_at(cell)); }
  template <class T> const T &as(Index cell) const {
    auto *typed = dynamic_cast<const T *>(&at(cell));
    if (!typed)
      throw Error("cell material type mismatch");
    return *typed;
  }
  void validate() const {
    for (Index cell = 0; cell < assignment_.size(); ++cell)
      material_at(cell);
  }
  Index cells() const { return assignment_.size(); }
  Index materials() const { return materials_.size(); }

private:
  static constexpr Index unassigned() { return std::numeric_limits<Index>::max(); }
  std::vector<std::shared_ptr<const Material>> materials_;
  std::vector<Index> assignment_;
};
} // namespace flotelle
