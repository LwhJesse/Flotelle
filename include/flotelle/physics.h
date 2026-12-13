// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <flotelle/interfaces.h>
#include <flotelle/mesh.h>
#include <flotelle/registry.h>

namespace flotelle {
struct Material {
  virtual ~Material() = default;
};
struct IdealGas final : Material, EquationOfState {
  double gamma = 1.4, gas_constant = 287.05;
  void validate() const {
    if (gamma <= 1 || gas_constant <= 0)
      throw Error("invalid ideal gas parameters");
  }
  bool isentropic_inversion() const override { return true; }
  bool thermal_derivatives() const override { return true; }
  ThermalProperties thermal(double, double) const override { return {0, 1 / cv(), cp()}; }
  double cv() const { return gas_constant / (gamma - 1); }
  double cp() const { return gamma * cv(); }
  double internal_energy(double density, double pressure_value) const override {
    return pressure_value / ((gamma - 1) * density);
  }
  double energy_at_temperature(double, double temperature_value) const override {
    if (!(temperature_value > 0 && std::isfinite(temperature_value)))
      throw Error("invalid ideal gas temperature");
    return cv() * temperature_value;
  }
  double sound_speed(double density, double energy) const override {
    return std::sqrt(gamma * pressure(density, energy) / density);
  }
  double pressure(double density, double specific_internal_energy) const override {
    return (gamma - 1) * density * specific_internal_energy;
  }
  double temperature(double, double specific_internal_energy) const override {
    return specific_internal_energy / cv();
  }
};
struct NewtonianFluid final : SmallStrainModel {
  double viscosity = 1;
  Index stress_components(int dimension) const override { return dimension == 2 ? 3 : 6; }
  void stress(std::span<const double> strain, std::span<double> result, ConstitutiveState &) const override {
    if (strain.size() != result.size() || (strain.size() != 3 && strain.size() != 6))
      throw Error("Newtonian strain size mismatch");
    double trace = strain.size() == 3 ? strain[0] + strain[1] : strain[0] + strain[1] + strain[2];
    for (Index i = 0; i < strain.size(); ++i)
      result[i] = 2 * viscosity * strain[i];
    for (Index i = 0; i < (strain.size() == 3 ? 2 : 3); ++i)
      result[i] -= 2 * viscosity * trace / 3;
  }
};
struct LinearElasticity final : SmallStrainModel {
  bool linear_elastic() const override { return true; }
  double young = 1, poisson = 0.3;
  Index stress_components(int dimension) const override { return dimension == 2 ? 3 : 6; }
  void stress(std::span<const double> strain, std::span<double> result, ConstitutiveState &) const override {
    if (strain.size() != result.size() || (strain.size() != 3 && strain.size() != 6) || !std::isfinite(young + poisson) || young <= 0 ||
        poisson <= -1 || poisson >= 0.5)
      throw Error("invalid elasticity parameters");
    double mu = young / (2 * (1 + poisson)), lambda = young * poisson / ((1 + poisson) * (1 - 2 * poisson));
    double trace = strain.size() == 3 ? strain[0] + strain[1] : strain[0] + strain[1] + strain[2];
    for (Index i = 0; i < strain.size(); ++i)
      result[i] = 2 * mu * strain[i];
    for (Index i = 0; i < (strain.size() == 3 ? 2 : 3); ++i)
      result[i] += lambda * trace;
  }
};
struct TransportModel {
  virtual ~TransportModel() = default;
  virtual double viscosity(double temperature) const = 0;
  virtual double conductivity(double temperature, double cp) const = 0;
};
struct TransportCoefficients {
  double viscosity, conductivity;
};
struct TransportFace {
  const Face &face;
  std::span<const double> left, right;
  double temperature, cp;
  std::span<const Vec3> velocity_gradient;
  Vec3 temperature_gradient;
};
struct TurbulenceModel {
  virtual ~TurbulenceModel() = default;
  virtual TransportCoefficients correction(const TransportFace &, TransportCoefficients molecular) const = 0;
};
using TransportModels = Registry<TransportModel>;
using TurbulenceModels = Registry<TurbulenceModel>;
struct ViscousPhysics {
  virtual ~ViscousPhysics() = default;
  virtual TransportCoefficients coefficients(const TransportFace &) const = 0;
};
struct Sutherland final : TransportModel {
  double mu_ref = 1.716e-5, t_ref = 273.15, s = 110.4, prandtl = 0.72;
  double viscosity(double t) const override {
    if (mu_ref <= 0 || t_ref <= 0 || s < 0 || prandtl <= 0)
      throw Error("invalid Sutherland parameters");
    if (t <= 0)
      throw Error("nonpositive temperature");
    return mu_ref * std::pow(t / t_ref, 1.5) * (t_ref + s) / (t + s);
  }
  double conductivity(double t, double cp) const override { return viscosity(t) * cp / prandtl; }
};
struct ConstantTransport final : TransportModel {
  double dynamic_viscosity = 1, thermal_conductivity = 0;
  double viscosity(double) const override {
    if (!std::isfinite(dynamic_viscosity) || dynamic_viscosity < 0)
      throw Error("invalid constant viscosity");
    return dynamic_viscosity;
  }
  double conductivity(double, double) const override {
    if (!std::isfinite(thermal_conductivity) || thermal_conductivity < 0)
      throw Error("invalid constant conductivity");
    return thermal_conductivity;
  }
};
struct ConservativeLayout {
  std::string identity;
  Index density, energy;
  std::vector<Index> momentum;
  void validate(Index width, int dimension, const std::string &expected) const {
    if (identity.empty() || identity != expected || momentum.size() != Index(dimension))
      throw Error("compressible layout identity or dimension mismatch");
    std::vector<bool> used(width);
    auto claim = [&](Index slot) {
      if (slot >= width || used[slot])
        throw Error("invalid or duplicate conservative layout index");
      used[slot] = true;
    };
    claim(density);
    claim(energy);
    for (auto slot : momentum)
      claim(slot);
  }
};
struct CompressiblePhysics : Physics {
  virtual ConservativeLayout layout(int dimension) const = 0;
  virtual Vector conservative(double, Vec3, double, int) const = 0;
  virtual double pressure(std::span<const double>, int) const = 0;
  virtual double sound_speed(std::span<const double>, int) const = 0;
  virtual double heat_capacity_ratio() const { throw Error("constant heat capacity ratio unavailable"); }
};
struct Euler : CompressiblePhysics {
  ConservativeLayout layout(int d) const override {
    ConservativeLayout result{"euler_conservative", 0, Index(d + 1), {}};
    for (int i = 1; i <= d; ++i)
      result.momentum.push_back(Index(i));
    return result;
  }
  double heat_capacity_ratio() const override {
    if (!ideal())
      throw Error("constant heat capacity ratio unavailable");
    return gas.gamma;
  }
  explicit Euler(IdealGas material = {}) : gas(material) { gas.validate(); }
  explicit Euler(std::shared_ptr<const EquationOfState> material) : custom_eos_(std::move(material)) {
    if (!custom_eos_)
      throw Error("null Euler equation of state");
  }
  bool ideal() const { return !custom_eos_; }
  const EquationOfState &eos() const { return custom_eos_ ? *custom_eos_ : gas; }
  IdealGas gas;
  Index variables(int dimension) const override { return static_cast<Index>(dimension + 2); }
  double pressure(std::span<const double> u, int dimension) const override;
  double temperature(std::span<const double> u, int dimension) const;
  double sound_speed(std::span<const double> u, int dimension) const override;
  Vector conservative(double density, Vec3 velocity, double pressure, int dimension) const override;
  void flux(std::span<const double> u, Vec3 normal, int dimension, std::span<double> out) const override;
  double wave_speed(std::span<const double> u, Vec3 normal, int dimension) const override;
  bool admissible(std::span<const double> u, int dimension) const override;

private:
  std::shared_ptr<const EquationOfState> custom_eos_;
};
struct NavierStokes : Euler, ViscousPhysics {
  // The inviscid interface is inherited; FVM adds viscous face fluxes.
  template <class T>
  explicit NavierStokes(std::shared_ptr<T> material,
                        std::shared_ptr<const TransportModel> model = std::make_shared<Sutherland>())
      : Euler(std::move(material)), transport(std::move(model)) {}
  explicit NavierStokes(IdealGas material = {},
                        std::shared_ptr<const TransportModel> model = std::make_shared<Sutherland>())
      : Euler(material), transport(std::move(model)) {}
  std::shared_ptr<const TransportModel> transport;
  std::shared_ptr<const TurbulenceModel> turbulence;
  TransportCoefficients coefficients(const TransportFace &f) const override {
    if (!transport) throw Error("missing transport model");
    TransportCoefficients result{transport->viscosity(f.temperature), transport->conductivity(f.temperature, f.cp)};
    if (turbulence) {
      auto extra = turbulence->correction(f, result);
      result.viscosity += extra.viscosity;
      result.conductivity += extra.conductivity;
    }
    return result;
  }
};
enum class FluxKind { rusanov, roe, hllc, ausm_plus_up };
struct EulerNumericalFlux : NumericalFlux {
  virtual ~EulerNumericalFlux() = default;
  Vector evaluate(const Physics &physics, std::span<const double> left, std::span<const double> right,
                  Vec3 normal, int dimension, double mesh_normal_velocity) const override {
    auto *euler = dynamic_cast<const Euler *>(&physics);
    if (!euler) throw Error("Euler flux requires Euler-compatible physics");
    return evaluate(*euler, left, right, normal, dimension, mesh_normal_velocity);
  }
  virtual Vector evaluate(const Euler &physics, std::span<const double> left, std::span<const double> right,
                          Vec3 normal, int dimension, double mesh_normal_velocity) const = 0;
};
std::unique_ptr<NumericalFlux> make_numerical_flux(FluxKind kind);
Vector numerical_flux(const Euler &physics, FluxKind kind, std::span<const double> left,
                      std::span<const double> right, Vec3 normal, int dimension,
                      double mesh_normal_velocity = 0);
} // namespace flotelle
