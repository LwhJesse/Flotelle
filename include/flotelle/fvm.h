// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/configuration.h>
#include <flotelle/operator.h>
#include <flotelle/physics.h>
#include <map>
#include <shared_mutex>
#include <utility>

namespace flotelle {
enum class Reconstruction { first_order, muscl, weno5, teno5, weno, teno };
enum class GradientKind { green_gauss, least_squares };
enum class LimiterKind { none, minmod, barth_jespersen, venkatakrishnan };
class UnstructuredReconstruction final : public FaceReconstruction {
public:
  Index required_ghost_layers() const override { return 3; }
  UnstructuredReconstruction(const Mesh &mesh, Reconstruction method);
  Vector reconstruct(const Mesh &mesh, std::span<const double> state, Index components, Index cell,
                     const Face &face, double time, std::span<const Vec3> = {}) const override;
  bool fallback_on_nonphysical() const override { return true; }
  bool use_reconstructed_boundary_state() const override { return true; }

private:
  using Stencil = std::vector<std::pair<Index, Vec3>>;
  void build_stencils(const Mesh &mesh) const;
  const Mesh *mesh_;
  Reconstruction method_;
  mutable std::shared_mutex stencil_mutex_;
  mutable MeshRevision::Token stencil_revision_;
  mutable std::vector<std::vector<Stencil>> stencils_;
};
class GradientLimiter final : public Limiter {
  LimiterKind kind_;
public:
  explicit GradientLimiter(LimiterKind kind) : kind_(kind) {}
  void apply(const Mesh &, std::span<const double>, Index, std::span<Vec3>) const override;
};
enum class BoundaryKind {
  extrapolate,
  dirichlet,
  neumann,
  robin,
  symmetry,
  slip_wall,
  no_slip_wall,
  adiabatic_wall,
  isothermal_wall,
  inlet,
  outlet,
  periodic,
  far_field,
  pressure_outlet,
  characteristic
};
struct BoundaryCondition {
  BoundaryKind kind = BoundaryKind::extrapolate;
  Vector state; // Conservative state for prescribed conditions.
  double temperature = 0;
  double pressure = 0;
  Vec3 wall_velocity{};
};
struct FvmBoundarySpecification final : BoundarySpecification {
  std::map<std::string, BoundaryCondition> conditions;
  std::map<std::string, std::shared_ptr<const BoundaryOperator>> operators;
  bool periodic(const Face &face) const {
    auto found = conditions.find(face.boundary);
    return found != conditions.end() && found->second.kind == BoundaryKind::periodic &&
           !operators.contains(face.boundary);
  }
  FvmBoundarySpecification() = default;
  FvmBoundarySpecification(std::map<std::string, BoundaryCondition> value)
      : conditions(std::move(value)) {}
};
std::unique_ptr<FaceReconstruction> make_reconstruction(Reconstruction method, const ReconstructionContext &);
std::unique_ptr<GradientReconstruction> make_gradient(GradientKind);
struct FvmOptions {
  Reconstruction reconstruction = Reconstruction::first_order;
  GradientKind gradient = GradientKind::least_squares;
  LimiterKind limiter = LimiterKind::barth_jespersen;
  FluxKind flux = FluxKind::rusanov;
  std::shared_ptr<const NumericalFlux> custom_flux;
  std::shared_ptr<const FaceReconstruction> custom_reconstruction;
  std::shared_ptr<const PositivityPreserver> positivity_preserver;
  bool viscous = false;
  std::shared_ptr<const HostExecution> backend;
  std::shared_ptr<const Limiter> gradient_limiter;
  std::shared_ptr<const ShockSensor> shock_sensor;
  std::shared_ptr<const GradientReconstruction> custom_gradient;
};
struct ViscousLoad {
  virtual ~ViscousLoad() = default;
  virtual std::pair<Vec3, Vec3> viscous_load(std::span<const double>, double, const std::string &,
                                             Vec3 origin = {}) const = 0;
};
using TransportFeedback = std::function<TransportCoefficients(const TransportFace &, TransportCoefficients)>;
struct CoupledTransport {
  virtual ~CoupledTransport() = default;
  virtual void residual_with_transport(std::span<const double>, double, std::span<double>,
                                       const TransportFeedback &) const = 0;
  virtual std::pair<Vec3, Vec3> load_with_transport(std::span<const double>, double, const std::string &,
                                                   Vec3, const TransportFeedback &) const = 0;
};
class EulerFvm final : public SpatialOperator, public CellTimeSteps, public StableTimeStep, public ViscousLoad,
                       public CoupledTransport {
public:
  EulerFvm(const Mesh &mesh, const Euler &physics, FvmOptions options = {},
           std::map<std::string, BoundaryCondition> boundaries = {},
           std::map<std::string, std::shared_ptr<const BoundaryOperator>> boundary_operators = {});
  Index size() const override { return mesh_.cells.size() * variables(); }
  Index required_ghost_layers() const override {
    const auto &trace = *options_.custom_reconstruction;
    return std::max<Index>(trace.required_ghost_layers(), options_.viscous || trace.needs_limited_gradients()
        ? 1 + options_.custom_gradient->required_ghost_layers() : 1);
  }
  Index variables() const { return physics_.variables(mesh_.dimension); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;
  void residual_with_transport(std::span<const double> state, double time, std::span<double> out,
                               const TransportFeedback &feedback) const override {
    if (!options_.viscous) throw Error("transport feedback requires viscous fluxes");
    evaluate(state, time, out, {}, false, 0, feedback);
  }
  void conservative_rate(std::span<const double> state, double time, std::span<double> integrated_rate,
                         std::span<Vec3> momentum_flux, double midpoint_interval = 0) const;
  double stable_step(std::span<const double> state, double cfl) const override;
  Vector local_steps(std::span<const double> state, double cfl) const override;
  void local_update(std::span<double> state, std::span<const double> residual, double cfl) const override;
  const Mesh &mesh() const { return mesh_; }
  const auto &boundaries() const { return boundaries_; }
  const Euler &physics() const { return physics_; }
  // Viscous force and moment about an origin that the fluid exerts on a wall boundary.
  std::pair<Vec3, Vec3> viscous_load(std::span<const double> state, double time, const std::string &boundary,
                                     Vec3 origin = {}) const override {
    return load_with_transport(state, time, boundary, origin, {});
  }
  std::pair<Vec3, Vec3> load_with_transport(std::span<const double>, double, const std::string &,
                                           Vec3, const TransportFeedback &) const override;

private:
  void evaluate(std::span<const double> state, double time, std::span<double> out,
                std::span<Vec3> momentum_flux, bool integrated, double midpoint_interval = 0,
                const TransportFeedback &feedback = {}) const;
  Vector boundary_state(const Face &face, std::span<const double> interior, std::span<const double> state,
                        double time) const;
  Vector characteristic_state(std::span<const double> inside, std::span<const double> stream,
                              Vec3 normal) const;
  std::vector<Vec3> viscous_gradients(std::span<const double> state, const std::vector<Vec3> &gradients) const;
  std::vector<Vec3> gradients(std::span<const double> state, double time) const;
  Vector viscous_flux(const Face &face, std::span<const double> left, std::span<const double> right,
                      Vec3 distance, std::span<const Vec3> left_gradients,
                      std::span<const Vec3> right_gradients, std::span<const double> state,
                      const TransportFeedback &) const;
  const Mesh &mesh_;
  const Euler &physics_;
  const ViscousPhysics *viscosity_ = nullptr;
  FvmOptions options_;
  std::map<std::string, BoundaryCondition> boundaries_;
  std::map<std::string, std::shared_ptr<const BoundaryOperator>> boundary_operators_;
};
struct SteadyInfo {
  Index iterations = 0;
  double residual = 0;
  bool converged = false;
};
SteadyInfo solve_steady(const EulerFvm &op, Vector &state, double cfl, double tolerance,
                        Index max_iterations);
Configuration make_fvm_configuration();
} // namespace flotelle
