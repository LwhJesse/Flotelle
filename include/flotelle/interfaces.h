// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <flotelle/constitutive.h>
#include <flotelle/field.h>
#include <flotelle/linear_operator.h>
#include <flotelle/mesh.h>
#include <flotelle/operator.h>

namespace flotelle {
struct Physics {
  virtual ~Physics() = default;
  virtual Index variables(int dimension) const = 0;
  virtual void flux(std::span<const double> u, Vec3 normal, int dimension, std::span<double> out) const = 0;
  virtual double wave_speed(std::span<const double> u, Vec3 normal, int dimension) const = 0;
  virtual bool admissible(std::span<const double> u, int dimension) const = 0;
  virtual void source(std::span<const double>, Vec3, double, int, std::span<double> out) const {
    std::fill(out.begin(), out.end(), 0);
  }
};
struct Zone;
struct CouplingExchange;
struct CouplingResult;
struct ThermalProperties {
  double temperature_density, temperature_energy, cp;
};
struct EquationOfState {
  virtual bool isentropic_inversion() const { return false; }
  virtual bool thermal_derivatives() const { return false; }
  virtual ThermalProperties thermal(double, double) const { throw Error("EOS lacks thermal derivatives"); }
  virtual ~EquationOfState() = default;
  virtual double pressure(double density, double specific_internal_energy) const = 0;
  virtual double temperature(double density, double specific_internal_energy) const = 0;
  virtual double internal_energy(double, double) const { throw Error("EOS lacks pressure inversion"); }
  virtual double energy_at_temperature(double, double) const { throw Error("EOS lacks temperature inversion"); }
  virtual double sound_speed(double, double) const { throw Error("EOS lacks isentropic sound speed"); }
};
struct MultiMaterialAssignment {
  virtual ~MultiMaterialAssignment() = default;
  virtual Index material_at(Index cell) const = 0;
};
struct BoundaryOperator {
  virtual ~BoundaryOperator() = default;
  virtual void state(const Face &, std::span<const double> interior, double time,
                     std::span<double> exterior) const = 0;
};
struct BoundarySpecification {
  virtual ~BoundarySpecification() = default;
};
struct InterfaceOperator {
  virtual ~InterfaceOperator() = default;
  virtual void transfer(const Mesh &, const Field<double> &, const Mesh &, Field<double> &) const = 0;
};
struct CouplingAlgorithm {
  virtual ~CouplingAlgorithm() = default;
  virtual CouplingResult advance(Zone &, Zone &, CouplingExchange &, CouplingExchange &,
                                  double tolerance, Index max_iterations) const = 0;
};
struct BasisFunctions {
  virtual ~BasisFunctions() = default;
  virtual Index size(CellType, int order) const = 0;
  virtual void evaluate(CellType, int order, Vec3 reference, std::span<double> values) const = 0;
};
struct QuadratureRule {
  virtual ~QuadratureRule() = default;
  virtual std::span<const Vec3> points(CellType, int order) const = 0;
  virtual std::span<const double> weights(CellType, int order) const = 0;
};
struct GradientReconstruction {
  virtual ~GradientReconstruction() = default;
  using Exterior = std::function<Vector(const Face &, std::span<const double>)>;
  virtual void compute(const Mesh &, std::span<const double> state, Index components,
                       const Exterior &, std::span<Vec3> gradient) const = 0;
  virtual Index required_ghost_layers() const { return 1; }
};
struct ReconstructionContext {
  const Mesh &mesh;
  std::function<bool(const Face &)> periodic;
  ReconstructionContext(const Mesh &grid, std::function<bool(const Face &)> paired = {})
      : mesh(grid), periodic(std::move(paired)) {}
  operator const Mesh &() const { return mesh; }
};
struct FaceReconstruction {
  virtual ~FaceReconstruction() = default;
  virtual Vector reconstruct(const Mesh &mesh, std::span<const double> state, Index components,
                             Index cell, const Face &face, double time,
                             std::span<const Vec3> gradients = {}) const = 0;
  virtual Index required_ghost_layers() const { return needs_limited_gradients() ? 2 : 1; }
  virtual bool needs_limited_gradients() const { return false; }
  virtual bool fallback_on_nonphysical() const { return false; }
  virtual bool use_reconstructed_boundary_state() const { return false; }
};
struct Limiter {
  virtual ~Limiter() = default;
  virtual void apply(const Mesh &, std::span<const double> state, Index components,
                     std::span<Vec3> gradient) const = 0;
};
struct ShockSensor {
  virtual ~ShockSensor() = default;
  virtual double indicator(const Mesh &, std::span<const double> state, Index components, Index cell) const = 0;
};
struct StageLimiter {
  virtual ~StageLimiter() = default;
  virtual void apply(const SpatialOperator &, std::span<double>, double time) const = 0;
};
struct PositivityPreserver {
  virtual ~PositivityPreserver() = default;
  virtual void enforce(std::span<const double> cell_average, std::span<double> reconstructed) const = 0;
};
struct NumericalFlux {
  virtual ~NumericalFlux() = default;
  virtual Vector evaluate(const Physics &physics, std::span<const double> left,
                          std::span<const double> right, Vec3 normal, int dimension,
                          double mesh_normal_velocity) const = 0;
};
struct SpatialDiscretization : SpatialOperator {
  virtual const Mesh &mesh() const = 0;
};
struct StepTransaction {
  virtual ~StepTransaction() = default;
  virtual void begin() = 0;
  virtual void rollback() noexcept = 0;
  virtual void commit() noexcept = 0;
};
struct TimeStepper {
  // By default advance only mutates the supplied state and time.
  virtual bool has_side_effects() const { return false; }
  virtual StepTransaction *transaction() const { return nullptr; }
  virtual ~TimeStepper() = default;
  virtual void advance(const SpatialOperator &, Vector &state, double &time, double step) const = 0;
  struct Context {
    Vector &state;
    double &time;
    const Vector &previous_state;
    double previous_dt;
    Index completed_steps;
    double dt;
    double cfl;
    const Runtime &runtime = {};
  };
  virtual void advance(const SpatialOperator &op, Context context) const {
    advance(op, context.state, context.time, context.dt);
  }
};
struct LinearSolver {
  virtual ~LinearSolver() = default;
  virtual SolveInfo solve(const LinearOperator &, std::span<const double> rhs, std::span<double> solution,
                          const Preconditioner &) const = 0;
  virtual SolveInfo solve(const LinearOperator &op, std::span<const double> rhs, std::span<double> solution,
                          const Preconditioner &conditioner, double, Index) const {
    return solve(op, rhs, solution, conditioner);
  }
};
struct AdjointOperator {
  virtual ~AdjointOperator() = default;
  virtual void transpose_action(std::span<const double> primal, std::span<const double> adjoint,
                                std::span<double> result) const = 0;
};
struct Sensitivity {
  virtual ~Sensitivity() = default;
  virtual double derivative(std::string_view parameter, std::span<const double> state) const = 0;
};
struct ExternalMeshFormat {
  virtual ~ExternalMeshFormat() = default;
  virtual Mesh read(const std::string &path) const = 0;
  virtual void write(const std::string &path, const Mesh &mesh) const = 0;
};
} // namespace flotelle
