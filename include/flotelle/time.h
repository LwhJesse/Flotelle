// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/interfaces.h>
#include <flotelle/nonlinear.h>

namespace flotelle {
enum class IntegratorKind { explicit_euler, rk2, ssp_rk3, backward_euler, bdf2, pseudo_time, local_time };
struct StepInfo {
  Index nonlinear_iterations = 0;
  double nonlinear_residual = 0;
};
class TimeIntegrator final : public TimeStepper {
public:
  explicit TimeIntegrator(IntegratorKind kind, std::shared_ptr<const NonlinearSolver> solver = {},
                          NonlinearOptions options = {})
      : kind_(kind), solver_(std::move(solver)), options_(std::move(options)) {}
  void advance(const SpatialOperator &op, Vector &state, double &time, double dt) const override {
    step(op, state, time, dt);
  }
  void advance(const SpatialOperator &op, Context context) const override;
  StepInfo step(const SpatialOperator &op, Vector &state, double &time, double dt,
                const Vector *previous = nullptr, double previous_dt = 0) const;
private:
  IntegratorKind kind_;
  std::shared_ptr<const NonlinearSolver> solver_;
  NonlinearOptions options_;
};
struct DirkTableau {
  std::vector<Vector> a;
  Vector b, c;
  void validate() const;
  static DirkTableau sdirk2();
};
class DirkIntegrator final : public TimeStepper {
public:
  explicit DirkIntegrator(DirkTableau tableau, NonlinearOptions nonlinear = {},
                          std::shared_ptr<const NonlinearSolver> solver = {});
  void advance(const SpatialOperator &op, Vector &state, double &time, double step) const override;

private:
  DirkTableau tableau_;
  NonlinearOptions nonlinear_;
  std::shared_ptr<const NonlinearSolver> solver_;
};
struct DualTimeInfo {
  Index iterations = 0;
  double residual = 0;
};
class DualTimeIntegrator {
public:
  DualTimeIntegrator(double pseudo_step, double tolerance, Index max_iterations);
  DualTimeInfo advance(const SpatialOperator &op, Vector &state, double &time, double physical_step,
                       const Vector *previous = nullptr, double previous_step = 0) const;

private:
  double pseudo_step_, tolerance_;
  Index max_iterations_;
};
struct MultirateZone {
  const SpatialOperator &op;
  Vector &state;
  double &time;
  const TimeStepper &stepper;
  Index subcycles = 1;
};
struct WaveformPolicy {
  std::function<Vector(std::span<const Vector>, double)> interpolate;
  std::function<double(Index, double, double)> relaxation;
};
class MultirateIntegrator {
public:
  using BeforeStep = std::function<void(Index zone, double time)>;
  using Coupling = std::function<void(Index zone, double time, std::span<const Vector> states,
                                      std::span<double> rate)>;
  void advance(std::span<const MultirateZone> zones, double macro_step, BeforeStep before_step = {}) const;
  NonlinearInfo advance_coupled(std::span<const MultirateZone> zones, double macro_step,
                                const Coupling &coupling, NonlinearOptions options = {},
                                WaveformPolicy policy = {}) const;
};
} // namespace flotelle
