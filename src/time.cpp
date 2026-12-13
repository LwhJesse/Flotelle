// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/time.h>
#include <numbers>

namespace flotelle {
namespace {
struct StageProblem final : NonlinearProblem {
  const SpatialOperator &op;
  const Vector &rhs;
  double time, factor;
  StageProblem(const SpatialOperator &operator_ref, const Vector &base, double at, double scale)
      : op(operator_ref), rhs(base), time(at), factor(scale) {}
  Linearization linearization(std::span<const double> state) const override {
    return {&op, state, time, factor};
  }
  Index size() const override { return rhs.size(); }
  void residual(std::span<const double> x, std::span<double> out) const override {
    Vector rate(x.size());
    op.residual(x, time, rate);
    for (Index i = 0; i < x.size(); ++i)
      out[i] = x[i] - rhs[i] - factor * rate[i];
  }
  void fixed_point(std::span<const double> state, std::span<double> out) const override {
    op.residual(state, time, out);
    for (Index index = 0; index < state.size(); ++index) out[index] = rhs[index] + factor * out[index];
  }
};
}
void TimeIntegrator::advance(const SpatialOperator &op, Context context) const {
  if (kind_ == IntegratorKind::bdf2 && !context.completed_steps) {
    TimeIntegrator(IntegratorKind::backward_euler, solver_, options_).step(op, context.state, context.time, context.dt);
    return;
  }
  step(op, context.state, context.time, kind_ == IntegratorKind::local_time ? context.cfl : context.dt,
       &context.previous_state, context.previous_dt);
}
StepInfo TimeIntegrator::step(const SpatialOperator &op, Vector &state, double &time, double dt,
                              const Vector *previous, double previous_dt) const {
  if (dt <= 0 || state.size() != op.size())
    throw Error("invalid time step");
  Index n = state.size();
  Vector original = state, r(n), stage(n);
  auto eval = [&](const Vector &u, double t, Vector &output) { op.residual(u, t, output); };
  if (kind_ == IntegratorKind::local_time) {
    auto *local = dynamic_cast<const LocalTimeStep *>(&op);
    if (!local)
      throw Error("operator does not provide local time stepping");
    eval(state, time, r);
    local->local_update(state, r, dt);
    return {};
  }
  if (kind_ == IntegratorKind::explicit_euler || kind_ == IntegratorKind::pseudo_time) {
    eval(state, time, r);
    for (Index i = 0; i < n; ++i)
      state[i] += dt * r[i];
    time += dt;
    return {};
  }
  if (kind_ == IntegratorKind::rk2) {
    eval(state, time, r);
    for (Index i = 0; i < n; ++i)
      stage[i] = state[i] + dt * r[i];
    eval(stage, time + dt, r);
    for (Index i = 0; i < n; ++i)
      state[i] = 0.5 * (original[i] + stage[i] + dt * r[i]);
    time += dt;
    return {};
  }
  if (kind_ == IntegratorKind::ssp_rk3) {
    op.after_stage(state, time);
    original = state;
    eval(state, time, r);
    for (Index i = 0; i < n; ++i)
      stage[i] = state[i] + dt * r[i];
    op.after_stage(stage, time + dt);
    eval(stage, time + dt, r);
    for (Index i = 0; i < n; ++i)
      stage[i] = 0.75 * original[i] + 0.25 * (stage[i] + dt * r[i]);
    op.after_stage(stage, time + 0.5 * dt);
    eval(stage, time + 0.5 * dt, r);
    for (Index i = 0; i < n; ++i)
      state[i] = (original[i] + 2 * (stage[i] + dt * r[i])) / 3;
    op.after_stage(state, time + dt);
    time += dt;
    return {};
  }
  if (kind_ == IntegratorKind::bdf2 && (!previous || previous->size() != n))
    throw Error("BDF2 requires previous state");
  double ratio = previous_dt > 0 ? dt / previous_dt : 1.0;
  double a0 = kind_ == IntegratorKind::bdf2 ? (1 + 2 * ratio) / (1 + ratio) : 1.0;
  double a1 = kind_ == IntegratorKind::bdf2 ? 1 + ratio : 1.0;
  double a2 = kind_ == IntegratorKind::bdf2 ? ratio * ratio / (1 + ratio) : 0.0;
  double beta = 1.0 / a0;
  Vector base = original;
  if (kind_ == IntegratorKind::bdf2)
    for (Index index = 0; index < n; ++index)
      base[index] = (a1 * original[index] - a2 * (*previous)[index]) / a0;
  StageProblem problem(op, base, time + dt, beta * dt);
  auto controls = options_;
  controls.max_iterations = 20;
  controls.line_search_trials = 16;
  controls.linear_tolerance = [](double residual) { return std::min(1e-6, 0.01 * residual); };
  auto info = solver_ ? solver_->solve(problem, state, controls) : newton(problem, state, controls);
  if (!info.converged) throw Error("implicit nonlinear solve failed");
  time += dt;
  return {info.iterations, info.residual};
}
void DirkTableau::validate() const {
  Index stages = b.size();
  if (stages == 0 || a.size() != stages || c.size() != stages)
    throw Error("invalid DIRK tableau dimensions");
  double sum_b = 0;
  for (Index i = 0; i < stages; ++i) {
    if (a[i].size() != stages || !std::isfinite(b[i]) || !std::isfinite(c[i]))
      throw Error("invalid DIRK tableau coefficients");
    double row_sum = 0;
    for (Index j = 0; j < stages; ++j) {
      if (!std::isfinite(a[i][j]) || (j > i && std::abs(a[i][j]) > 1e-14) || (i == j && a[i][j] < 0))
        throw Error("DIRK tableau must be lower triangular with nonnegative diagonal");
      row_sum += a[i][j];
    }
    if (std::abs(row_sum - c[i]) > 1e-12)
      throw Error("DIRK stage abscissa mismatch");
    sum_b += b[i];
  }
  if (std::abs(sum_b - 1) > 1e-12)
    throw Error("DIRK weights must sum to one");
}
DirkTableau DirkTableau::sdirk2() {
  double gamma = 1 - 1 / std::sqrt(2.0);
  return {{{gamma, 0}, {1 - gamma, gamma}}, {1 - gamma, gamma}, {gamma, 1}};
}
DirkIntegrator::DirkIntegrator(DirkTableau tableau, NonlinearOptions nonlinear,
                               std::shared_ptr<const NonlinearSolver> solver)
    : tableau_(std::move(tableau)), nonlinear_(nonlinear), solver_(std::move(solver)) {
  tableau_.validate();
}
void DirkIntegrator::advance(const SpatialOperator &op, Vector &state, double &time, double step) const {
  if (state.size() != op.size() || !(step > 0) || !std::isfinite(step))
    throw Error("invalid DIRK time step");
  const Index stages = tableau_.b.size(), n = state.size();
  std::vector<Vector> stage_rates(stages, Vector(n));
  for (Index stage = 0; stage < stages; ++stage) {
    Vector rhs = state;
    for (Index earlier = 0; earlier < stage; ++earlier)
      for (Index i = 0; i < n; ++i)
        rhs[i] += step * tableau_.a[stage][earlier] * stage_rates[earlier][i];
    Vector stage_state = rhs;
    double stage_time = time + tableau_.c[stage] * step;
    double diagonal = tableau_.a[stage][stage];
    if (diagonal != 0) {
      StageProblem problem(op, rhs, stage_time, step * diagonal);
      auto info = solver_ ? solver_->solve(problem, stage_state, nonlinear_)
                          : newton(problem, stage_state, nonlinear_);
      if (!info.converged)
        throw Error("DIRK nonlinear stage failed");
    }
    op.residual(stage_state, stage_time, stage_rates[stage]);
  }
  Vector result = state;
  for (Index stage = 0; stage < stages; ++stage)
    for (Index i = 0; i < n; ++i)
      result[i] += step * tableau_.b[stage] * stage_rates[stage][i];
  state = std::move(result);
  time += step;
}
DualTimeIntegrator::DualTimeIntegrator(double pseudo_step, double tolerance, Index max_iterations)
    : pseudo_step_(pseudo_step), tolerance_(tolerance), max_iterations_(max_iterations) {
  if (!(pseudo_step > 0) || !(tolerance > 0) || max_iterations == 0)
    throw Error("invalid dual-time controls");
}
DualTimeInfo DualTimeIntegrator::advance(const SpatialOperator &op, Vector &state, double &time,
                                         double physical_step, const Vector *previous,
                                         double previous_step) const {
  if (!(physical_step > 0) || state.size() != op.size() ||
      (previous && (previous->size() != state.size() || !(previous_step > 0))))
    throw Error("invalid dual-time step");
  double ratio = previous ? physical_step / previous_step : 1;
  double a0 = previous ? (1 + 2 * ratio) / (1 + ratio) : 1;
  double a1 = previous ? 1 + ratio : 1;
  double a2 = previous ? ratio * ratio / (1 + ratio) : 0;
  Vector solution = state, rate(state.size()), pseudo_residual(state.size());
  double initial = 1;
  for (Index iteration = 0; iteration < max_iterations_; ++iteration) {
    op.residual(solution, time + physical_step, rate);
    for (Index i = 0; i < solution.size(); ++i)
      pseudo_residual[i] =
          rate[i] - (a0 * solution[i] - a1 * state[i] + (previous ? a2 * (*previous)[i] : 0)) / physical_step;
    double error = magnitude(pseudo_residual);
    if (iteration == 0)
      initial = std::max(1.0, error);
    if (error <= tolerance_ * initial) {
      state = std::move(solution);
      time += physical_step;
      return {iteration, error};
    }
    for (Index i = 0; i < solution.size(); ++i)
      solution[i] += pseudo_step_ * pseudo_residual[i];
  }
  throw Error("dual-time pseudo iteration failed");
}
void MultirateIntegrator::advance(std::span<const MultirateZone> zones, double macro_step,
                                  BeforeStep before_step) const {
  if (zones.empty() || !(macro_step > 0) || !std::isfinite(macro_step))
    throw Error("invalid multirate macro step");
  double start = zones.front().time;
  std::vector<Vector> old_states;
  std::vector<double> old_times;
  std::vector<Index> completed(zones.size(), 0);
  old_states.reserve(zones.size());
  old_times.reserve(zones.size());
  for (const auto &zone : zones) {
    if (zone.subcycles == 0 || zone.state.size() != zone.op.size() || !std::isfinite(zone.time) ||
        std::abs(zone.time - start) > 1e-12 * std::max(1.0, std::abs(start)))
      throw Error("invalid or unsynchronized multirate zone");
    old_states.push_back(zone.state);
    old_times.push_back(zone.time);
  }
  try {
    for (;;) {
      Index selected = zones.size();
      double next_time = std::numeric_limits<double>::infinity();
      for (Index i = 0; i < zones.size(); ++i) {
        if (completed[i] == zones[i].subcycles)
          continue;
        double candidate = start + macro_step * static_cast<double>(completed[i] + 1) /
                                       static_cast<double>(zones[i].subcycles);
        if (candidate < next_time) {
          next_time = candidate;
          selected = i;
        }
      }
      if (selected == zones.size())
        break;
      const auto &zone = zones[selected];
      if (before_step)
        before_step(selected, zone.time);
      double dt = macro_step / static_cast<double>(zone.subcycles);
      zone.stepper.advance(zone.op, zone.state, zone.time, dt);
      ++completed[selected];
      if (!std::isfinite(zone.time) ||
          std::abs(zone.time - next_time) > 1e-10 * std::max(1.0, std::abs(next_time)))
        throw Error("multirate stepper did not advance to scheduled time");
    }
  } catch (...) {
    for (Index i = 0; i < zones.size(); ++i) {
      zones[i].state = std::move(old_states[i]);
      zones[i].time = old_times[i];
    }
    throw;
  }
}
namespace {
using Waveforms = std::vector<std::vector<Vector>>;
class CoupledStage final : public SpatialOperator {
public:
  CoupledStage(const SpatialOperator &op, Index zone, const Waveforms &previous, double start, double step,
               const MultirateIntegrator::Coupling &coupling, const WaveformPolicy &policy)
      : op_(op), zone_(zone), previous_(previous), start_(start), step_(step), coupling_(coupling),
        policy_(policy) {}
  Index size() const override { return op_.size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override {
    double position = (time - start_) / step_;
    if (!std::isfinite(position) || position < -1e-10 || position > 1 + 1e-10)
      throw Error("coupled stage outside macro step");
    std::vector<Vector> states(previous_.size());
    for (Index zone = 0; zone < states.size(); ++zone) {
      auto &values = states[zone];
      if (zone == zone_) {
        values.assign(state.begin(), state.end());
        continue;
      }
      const auto &path = previous_[zone];
      if (policy_.interpolate) {
        values = policy_.interpolate(path, std::clamp(position, 0., 1.));
        if (values.size() != path.front().size() ||
            !std::ranges::all_of(values, [](double x) { return std::isfinite(x); }))
          throw Error("invalid waveform interpolation");
        continue;
      }
      double location = std::clamp(position, 0.0, 1.0) * static_cast<double>(path.size() - 1);
      Index left = std::min(static_cast<Index>(location), path.size() - 2);
      double fraction = location - static_cast<double>(left);
      values.resize(path[left].size());
      for (Index index = 0; index < values.size(); ++index)
        values[index] = std::lerp(path[left][index], path[left + 1][index], fraction);
    }
    op_.residual(state, time, out);
    coupling_(zone_, time, states, out);
  }

private:
  const SpatialOperator &op_;
  Index zone_;
  const Waveforms &previous_;
  double start_, step_;
  const MultirateIntegrator::Coupling &coupling_;
  const WaveformPolicy &policy_;
};
}

NonlinearInfo MultirateIntegrator::advance_coupled(std::span<const MultirateZone> zones, double macro_step,
                                                   const Coupling &coupling, NonlinearOptions options,
                                                   WaveformPolicy policy) const {
  if (zones.size() < 2 || !coupling || !(macro_step > 0) || !std::isfinite(macro_step) ||
      !(options.tolerance > 0) || !std::isfinite(options.tolerance) || !options.max_iterations ||
      !(options.damping > 0 && options.damping <= 1))
    throw Error("invalid coupled multirate controls");
  double start = zones.front().time, end = start + macro_step;
  if (!(end > start) || !std::isfinite(end))
    throw Error("invalid multirate time range");
  Waveforms current;
  std::set<const Vector *> unique;
  for (const auto &zone : zones) {
    if (!zone.subcycles || zone.subcycles == std::numeric_limits<Index>::max() || zone.time != start ||
        zone.state.size() != zone.op.size() || !unique.insert(&zone.state).second ||
        !std::ranges::all_of(zone.state, [](double value) { return std::isfinite(value); }))
      throw Error("invalid coupled multirate zone");
    current.emplace_back(zone.subcycles + 1, zone.state);
  }
  std::set<StepTransaction *> participants;
  for (auto &zone : zones) {
    if (auto tx = zone.stepper.transaction())
      participants.insert(tx);
    else if (zone.stepper.has_side_effects())
      throw Error("stepper requires transaction");
  }
  Waveforms next = current;
  NonlinearInfo info;
  for (Index iteration = 0; iteration < options.max_iterations; ++iteration) {
    struct Trial {
      std::vector<StepTransaction *> active;
      ~Trial() {
        while (!active.empty()) {
          active.back()->rollback();
          active.pop_back();
        }
      }
      void commit() {
        for (auto tx : active)
          tx->commit();
        active.clear();
      }
    } trial;
    trial.active.reserve(participants.size());
    for (auto tx : participants) {
      tx->begin();
      trial.active.push_back(tx);
    }
    double error = 0;
    for (Index index = 0; index < zones.size(); ++index) {
      const auto &zone = zones[index];
      CoupledStage stage(zone.op, index, current, start, macro_step, coupling, policy);
      double step = macro_step / static_cast<double>(zone.subcycles);
      for (Index sub = 1; sub <= zone.subcycles; ++sub) {
        auto &candidate = next[index][sub];
        candidate = next[index][sub - 1];
        double time = start + static_cast<double>(sub - 1) * step;
        zone.stepper.advance(stage, candidate, time, step);
        if (candidate.size() != zone.op.size() || !std::isfinite(time) ||
            std::abs(time - (start + static_cast<double>(sub) * step)) > 1e-10 * std::max(1.0, std::abs(end)))
          throw Error("invalid multirate stepper result");
        for (Index entry = 0; entry < candidate.size(); ++entry) {
          double value = candidate[entry], prior = current[index][sub][entry];
          if (!std::isfinite(value))
            throw Error("nonfinite multirate state");
          error = std::max(error, std::abs(value - prior) / std::max({1.0, std::abs(value), std::abs(prior)}));
        }
      }
    }
    info = {iteration + 1, error, error <= options.tolerance};
    if (options.monitor)
      options.monitor(info.iterations, error);
    if (info.converged) {
      for (Index index = 0; index < zones.size(); ++index) {
        zones[index].state.swap(next[index].back());
        zones[index].time = end;
      }
      trial.commit();
      return info;
    }
    double damping =
        policy.relaxation ? policy.relaxation(iteration, error, options.damping) : options.damping;
    if (!(damping > 0 && damping <= 1))
      throw Error("invalid waveform relaxation");
    for (Index index = 0; index < zones.size(); ++index)
      for (Index sub = 1; sub <= zones[index].subcycles; ++sub)
        for (Index entry = 0; entry < zones[index].state.size(); ++entry) {
          auto &value = current[index][sub][entry];
          value = std::lerp(value, next[index][sub][entry], damping);
        }
  }
  return info;
}
} // namespace flotelle
