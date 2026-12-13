// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/nonlinear.h>
#include <flotelle/interfaces.h>
#include <flotelle/linalg.h>

namespace flotelle {
class FiniteDifferenceJacobian final : public LinearOperator {
public:
  FiniteDifferenceJacobian(const NonlinearProblem &problem, std::span<const double> state,
                           std::span<const double> residual)
      : problem_(problem), state_(state), residual_(residual) {}
  Linearization linearization() const override { return problem_.linearization(state_); }
  Index size() const override { return state_.size(); }
  void apply(std::span<const double> direction, std::span<double> product) const override {
    double epsilon = 1e-7 * (1 + magnitude(state_)) / std::max(1e-30, magnitude(direction));
    Vector perturbed(state_.begin(), state_.end()), value(state_.size());
    for (Index i = 0; i < state_.size(); ++i)
      perturbed[i] += epsilon * direction[i];
    problem_.residual(perturbed, value);
    for (Index i = 0; i < state_.size(); ++i)
      product[i] = (value[i] - residual_[i]) / epsilon;
  }

private:
  const NonlinearProblem &problem_;
  std::span<const double> state_, residual_;
};
NonlinearInfo newton(const NonlinearProblem &problem, std::span<double> state, NonlinearOptions options) {
  if (state.size() != problem.size() || options.tolerance <= 0 || options.damping <= 0 ||
      options.damping > 1 || options.max_iterations == 0)
    throw Error("invalid Newton options");
  Vector r(state.size());
  problem.residual(state, r);
  double first = std::max(1.0, magnitude(r));
  for (Index k = 0;; ++k) {
    double rn = magnitude(r);
    if (k && options.monitor)
      options.monitor(k, rn);
    if (rn <= options.tolerance * first)
      return {k, rn, true};
    if (k == options.max_iterations)
      return {k, rn, false};
    FiniteDifferenceJacobian jac(problem, state, r);
    Vector rhs(state.size()), step(state.size(), 0);
    for (Index i = 0; i < state.size(); ++i)
      rhs[i] = -r[i];
    IdentityPreconditioner identity;
    auto selected = options.preconditioner;
    if (!selected && options.precondition) selected = options.precondition(jac);
    const Preconditioner &conditioner = selected ? *selected : identity;
    double tolerance = options.linear_tolerance ? options.linear_tolerance(rn) : std::min(1e-3, options.tolerance * 0.1);
    auto limit = std::max<Index>(100, state.size() * 2);
    auto linear = options.linear_solver ? options.linear_solver->solve(jac, rhs, step, conditioner, tolerance, limit)
                                        : gmres(jac, rhs, step, conditioner, tolerance, limit, 30);
    if (!linear.converged && linear.residual > 0.1 * rn)
      return {k, rn, false};
    double alpha = options.damping;
    bool accepted = false;
    for (Index trial = 0; trial < (options.line_search ? options.line_search_trials : 1); ++trial) {
      Vector candidate(state.begin(), state.end()), candidate_r(state.size());
      for (Index i = 0; i < state.size(); ++i)
        candidate[i] += alpha * step[i];
      try {
        problem.residual(candidate, candidate_r);
        if (!options.line_search || magnitude(candidate_r) < rn) {
          std::copy(candidate.begin(), candidate.end(), state.begin());
          r = std::move(candidate_r);
          accepted = true;
          break;
        }
      } catch (const Error &) {
      }
      alpha *= 0.5;
    }
    if (!accepted)
      return {k, rn, false};
  }
}
NonlinearInfo picard(const NonlinearProblem &problem, std::span<double> state, NonlinearOptions options) {
  if (state.size() != problem.size() || options.tolerance <= 0 || options.damping <= 0 ||
      options.damping > 1 || options.max_iterations == 0)
    throw Error("invalid Picard options");
  Vector r(state.size()), mapped(state.size());
  problem.residual(state, r);
  double first = std::max(1.0, magnitude(r));
  for (Index k = 0;; ++k) {
    double rn = magnitude(r);
    if (k && options.monitor)
      options.monitor(k, rn);
    if (rn <= options.tolerance * first)
      return {k, rn, true};
    if (k == options.max_iterations)
      return {k, rn, false};
    problem.fixed_point(state, mapped);
    for (Index i = 0; i < state.size(); ++i)
      state[i] = (1 - options.damping) * state[i] + options.damping * mapped[i];
    problem.residual(state, r);
  }
}
} // namespace flotelle
