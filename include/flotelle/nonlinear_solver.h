// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/linear_operator.h>

namespace flotelle {
struct LinearSolver;
struct NonlinearSolver;
struct NonlinearProblem {
  virtual Linearization linearization(std::span<const double>) const { return {}; }
  virtual ~NonlinearProblem() = default;
  virtual Index size() const = 0;
  virtual void residual(std::span<const double> x, std::span<double> r) const = 0;
  virtual void fixed_point(std::span<const double>, std::span<double>) const {
    throw Error("fixed point map unavailable");
  }
};
struct NonlinearOptions {
  using Precondition = std::function<std::shared_ptr<const Preconditioner>(const LinearOperator &)>;
  double tolerance = 1e-10;
  Index max_iterations = 30;
  double damping = 1;
  bool line_search = true;
  IterationMonitor monitor;
  Index line_search_trials = 20;
  std::function<double(double)> linear_tolerance;
  std::shared_ptr<const LinearSolver> linear_solver;
  std::shared_ptr<const Preconditioner> preconditioner;
  Precondition precondition;
  std::shared_ptr<const NonlinearSolver> solver;
};
struct NonlinearInfo {
  Index iterations = 0;
  double residual = 0;
  bool converged = false;
};
struct NonlinearSolver {
  virtual ~NonlinearSolver() = default;
  virtual NonlinearInfo solve(const NonlinearProblem &problem, std::span<double> state,
                              NonlinearOptions options = {}) const = 0;
};
} // namespace flotelle
