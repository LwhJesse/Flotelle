#pragma once
#include <flotelle/nonlinear_solver.h>

namespace flotelle {
NonlinearInfo newton(const NonlinearProblem &problem, std::span<double> state, NonlinearOptions options = {});
NonlinearInfo picard(const NonlinearProblem &problem, std::span<double> state, NonlinearOptions options = {});
} // namespace flotelle
