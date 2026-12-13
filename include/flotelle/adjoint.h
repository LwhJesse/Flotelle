#pragma once
#include <flotelle/fvm.h>
#include <flotelle/linalg.h>
#include <flotelle/reverse_ad.h>

namespace flotelle {
template <class Scalar>
using ResidualFunction = std::function<std::vector<Scalar>(std::span<const Scalar>, std::span<const Scalar>)>;
using Objective =
    std::function<ReverseScalar(std::span<const ReverseScalar>, std::span<const ReverseScalar>)>;

Vector directional_residual(const ResidualFunction<Dual> &residual, std::span<const double> state,
                            std::span<const double> parameters, std::span<const double> direction,
                            std::span<const double> parameter_direction = {});

struct AdjointResult {
  SolveInfo solve;
  Vector multipliers, gradient;
};

class ResidualTape final : public LinearOperator {
public:
  ResidualTape(const ResidualFunction<ReverseScalar> &residual, std::span<const double> state,
               std::span<const double> parameters = {});
  ResidualTape(const ResidualTape &) = delete;
  ResidualTape &operator=(const ResidualTape &) = delete;
  Index size() const override { return outputs_.size(); }
  Vector values() const;
  void apply(std::span<const double> weights, std::span<double> result) const override;
  Vector parameter_action(std::span<const double> weights) const;
  AdjointResult solve(const Objective &objective, double tolerance = 1e-10, Index max_iterations = 1000,
                      const Preconditioner &preconditioner = IdentityPreconditioner{}) const;

private:
  mutable ReverseTape tape_;
  std::vector<ReverseScalar> inputs_, outputs_;
};

// Sparse numerical linearization of a deterministic primal map, including
// rectangular maps of state and geometry. Reject inconsistent one-sided slopes.
class PrimalDerivative {
public:
  using Map = std::function<Vector(std::span<const double>)>;
  PrimalDerivative(const Map &, Vector input, const Mesh &mesh, Index rows = 0, double step = 1e-5);
  Vector jvp(std::span<const double>) const;
  Vector vjp(std::span<const double>) const;

private:
  MeshRevision::Token geometry_, topology_;
  Index rows_;
  std::vector<std::vector<std::pair<Index, double>>> columns_;
};
PrimalDerivative differentiate(const SpatialOperator &, Vector state, double time, const Mesh &,
                               Index rows = 0);
#ifdef FLOTELLE_USE_MPI
class MpiRuntime;
struct DistributedDerivative {
  const MpiRuntime &runtime;
  Index local_size, owned;
  PrimalDerivative local;
  DistributedDerivative(const MpiRuntime &, const SpatialOperator &, Vector, double, const Mesh &,
                        Index owned_dofs);
  Vector jvp(Vector) const;
  Vector vjp(std::span<const double>) const;
};
#endif
// Pack state, then (current, velocity) per point in active dimensions.
Vector moving_inputs(const Mesh &, Vector);
Vector moving_rate(const Mesh &, const Euler &, const FvmOptions &, const FvmBoundarySpecification &,
                   std::span<const double>, double time, double interval);
struct Checkpoint;
struct TimeGradient {
  double objective = 0;
  Vector state, previous, parameters;
};
using Evolution = std::function<std::unique_ptr<SpatialOperator>(const Mesh &, std::span<const double>)>;
using StepCost = std::function<double(std::span<const double>, std::span<const double>, double, double)>;
TimeGradient reverse_time(const Checkpoint &, const TimeStepper &, const Evolution &, Vector parameters,
                          std::span<const double> steps, const StepCost &);
struct EulerResidual {
  const Mesh &mesh;
  std::map<std::string, BoundaryCondition> boundaries;
  template <class Scalar>
  std::vector<Scalar> operator()(std::span<const Scalar> state, std::span<const Scalar> parameters) const;
};

class EulerPreconditioner final : public Preconditioner {
public:
  explicit EulerPreconditioner(Linearization);
  EulerPreconditioner(const EulerResidual &residual, std::span<const double> state, double gamma,
                      double step, bool transpose = false);
  void apply(std::span<const double> rhs, std::span<double> solution) const override;

private:
  Index size_;
  ILU0 factor_;
};
} // namespace flotelle
