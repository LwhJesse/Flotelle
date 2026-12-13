// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/interfaces.h>
#include <flotelle/reference_elements.h>
#include <flotelle/linear_operator.h>
#include <flotelle/configuration.h>
#include <map>

#include <flotelle/checkpoint.h>
namespace flotelle {
struct NumericalFlux;
struct Physics;
// One conservative forward step for a straight nodal trajectory. State is
// node-major. In the absence of exterior data use a transmissive trace.
using DgExterior = std::function<Vector(const Face &, Vec3, Vec3, double, std::span<const double>)>;
void advance_ale_dg(Checkpoint &, const Physics &, const NumericalFlux &, std::span<const Vec3> target,
                    double dt, DgExterior exterior = {});
void migrate_nodal(Checkpoint &, Mesh, std::span<const int> orders);
struct ScalarBoundary {
  enum class Kind { dirichlet, neumann, robin, periodic };
  Kind kind = Kind::neumann;
  double value = 0; // Prescribed scalar or outward diffusive gradient.
  std::function<double(Vec3, double)> spatial_value;
  double robin_alpha = 1;
  double robin_beta = 0;
};
struct ScalarBoundarySpecification final : BoundarySpecification {
  std::map<std::string, ScalarBoundary> conditions;
  ScalarBoundarySpecification() = default;
  ScalarBoundarySpecification(std::map<std::string, ScalarBoundary> value)
      : conditions(std::move(value)) {}
};
Configuration make_scalar_configuration();
struct ScalarProjection {
  virtual ~ScalarProjection() = default;
  virtual Vector project(const std::function<double(Vec3)> &) const = 0;
  virtual Vector means(std::span<const double>) const = 0;
};
class ScalarTransport final : public SpatialOperator, public ScalarProjection {
public:
  using Velocity = std::function<Vec3(Vec3, double)>;
  using Source = std::function<double(Vec3, double)>;
  ScalarTransport(const Mesh &mesh, Velocity velocity, double diffusivity, Source source = {},
                  std::map<std::string, ScalarBoundary> boundary = {});
  Index required_ghost_layers() const override { return diffusivity_ > 0 ? 2 : 1; }
  Index size() const override { return mesh_.cells.size(); }
  Vector project(const std::function<double(Vec3)> &initial) const override {
    Vector result;
    for (const auto &cell : mesh_.cells) result.push_back(initial(cell.center));
    return result;
  }
  Vector means(std::span<const double> state) const override { return {state.begin(), state.end()}; }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;

private:
  const Mesh &mesh_;
  Velocity velocity_;
  double diffusivity_;
  Source source_;
  std::map<std::string, ScalarBoundary> boundary_;
};

struct VertexLimiting {
  virtual ~VertexLimiting() = default;
  virtual void limit(std::span<double> state) const = 0;
};
class ScalarAdvectionDg final : public SpatialDiscretization, public StableTimeStep, public ScalarProjection,
                                public VertexLimiting {
public:
  ScalarAdvectionDg(const Mesh &mesh, Vec3 velocity, std::map<std::string, ScalarBoundary> boundaries = {},
                    double diffusivity = 0, int order = 1);
  struct Coefficients { Vec3 velocity{}; double diffusivity = 0; };
  using CoefficientField = std::function<Coefficients(Vec3)>;
  ScalarAdvectionDg(const Mesh &, int order, CoefficientField, std::map<std::string, ScalarBoundary>);
  const Mesh &mesh() const override { return mesh_; }
  ScalarAdvectionDg(const Mesh &, std::span<const int> orders, CoefficientField,
                    std::map<std::string, ScalarBoundary>);
  Index modes() const {
    if (!modes_) throw Error("variable DG order requires a cell index");
    return modes_;
  }
  Index modes(Index c) const { return layout_ ? layout_->element(c).size() : modes_; }
  Index offset(Index c) const { return layout_ ? layout_->index(c) : c * modes_; }
  Index size() const override { return mean_weights_.size(); }
  Vector project(const std::function<double(Vec3)> &initial) const override;
  Vector means(std::span<const double> state) const override;
  void limit(std::span<double> state) const override;
  void enable_stage_limiter(bool enabled = true) { limit_stages_ = enabled; }
  void stage_limiter(std::shared_ptr<const StageLimiter> limiter) { limiter_ = std::move(limiter); }
  void after_stage(std::span<double> state, double time) const override {
    if (limiter_) limiter_->apply(*this, state, time);
    else if (limit_stages_) limit(state);
  }
  void limited_ssp_rk3(Vector &state, double &time, double step) const;
  double stable_step(std::span<const double> state, double cfl) const override;
  void residual(std::span<const double> state, double time, std::span<double> out) const override;

private:
  struct Load {
    Index cell;
    ScalarBoundary boundary;
    Vec3 position;
    Vector weights;
  };
  const Mesh &mesh_;
  MeshRevision::Token revision_;
  Index modes_;
  std::optional<SimplexLayout> layout_;
  std::vector<Vec3> widths_;
  std::vector<std::pair<Index,Index>> neighbors_;
  std::vector<Load> loads_;
  Vector mean_weights_;
  std::vector<Vector> factors_;
  SparseMatrix weak_;
  std::vector<ShapeFunction> basis(Index, Vec3 local, Vec3 position) const;
  void check_mesh() const;
  void solve_mass(std::span<double>) const;
  bool limit_stages_ = false;
  std::shared_ptr<const StageLimiter> limiter_;
  double maximum_rate_ = 0;
};
} // namespace flotelle
