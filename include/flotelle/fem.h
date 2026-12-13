// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/dof.h>
#include <flotelle/interfaces.h>
#include <flotelle/constitutive.h>
#include <flotelle/nonlinear.h>
#include <flotelle/reference_elements.h>
#include <map>
#include <concepts>

namespace flotelle {
// Isoparametric scalar diffusion on linear or quadratic simplices.
class SimplexDiffusionFem final : public SpatialDiscretization {
public:
  using Source = std::function<double(Vec3)>;
  SimplexDiffusionFem(const Mesh &mesh, double diffusivity, Source source = {});
  Index size() const override { return mesh_.points.size(); }
  const Mesh &mesh() const override { return mesh_; }
  const SparseMatrix &stiffness() const { return stiffness_; }
  const Vector &load() const { return load_; }
  const Vector &lumped_mass() const { return mass_; }
  void residual(std::span<const double> state, double time, std::span<double> out) const override;
  std::pair<SparseMatrix, Vector>
  dirichlet_system(const std::map<std::string, std::function<double(Vec3)>> &boundary) const;

private:
  const Mesh &mesh_;
  SparseMatrix stiffness_;
  Vector load_, mass_;
};

using P1DiffusionFem = SimplexDiffusionFem;

class SolidFem {
public:
  using BodyForce = std::function<Vec3(Vec3)>;
  using Traction = std::function<Vec3(const Face &)>;
  using Displacement = std::function<std::optional<double>(Vec3, Index)>;
  const Vector &load() const { return load_; }
  const Vector &lumped_mass() const { return mass_; }
  const QuadratureLayout &quadrature() const { return quadrature_; }
  DofMap constraints(const std::map<std::string, Displacement> &boundaries) const;

protected:
  SolidFem(const Mesh &mesh, const BodyForce &body, const std::map<std::string, Traction> &tractions,
           int degree, double density);
  void validate_layout(const DofMap &dofs) const;
  const Mesh &mesh_;
  QuadratureLayout quadrature_;
  Vector load_, mass_;
};

class ElasticityFem final : public SpatialDiscretization, public SolidFem {
public:
  ElasticityFem(const Mesh &mesh, std::shared_ptr<const ConstitutiveModel> material, double density, BodyForce body = {},
                const std::map<std::string, Traction> &tractions = {}, int degree = 2);
  template <std::derived_from<ConstitutiveModel> T>
  ElasticityFem(const Mesh &mesh, T material, double density, BodyForce body = {},
                const std::map<std::string, Traction> &tractions = {}, int degree = 2)
      : ElasticityFem(mesh, std::make_shared<T>(std::move(material)), density, body, tractions, degree) {}
  Index size() const override { return 2 * stiffness_.n; }
  const Mesh &mesh() const override { return mesh_; }
  const SparseMatrix &stiffness() const { return stiffness_; }
  Field<double> stress(std::span<const double> displacement) const;
  std::pair<SparseMatrix, Vector> static_system(const DofMap &constraints) const;
  void residual(std::span<const double> state, double time, std::span<double> out) const override;
  double energy(std::span<const double> state) const;
  Vector midpoint_step(const DofMap &dofs, std::span<const double> state,
                       std::span<const double> additional_load, double dt) const;

private:
  std::shared_ptr<const ConstitutiveModel> material_;
  SparseMatrix stiffness_;
};

class NonlinearSolidFem final : public SolidFem {
public:
  using Model = std::shared_ptr<const ConstitutiveModel>;
  NonlinearSolidFem(const Mesh &mesh, Model material, BodyForce body = {},
                    const std::map<std::string, Traction> &tractions = {}, int degree = 2, double density = 1);
  template <std::derived_from<ConstitutiveModel> T>
  NonlinearSolidFem(const Mesh &mesh, T material, BodyForce body = {},
                    const std::map<std::string, Traction> &tractions = {}, int degree = 2, double density = 1)
      : NonlinearSolidFem(mesh, std::make_shared<T>(std::move(material)), body, tractions, degree, density) {}
  Index size() const { return load_.size(); }
  Index dynamic_size() const { return 2 * size(); }
  const MaterialHistory &history() const { return history_; }
  Field<double> history_field() const;
  void restore_history(const Field<double> &field);
  void project_history(const NonlinearSolidFem &source);
  Vector internal_force(std::span<const double> displacement, double dt) const;
  Field<double> trial_stress(std::span<const double> displacement, double dt) const;
  NonlinearInfo solve(const DofMap &dofs, std::span<double> displacement, double dt,
                      double load_factor = 1, NonlinearOptions options = {});
  NonlinearInfo backward_euler_step(const DofMap &dofs, std::span<double> state, double dt,
                                    double load_factor = 1, NonlinearOptions options = {});

private:
  Model material_;
  MaterialHistory history_;
  std::vector<std::vector<Vec3>> gradients_;
  Vector assemble(std::span<const double> displacement, double dt, Field<double> *stress,
                  MaterialHistory *next) const;
  void commit_history(std::span<const double> displacement, double dt);
};
} // namespace flotelle
