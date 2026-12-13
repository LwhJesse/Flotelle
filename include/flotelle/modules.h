// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/checkpoint.h>
#include <flotelle/configuration.h>
#include <flotelle/interfaces.h>
#include <flotelle/nonlinear_solver.h>
#include <flotelle/plugin.h>
#include <flotelle/registry.h>
#include <map>
#include <typeindex>

namespace flotelle {
using Preconditioners = Registry<Preconditioner, const LinearOperator &, const Configuration &>;
inline Preconditioners::Factory assembled_factory(
    std::function<std::unique_ptr<Preconditioner>(const SparseMatrix &, const Configuration &)> factory) {
  return [factory = std::move(factory)](const LinearOperator &op, const Configuration &config) {
    auto matrix = dynamic_cast<const SparseMatrix *>(&op);
    if (!matrix) throw Error("preconditioner requires assembled CSR");
    return factory(*matrix, config);
  };
}
struct DiscretizationContext {
  const Mesh &mesh;
  const Physics *physics;
  const Configuration &config;
  const BoundarySpecification &boundaries;
  const CaseParameters &parameters = {};
};
struct SimulationCase : SpatialOperator {
  virtual const SpatialOperator &spatial() const { return *this; }
  virtual std::string restart_schema() const { return {}; }
  virtual Vector initial_state() const = 0;
  virtual FieldRegistry output(std::span<const double> state, double time) const = 0;
  virtual void validate(std::span<const double>) const {}
};
class ModuleCatalog {
  friend class PluginHost;
  std::shared_ptr<LibrarySet> libraries_ = std::make_shared<LibrarySet>();
  ModuleCatalog(const ModuleCatalog &) = default;
  ModuleCatalog &operator=(ModuleCatalog &&) = default;
public:
  ModuleCatalog() = default;
  // Domain-owned registry types need no entry in the stable catalog. Keep their
  // addresses stable across rollback because dependency lookups borrow them.
  template <class R> R &extension() {
    auto key = std::type_index(typeid(R));
    auto it = extensions_.find(key);
    if (it == extensions_.end()) {
      auto registry = std::make_shared<R>(libraries_);
      it = extensions_.emplace(key, Extension{registry, [registry] {
        return [registry, saved = *registry]() mutable { *registry = std::move(saved); };
      }}).first;
    }
    return *static_cast<R *>(it->second.instance.get());
  }
  template <class R> const R &extension() const {
    auto it = extensions_.find(typeid(R));
    if (it == extensions_.end()) throw Error("missing module registry");
    return *static_cast<const R *>(it->second.instance.get());
  }
  auto &constitutive_models() { return extension<Registry<ConstitutiveModel>>(); }
  const auto &constitutive_models() const { return extension<Registry<ConstitutiveModel>>(); }
  auto &gradients() { return extension<Registry<GradientReconstruction>>(); }
  const auto &gradients() const { return extension<Registry<GradientReconstruction>>(); }
  std::vector<std::string> plugin_identities() const;
  std::string default_stepper;
  const auto &cases() const { return cases_; }
  auto &cases() { return cases_; }
  void default_case(std::string name) { default_case_ = std::move(name); }
  const std::string &default_case() const { return default_case_; }
  const auto &physics() const { return physics_; }
  auto &equations_of_state() { return equations_of_state_; }
  const auto &equations_of_state() const { return equations_of_state_; }
  auto &boundaries() { return boundaries_; }
  const auto &boundaries() const { return boundaries_; }
  auto &positivity() { return positivity_; }
  const auto &positivity() const { return positivity_; }
  auto &stage_limiters() { return stage_limiters_; }
  const auto &stage_limiters() const { return stage_limiters_; }
  auto &limiters() { return limiters_; }
  const auto &limiters() const { return limiters_; }
  auto &shock_sensors() { return shock_sensors_; }
  const auto &shock_sensors() const { return shock_sensors_; }
  const auto &fluxes() const { return fluxes_; }
  const auto &reconstructions() const { return reconstructions_; }
  const auto &discretizations() const { return discretizations_; }
  const auto &time_steppers() const { return time_steppers_; }
  const auto &linear_solvers() const { return linear_solvers_; }
  const auto &preconditioners() const { return preconditioners_; }
  const auto &nonlinear_solvers() const { return nonlinear_solvers_; }
  const auto &transfers() const { return transfers_; }
  const auto &coupling_algorithms() const { return coupling_algorithms_; }
  const auto &mesh_formats() const { return mesh_formats_; }
  const auto &archives() const { return archives_; }
  const auto &execution_backends() const { return execution_backends_; }
  const auto &mesh_motions() const { return mesh_motions_; }
  Registry<Physics> &physics() { return physics_; }
  Registry<NumericalFlux> &fluxes() { return fluxes_; }
  auto &reconstructions() { return reconstructions_; }
  Registry<SpatialOperator, const DiscretizationContext &> &
  discretizations() {
    return discretizations_;
  }
  Registry<TimeStepper> &time_steppers() { return time_steppers_; }
  Registry<LinearSolver> &linear_solvers() { return linear_solvers_; }
  auto &preconditioners() { return preconditioners_; }
  Registry<NonlinearSolver> &nonlinear_solvers() { return nonlinear_solvers_; }
  Registry<FieldTransfer, const Mesh &, const Mesh &> &transfers() { return transfers_; }
  Registry<CouplingAlgorithm> &coupling_algorithms() { return coupling_algorithms_; }
  Registry<ExternalMeshFormat> &mesh_formats() { return mesh_formats_; }
  Registry<ExternalArchiveFormat> &archives() { return archives_; }
  Registry<ExecutionBackend> &execution_backends() { return execution_backends_; }
  Registry<MeshMotion, std::function<Vec3(Vec3, double)>, const Configuration &> &mesh_motions() {
    return mesh_motions_;
  }
  void bind_mesh_extension(std::string extension, std::string format) {
    mesh_extensions_[std::move(extension)] = std::move(format);
  }
  void bind_archive_extension(std::string extension, std::string format) {
    archive_extensions_[std::move(extension)] = std::move(format);
  }
  std::string mesh_format(const std::string &path) const;
  std::string archive_format(const std::string &path) const;

private:
  struct Extension {
    std::shared_ptr<void> instance;
    std::function<std::function<void()>()> snapshot;
  };
  std::map<std::type_index, Extension> extensions_;
  std::string default_case_;
  Registry<EquationOfState> equations_of_state_{libraries_};
  Registry<BoundaryOperator, const Physics &> boundaries_{libraries_};
  Registry<PositivityPreserver, const Physics &, int> positivity_{libraries_};
  Registry<StageLimiter> stage_limiters_{libraries_};
  Registry<Limiter> limiters_{libraries_};
  Registry<ShockSensor> shock_sensors_{libraries_};
  Registry<SimulationCase, Mesh &, const CaseParameters &, bool> cases_{libraries_};
  Registry<Physics> physics_{libraries_};
  Registry<NumericalFlux> fluxes_{libraries_};
  Registry<FaceReconstruction, const ReconstructionContext &> reconstructions_{libraries_};
  Registry<SpatialOperator, const DiscretizationContext &> discretizations_{libraries_};
  Registry<TimeStepper> time_steppers_{libraries_};
  Registry<LinearSolver> linear_solvers_{libraries_};
  Preconditioners preconditioners_{libraries_};
  Registry<NonlinearSolver> nonlinear_solvers_{libraries_};
  Registry<FieldTransfer, const Mesh &, const Mesh &> transfers_{libraries_};
  Registry<CouplingAlgorithm> coupling_algorithms_{libraries_};
  Registry<ExternalMeshFormat> mesh_formats_{libraries_};
  Registry<ExternalArchiveFormat> archives_{libraries_};
  Registry<ExecutionBackend> execution_backends_{libraries_};
  Registry<MeshMotion, std::function<Vec3(Vec3, double)>, const Configuration &> mesh_motions_{libraries_};
  std::map<std::string, std::string> mesh_extensions_, archive_extensions_;
};
inline constexpr std::uint64_t plugin_catalog_sdk_abi() {
  constexpr std::uint64_t sdk_revision = 19;
  return ((plugin_sdk_abi() * 1099511628211ull + sizeof(ModuleCatalog)) * 1099511628211ull +
          sizeof(ModuleMetadata)) * 1099511628211ull + sdk_revision;
}
Configuration make_preconditioner_configuration();
Configuration make_mesh_motion_configuration();
void register_builtin_modules(ModuleCatalog &catalog);
void register_external_flows(ModuleCatalog &catalog);
void register_builtin_cases(ModuleCatalog &catalog);

class PluginHost {
public:
  PluginHost();
  ~PluginHost();
  PluginHost(const PluginHost &) = delete;
  PluginHost &operator=(const PluginHost &) = delete;
  ModuleCatalog &catalog() { return *catalog_; }
  const ModuleCatalog &catalog() const { return *catalog_; }
  void load_library(const std::string &path);

private:
  std::unique_ptr<ModuleCatalog> catalog_;
};
std::string module_compatibility_issue(const ModuleCatalog &, const Mesh &, const std::string &physics,
                                       const std::string &flux, const std::string &discretization,
                                       const std::string &integrator, bool viscous);
std::string linear_compatibility_issue(const ModuleCatalog &, const ModuleMetadata &system,
                                       const std::string &solver, const std::string &preconditioner,
                                       const CaseParameters &options = {});
} // namespace flotelle
