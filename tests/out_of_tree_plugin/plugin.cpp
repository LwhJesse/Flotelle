// SPDX-License-Identifier: MIT
#include <flotelle/modules.h>
#include <flotelle/fvm.h>
#include <charconv>
#include <flotelle/io.h>

void register_test_device(flotelle::ModuleCatalog &);
namespace {
struct DecayCase final : flotelle::SimulationCase, flotelle::StableTimeStep {
  const flotelle::Mesh &mesh;
  explicit DecayCase(const flotelle::Mesh &m) : mesh(m) {}
  flotelle::Index size() const override { return mesh.cells.size(); }
  flotelle::Vector initial_state() const override { return flotelle::Vector(size(), 1); }
  double stable_step(std::span<const double>, double cfl) const override { return cfl; }
  void residual(std::span<const double> state, double, std::span<double> out) const override {
    for (flotelle::Index i = 0; i < size(); ++i) out[i] = -2 * state[i];
  }
  flotelle::FieldRegistry output(std::span<const double> state, double) const override {
    flotelle::FieldRegistry fields;
    auto field = std::make_unique<flotelle::Field<>>("external_state", flotelle::Location::cell,
        flotelle::FieldRole::primary, size(), 1);
    std::copy(state.begin(), state.end(), field->values().begin());
    fields.add(std::move(field));
    return fields;
  }
};
struct ExternalStepper final : flotelle::TimeStepper {
  double fraction;
  explicit ExternalStepper(double stage_fraction) : fraction(stage_fraction) {}
  void advance(const flotelle::SpatialOperator &op, Context context) const override {
    if (context.runtime.sum(1) != static_cast<double>(context.runtime.size()))
      throw flotelle::Error("runtime reduction failed");
    advance(op, context.state, context.time, context.dt);
  }
  void advance(const flotelle::SpatialOperator &op, flotelle::Vector &state, double &time, double dt) const override {
    flotelle::Vector stage(state), first(state.size()), second(state.size());
    op.residual(state, time, first);
    for (flotelle::Index index = 0; index < state.size(); ++index) stage[index] += fraction * dt * first[index];
    op.residual(stage, time + fraction * dt, second);
    double weight = 0.5 / fraction;
    for (flotelle::Index index = 0; index < state.size(); ++index)
      state[index] += dt * ((1 - weight) * first[index] + weight * second[index]);
    time += dt;
  }
};
struct ExternalPreconditioner final : flotelle::Preconditioner {
  flotelle::Vector diagonal;
  explicit ExternalPreconditioner(const flotelle::LinearOperator &op) : diagonal(op.size()) {
    flotelle::Vector basis(op.size()), product(op.size());
    for (flotelle::Index index = 0; index < op.size(); ++index) {
      basis[index] = 1;
      op.apply(basis, product);
      basis[index] = 0;
      if (product[index] == 0) throw flotelle::Error("singular diagonal");
      diagonal[index] = 1 / product[index];
    }
  }
  explicit ExternalPreconditioner(const flotelle::SparseMatrix &matrix) : diagonal(matrix.diagonal()) {
    for (auto &value : diagonal) value = value == 0 ? 1 : 1 / value;
  }
  void apply(std::span<const double> input, std::span<double> output) const override {
    for (flotelle::Index i = 0; i < diagonal.size(); ++i) output[i] = diagonal[i] * input[i];
  }
};
struct ExternalLinearSolver final : flotelle::LinearSolver {
  flotelle::SolveInfo solve(const flotelle::LinearOperator &op, std::span<const double> rhs,
      std::span<double> solution, const flotelle::Preconditioner &preconditioner) const override {
    flotelle::Vector product(rhs.size()), correction(rhs.size());
    op.apply(solution, product);
    for (flotelle::Index i = 0; i < rhs.size(); ++i) product[i] = rhs[i] - product[i];
    preconditioner.apply(product, correction);
    for (flotelle::Index i = 0; i < rhs.size(); ++i) solution[i] += correction[i];
    op.apply(solution, product);
    for (flotelle::Index i = 0; i < rhs.size(); ++i) product[i] -= rhs[i];
    double error = flotelle::magnitude(product);
    return {1, error, error < 1e-12};
  }
};
struct ExternalFlux final : flotelle::EulerNumericalFlux {
  flotelle::Vector evaluate(const flotelle::Euler &physics, std::span<const double> left,
      std::span<const double> right, flotelle::Vec3 normal, int dimension, double speed) const override {
    return flotelle::numerical_flux(physics, flotelle::FluxKind::rusanov,
                                    left, right, normal, dimension, speed);
  }
};
struct ExternalReconstruction final : flotelle::FaceReconstruction {
  flotelle::Vector reconstruct(const flotelle::Mesh &, std::span<const double> state,
      flotelle::Index components, flotelle::Index cell, const flotelle::Face &, double,
      std::span<const flotelle::Vec3>) const override {
    auto begin = state.begin() + static_cast<std::ptrdiff_t>(cell * components);
    return {begin, begin + static_cast<std::ptrdiff_t>(components)};
  }
};
struct FullFallback final : flotelle::ShockSensor {
  double indicator(const flotelle::Mesh &, std::span<const double>, flotelle::Index, flotelle::Index) const override {
    return 1;
  }
};
struct ExternalTransfer final : flotelle::FieldTransfer {
  void apply(const flotelle::Field<double> &input, flotelle::Field<double> &output) const override {
    if (input.values().size() != output.values().size()) throw flotelle::Error("transfer size mismatch");
    std::copy(input.values().begin(), input.values().end(), output.values().begin());
    output.touch();
  }
};
using namespace flotelle;
struct ReverseBackend final : HostExecution {
  void for_each(Index n, const std::function<void(Index)> &operation) const override {
    while (n) operation(--n);
  }
};
struct TestSolid final : ConstitutiveModel {
  std::pair<std::string, Index> history_layout() const override { return {"external.strain", 1}; }
  Tensor3 response(const Kinematics &motion, double dt, ConstitutiveState &state) const override {
    state.internal_variables.resize(1);
    state.internal_variables[0] += dt;
    auto result = motion.small_strain();
    result[0][0] += state.internal_variables[0];
    return result;
  }
};
struct TestTransport final : TransportModel {
  double viscosity(double) const override { return 0.002; }
  double conductivity(double, double) const override { return 0; }
};
struct TestTurbulence final : TurbulenceModel {
  TransportCoefficients correction(const TransportFace &f, TransportCoefficients molecular) const override {
    if (f.velocity_gradient.size() != 2 || f.cp <= 0 || molecular.viscosity != 0.002)
      throw Error("wrong transport context");
    return molecular;
  }
};
struct TestGradient final : GradientReconstruction {
  void compute(const Mesh &, std::span<const double>, Index, const Exterior &, std::span<Vec3> g) const override {
    std::fill(g.begin(), g.end(), Vec3{});
  }
};
struct TestArchive final : ExternalArchiveFormat {
  void write(const std::string &path, const Checkpoint &cp) const override {
    NativeArchive{}.write(path + ".payload", cp);
  }
  Checkpoint read(const std::string &path) const override { return NativeArchive{}.read(path + ".payload"); }
};
void register_modules(flotelle::ModuleCatalog &catalog) {
  ::register_test_device(catalog);
  catalog.execution_backends().add("external_reverse", [] { return std::make_unique<ReverseBackend>(); },
                                   {capability(Capability::serial)});
  catalog.archives().add("external", [] { return std::make_unique<TestArchive>(); });
  catalog.bind_archive_extension(".external", "external");
  catalog.constitutive_models().add("external", [] { return std::make_unique<TestSolid>(); });
  catalog.gradients().add("external", [] { return std::make_unique<TestGradient>(); });
  ModuleMetadata transport, turbulence;
  transport.provides_tags.insert("external.molecular");
  turbulence.needs_tags.insert("external.molecular");
  catalog.extension<TransportModels>().add("external", [] { return std::make_unique<TestTransport>(); }, transport);
  catalog.extension<TurbulenceModels>().add("external", [] { return std::make_unique<TestTurbulence>(); }, turbulence);
  using flotelle::Capability;
  auto modes = capability(Capability::serial) | capability(Capability::distributed);
  auto stable = capability(Capability::stable_step);
  ModuleMetadata decay{modes | stable, 0, "scalar_cell"};
  decay.provides_tags.insert("external.decay");
  catalog.cases().add("external_decay", [](flotelle::Mesh &mesh, const flotelle::CaseParameters &, bool) {
    return std::make_unique<DecayCase>(mesh);
  }, decay);
  flotelle::ModuleMetadata method{modes, stable};
  method.needs_tags.insert("external.decay");
  method.config_defaults["stage_fraction"] = "0.5";
  method.config_validators["stage_fraction"] = [](std::string_view value) {
    double fraction = 0;
    const auto end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, fraction);
    return result.ec == std::errc{} && result.ptr == end && fraction >= 0.5 && fraction <= 1;
  };
  catalog.time_steppers().add_configured("external_rk2", [](const auto &config) {
    return std::make_unique<ExternalStepper>(std::stod(config.at("stage_fraction")));
  }, method);
  auto assembled = capability(Capability::assembled);
  auto serial = capability(Capability::serial);
  catalog.shock_sensors().add("full_fallback", [] { return std::make_unique<FullFallback>(); });
  catalog.preconditioners().add("external_physics",
                                [](const flotelle::LinearOperator &op, const flotelle::Configuration &) {
                                  auto stage = op.linearization();
                                  auto flow = dynamic_cast<const flotelle::EulerFvm *>(stage.spatial);
                                  if (!flow || stage.state.size() != op.size() || !(stage.factor > 0))
                                    throw flotelle::Error("missing flow linearization");
                                  auto result = std::make_unique<ExternalPreconditioner>(op);
                                  auto steps = flow->local_steps(stage.state, 1);
                                  for (flotelle::Index i = 0; i < op.size(); ++i)
                                    result->diagonal[i] = 1 + stage.factor / steps[i / flow->variables()];
                                  return result;
                                },
                                {serial, capability(Capability::matrix_free), "euler_conservative"});
  catalog.preconditioners().add("external_probe", [](const flotelle::LinearOperator &op,
      const flotelle::Configuration &) { return std::make_unique<ExternalPreconditioner>(op); },
      {serial, capability(Capability::matrix_free)});
  catalog.preconditioners().add("external_diagonal", flotelle::assembled_factory([](const flotelle::SparseMatrix &matrix,
      const flotelle::Configuration &) { return std::make_unique<ExternalPreconditioner>(matrix); }), {serial, assembled});
  catalog.linear_solvers().add("external_richardson", [] { return std::make_unique<ExternalLinearSolver>(); },
                               {serial | assembled});
  catalog.fluxes().add("external_rusanov", [] { return std::make_unique<ExternalFlux>(); },
                       {0, 0, "euler_conservative"});
  catalog.reconstructions().add("external_constant", [](const flotelle::ReconstructionContext &) {
    return std::make_unique<ExternalReconstruction>();
  });
  catalog.discretizations().add("external_fvm", [](const flotelle::DiscretizationContext &request) {
    auto *gas = dynamic_cast<const flotelle::Euler *>(request.physics);
    auto *boundary = dynamic_cast<const flotelle::FvmBoundarySpecification *>(&request.boundaries);
    if (!gas || !boundary) throw flotelle::Error("external FVM requires Euler and FVM boundaries");
    flotelle::FvmOptions options;
    options.custom_flux = std::make_shared<ExternalFlux>();
    options.custom_reconstruction = std::make_shared<ExternalReconstruction>();
    return std::make_unique<flotelle::EulerFvm>(request.mesh, *gas, options, boundary->conditions);
  }, {flotelle::capability(flotelle::Capability::stable_step), 0, "euler_conservative"});
  catalog.transfers().add("external_copy", [](const flotelle::Mesh &, const flotelle::Mesh &) {
    return std::make_unique<ExternalTransfer>();
  });
}
} // namespace
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1() {
  return {flotelle::plugin_api_version, flotelle::plugin_catalog_sdk_abi(), register_modules};
}
