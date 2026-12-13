// SPDX-License-Identifier: MIT
#include <flotelle/flow_case.h>
#include <flotelle/geometry.h>
#include <flotelle/memory.h>

namespace {
using namespace flotelle;
// Closed boundaries and conservative interior diffusion. A uniform tracer
// obeys q' = -2q, which gives an independent reference for each stepper.
struct Tracer : AuxiliaryModel {
  const Mesh &mesh;
  ConservativeLayout layout;
  Index width;
  explicit Tracer(const DiscretizationContext &context)
      : mesh(context.mesh), layout(dynamic_cast<const CompressiblePhysics &>(*context.physics).layout(mesh.dimension)),
        width(context.physics->variables(mesh.dimension)) {}
  std::vector<AuxiliaryField> fields() const override { return {{"tracer", mesh.cells.size()}}; }
  void initialize(std::span<const double> primary, std::span<double> own) const override {
    for (Index i = 0; i < own.size(); ++i) own[i] = primary[i * width + layout.density];
  }
  void residual(AuxiliaryState state, std::span<double> rate) const override {
    for (const auto &face : mesh.faces) {
      if (!face.neighbor) continue;
      auto i = face.owner, j = *face.neighbor;
      double flux = 0.01 * face.area * (state.own[j] - state.own[i]) /
                    norm(mesh.cells[j].center - mesh.cells[i].center);
      rate[i] += flux / mesh.cells[i].volume;
      rate[j] -= flux / mesh.cells[j].volume;
    }
  }
  void add_source(AuxiliaryState state, std::span<double> rate) const override {
    for (Index i = 0; i < rate.size(); ++i) rate[i] -= 2 * state.own[i];
  }
  Index required_ghost_layers() const override { return 1; }
  double step_limit(std::span<const double>, std::span<const double>, double cfl) const override {
    return 0.001 * cfl;
  }
};
struct Dependent final : Tracer {
  using Tracer::Tracer;
  std::vector<AuxiliaryField> fields() const override { return {{"dependent", mesh.cells.size()}}; }
  std::vector<std::string> dependencies() const override { return {"tracer"}; }
  void initialize(std::span<const double>, std::span<double> own) const override { std::fill(own.begin(), own.end(), 0); }
  void initialize(AuxiliaryState state, std::span<double> own) const override {
    auto tracer = state.dependencies.field("tracer");
    std::copy(tracer.begin(), tracer.end(), own.begin());
  }
  void residual(AuxiliaryState state, std::span<double> rate) const override {
    auto tracer = state.dependencies.field("tracer");
    for (Index i = 0; i < rate.size(); ++i) rate[i] += tracer[i] - state.own[i];
  }
};
struct WallProbe final : AuxiliaryModel {
  const Mesh &mesh;
  explicit WallProbe(const DiscretizationContext &context) : mesh(context.mesh) {}
  std::vector<AuxiliaryField> fields() const override { return {{"wall_probe", mesh.cells.size()}}; }
  void initialize(std::span<const double>, std::span<double> own) const override {
    auto distance = mesh.cell_metric(wall_distance_metric);
    std::copy(distance.begin(), distance.end(), own.begin());
  }
  void residual(AuxiliaryState, std::span<double>) const override {}
};
struct Pair final : Tracer, TransportClosure {
  double scale;
  Pair(const DiscretizationContext &context, double coefficient) : Tracer(context), scale(coefficient) {
    auto &spec = dynamic_cast<const FvmBoundarySpecification &>(context.boundaries);
    if (!spec.conditions.contains("ymin")) throw Error("missing tracer wall");
  }
  std::vector<AuxiliaryField> fields() const override {
    return {{"q", mesh.cells.size()}, {"r", mesh.cells.size()}};
  }
  void initialize(std::span<const double> primary, std::span<double> own) const override {
    Tracer::initialize(primary, own.first(mesh.cells.size()));
    std::fill(own.begin() + mesh.cells.size(), own.end(), 0.5);
  }
  void add_source(AuxiliaryState state, std::span<double> rate) const override {
    auto n = mesh.cells.size();
    Tracer::add_source(state, rate.first(n));
    for (Index i = 0; i < n; ++i)
      rate[n + i] += state.own[i] * state.primary[i * width + layout.density] - state.own[n + i];
  }
  TransportCoefficients correction(AuxiliaryState state, const TransportFace &face,
                                    TransportCoefficients) const override {
    auto i = face.face.owner, j = face.face.neighbor.value_or(i);
    return {scale * (state.own[i] + state.own[j]) / 2, 0};
  }
  void validate(std::span<const double>, std::span<const double> own) const override {
    for (double value : own) if (value < 0) throw Error("negative transported state");
  }
  Vector local_limits(std::span<const double>, std::span<const double>, double cfl) const override {
    Vector dt;
    for (Index c = 0; c < mesh.owned_cell_count(); ++c)
      dt.push_back((mesh.cells[c].center[0] < 0.5 ? 0.001 : 0.002) * cfl);
    dt.resize(mesh.cells.size(), std::numeric_limits<double>::infinity());
    return dt;
  }
  double step_limit(std::span<const double>, std::span<const double>, double cfl) const override {
    return 0.003 * cfl;
  }
};
struct DeviceDecay final : DeviceAuxiliaryKernel {
  DeviceBackend &backend;
  double factor;
  bool feedback;
  DeviceDecay(DeviceBackend &device, double k, bool coupled = true)
      : backend(device), factor(k), feedback(coupled) {}
  void evaluate(AuxiliaryState state, std::span<double> rate, std::span<double> primary) const override {
    backend.combine(rate, -factor, state.own, 0);
    if (feedback) backend.combine(primary.first(rate.size()), 1, state.own, 1);
  }
};
struct StageTracer final : Tracer {
  using Tracer::Tracer;
  void after_stage(std::span<const double>, std::span<double> own, double time) const override {
    std::fill(own.begin(), own.end(), 1 + time);
  }
  void add_primary_rate(AuxiliaryState state, std::span<double> rate) const override {
    for (Index i = 0; i < state.own.size(); ++i)
      rate[i * width + layout.density] += state.own[i];
  }
  Index required_ghost_layers() const override { return 4; }
};
void register_models(ModuleCatalog &catalog) {
  auto &models = catalog.extension<AuxiliaryModels>();
  auto modes = capability(Capability::distributed) | capability(Capability::local_step);
  auto tracer = [](const DiscretizationContext &context) { return std::make_unique<Tracer>(context); };
  models.add("tracer", tracer, {modes});
  models.add("global_only", tracer);
  models.add("dependent", [](const DiscretizationContext &context) {
    return std::make_unique<Dependent>(context);
  }, {modes});
  ModuleMetadata wall{modes};
  wall.needs_tags.insert(std::string(wall_distance_metric));
  models.add("wall_probe", [](const DiscretizationContext &context) {
    return std::make_unique<WallProbe>(context);
  }, std::move(wall));
#ifdef FLOTELLE_USE_CUDA
  struct Sink final : Tracer {
    using Tracer::Tracer;
    void residual(AuxiliaryState, std::span<double>) const override {}
  };
  models.add("sink", [](const DiscretizationContext &context) { return std::make_unique<Sink>(context); }, {modes});
  catalog.extension<DeviceAuxiliaryKernels>().add(auxiliary_kernel_key("cuda", "sink"),
      [](const DiscretizationContext &, const DeviceSpatialOperator &op, const AuxiliaryModel &) {
        return std::make_unique<DeviceDecay>(op.backend(), 2, false);
      }, {capability(Capability::device)});
#endif
  ModuleMetadata kernel{capability(Capability::device), capability(Capability::viscous)};
  kernel.restart_version = "device-tracer-v1";
  kernel.config_defaults["device_sink"] = "2";
  kernel.config_validators["device_sink"] = [](std::string_view value) { return value == "2" || value == "3"; };
  kernel.refine = [](const CaseParameters &config, ModuleMetadata &metadata) {
    if (config.at("device_sink") == "3") metadata.needs |= capability(Capability::stage_callback);
  };
  catalog.extension<DeviceAuxiliaryKernels>().add_configured(auxiliary_kernel_key("test_device", "tracer"),
      [](const CaseParameters &settings, const DiscretizationContext &, const DeviceSpatialOperator &op,
         const AuxiliaryModel &) {
        return std::make_unique<DeviceDecay>(op.backend(), std::stod(settings.at("device_sink")));
      }, kernel);
  models.add("stage_tracer", [](const DiscretizationContext &context) {
    return std::make_unique<StageTracer>(context);
  }, {capability(Capability::distributed), capability(Capability::stage_callback)});
  ModuleMetadata meta{modes, capability(Capability::viscous)};
  meta.restart_version = "pair-v1";
  meta.config_defaults["pair_mu"] = "0.001";
  meta.config_validators["pair_mu"] = [](std::string_view value) { return value == "0.001" || value == "0"; };
  meta.provides_tags.insert("test.pair");
  models.add_configured("pair", [](const CaseParameters &options, const DiscretizationContext &context) {
    return std::make_unique<Pair>(context, std::stod(options.at("pair_mu")));
  }, meta);
  ModuleMetadata pre{capability(Capability::serial), capability(Capability::block)};
  pre.refine = [](const CaseParameters &, ModuleMetadata &description) {
    description.needs_tags.insert("test.pair");
  };
  struct Check final : Preconditioner {
    void apply(std::span<const double> x, std::span<double> y) const override {
      std::copy(x.begin(), x.end(), y.begin());
    }
  };
  catalog.preconditioners().add("pair_check", [](const LinearOperator &op, const Configuration &) {
    auto stage = op.linearization();
    auto &system = dynamic_cast<const AuxiliarySystem &>(*stage.spatial);
    auto state = system.view(0, stage.state, stage.time);
    if (!(stage.factor > 0) || state.own.size() * 2 != state.primary.size() ||
        !dynamic_cast<const TransportClosure *>(system.models().front().get()))
      throw Error("wrong block linearization");
    return std::make_unique<Check>();
  }, pre);
}
}
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1() {
  return {flotelle::plugin_api_version, flotelle::plugin_catalog_sdk_abi(), register_models};
}
