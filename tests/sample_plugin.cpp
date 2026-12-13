// SPDX-License-Identifier: MIT
#include <flotelle/modules.h>
#include <flotelle/fvm.h>
#include <flotelle/time.h>

namespace {
struct VertexDecay final : flotelle::SimulationCase {
  flotelle::Index count;
  double rate;
  VertexDecay(const flotelle::Mesh &mesh, const flotelle::CaseParameters &parameters)
      : count(mesh.points.size()), rate(1) {
    for (const auto &[key, value] : parameters)
      if (key.starts_with("param.") && key != "param.rate")
        throw flotelle::Error("unknown decay parameter: " + key);
    if (auto it = parameters.find("rate"); it != parameters.end()) {
      const auto &[key, value] = *it;
      std::size_t consumed = 0;
      rate = std::stod(value, &consumed);
      if (key != "rate" || consumed != value.size() || !(rate > 0 && std::isfinite(rate)))
        throw flotelle::Error("invalid decay rate");
    }
  }
  flotelle::Index size() const override { return count; }
  flotelle::Vector initial_state() const override { return flotelle::Vector(count, 1); }
  void residual(std::span<const double> state, double, std::span<double> result) const override {
    for (flotelle::Index vertex = 0; vertex < count; ++vertex)
      result[vertex] = -rate * state[vertex];
  }
  flotelle::FieldRegistry output(std::span<const double> state, double) const override {
    flotelle::FieldRegistry fields;
    auto field = std::make_unique<flotelle::Field<>>("amplitude", flotelle::Location::vertex,
                                                     flotelle::FieldRole::primary, count, 1);
    std::copy(state.begin(), state.end(), field->values().begin());
    fields.add(std::move(field));
    return fields;
  }
};
struct PluginEuler final : flotelle::Euler {
  void source(std::span<const double>, flotelle::Vec3, double, int, std::span<double> out) const override {
    std::fill(out.begin(), out.end(), 0);
    out[0] = 0.5;
  }
};
struct PluginFlux final : flotelle::EulerNumericalFlux {
  flotelle::Vector evaluate(const flotelle::Euler &physics, std::span<const double> left,
                            std::span<const double> right, flotelle::Vec3 normal, int dimension,
                            double mesh_speed) const override {
    return flotelle::numerical_flux(physics, flotelle::FluxKind::rusanov, left, right, normal, dimension,
                                    mesh_speed);
  }
};
struct PluginStepper final : flotelle::TimeStepper {
  void advance(const flotelle::SpatialOperator &op, flotelle::Vector &state, double &time,
               double step) const override {
    flotelle::TimeIntegrator(flotelle::IntegratorKind::explicit_euler).step(op, state, time, step);
  }
};
} // namespace
void register_plugin(flotelle::ModuleCatalog &catalog) {
  struct FactoryError final : flotelle::Error {
    FactoryError() : Error("factory failed") {}
    const char *what() const noexcept override { return "plugin factory failure"; }
  };
  catalog.physics().add("throwing_factory", []() -> std::unique_ptr<flotelle::Physics> { throw FactoryError(); });
  flotelle::ModuleMetadata case_metadata;
  case_metadata.restart_version = "decay-v1";
  case_metadata.config_keys = {"param.rate"};
  case_metadata.config_defaults["param.rate"] = "1";
  case_metadata.config_validators["param.rate"] = [](std::string_view setting) {
    try {
      std::size_t used = 0;
      double rate = std::stod(std::string(setting), &used);
      return used == setting.size() && rate > 0 && std::isfinite(rate);
    } catch (...) { return false; }
  };
  catalog.cases().add("vertex_decay", [](const auto &mesh, const auto &parameters, bool) {
    return std::make_unique<VertexDecay>(mesh, parameters);
  }, std::move(case_metadata));
  catalog.physics().add("plugin_euler", [] { return std::make_unique<PluginEuler>(); },
                        {flotelle::capability(flotelle::Capability::calorically_perfect), 0, "euler_conservative"});
  catalog.fluxes().add("plugin_flux", [] { return std::make_unique<PluginFlux>(); });
  catalog.time_steppers().add("plugin_stepper", [] { return std::make_unique<PluginStepper>(); });
  catalog.discretizations().add(
      "plugin_fvm",
      [](const flotelle::DiscretizationContext &request) {
        auto *boundaries = dynamic_cast<const flotelle::FvmBoundarySpecification *>(&request.boundaries);
        if (!boundaries) throw flotelle::Error("plugin FVM requires FVM boundary specifications");
        auto *euler = dynamic_cast<const flotelle::Euler *>(request.physics);
        if (!euler)
          throw flotelle::Error("plugin FVM requires Euler physics");
        flotelle::FvmOptions options;
        options.custom_flux = std::make_shared<PluginFlux>();
        return std::make_unique<flotelle::EulerFvm>(request.mesh, *euler, options, boundaries->conditions);
      }, {flotelle::capability(flotelle::Capability::stable_step), 0, "euler_conservative"});
}
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1() {
  return {flotelle::plugin_api_version, flotelle::plugin_catalog_sdk_abi(), register_plugin};
}
