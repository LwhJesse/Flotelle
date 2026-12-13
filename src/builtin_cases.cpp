// SPDX-License-Identifier: MIT
#include <flotelle/flow_case.h>
#include <flotelle/geometry.h>
#include <flotelle/diagnostics.h>
#include <flotelle/fvm.h>
#include <flotelle/modules.h>
#include <flotelle/transport.h>
#include <limits>
#include <numbers>
#include <sstream>

namespace flotelle {
namespace {
template <class T> T number(const CaseParameters &c, const std::string &key, T fallback) {
  auto it = c.find(key);
  if (it == c.end()) return fallback;
  std::istringstream input(it->second);
  T value{};
  input >> value;
  if (!input || !(input >> std::ws).eof()) throw Error("invalid numeric option: " + key);
  return value;
}
std::string value(const CaseParameters &c, const std::string &key, std::string fallback) {
  auto it = c.find(key);
  return it == c.end() ? fallback : it->second;
}
BoundaryKind boundary_kind(const std::string &name) {
  static const std::map<std::string, BoundaryKind> kinds{
      {"extrapolate", BoundaryKind::extrapolate}, {"dirichlet", BoundaryKind::dirichlet},
      {"neumann", BoundaryKind::neumann}, {"robin", BoundaryKind::robin},
      {"symmetry", BoundaryKind::symmetry}, {"slip_wall", BoundaryKind::slip_wall},
      {"no_slip_wall", BoundaryKind::no_slip_wall}, {"adiabatic_wall", BoundaryKind::adiabatic_wall},
      {"isothermal_wall", BoundaryKind::isothermal_wall}, {"inlet", BoundaryKind::inlet},
      {"outlet", BoundaryKind::outlet}, {"periodic", BoundaryKind::periodic},
      {"far_field", BoundaryKind::far_field}, {"pressure_outlet", BoundaryKind::pressure_outlet},
      {"characteristic", BoundaryKind::characteristic}};
  auto it = kinds.find(name);
  if (it == kinds.end()) throw Error("unknown boundary kind: " + name);
  return it->second;
}
Vector vortex(const CompressiblePhysics &physics, Vec3 point, int dimension) {
  double x = point[0], y = point[1], beta = 2, pi = std::numbers::pi, gamma = physics.heat_capacity_ratio();
  double exponential = std::exp(0.5 * (1 - x * x - y * y));
  double density = std::pow(1 - (gamma - 1) * beta * beta * exponential * exponential / (8 * gamma * pi * pi),
                            1 / (gamma - 1));
  return physics.conservative(density,
      {1 - beta * y * exponential / (2 * pi), 1 + beta * x * exponential / (2 * pi), 0},
      std::pow(density, gamma), dimension);
}
class BuiltinCase final : public FlowCase {
public:
  BuiltinCase(Mesh &mesh, const CaseParameters &config, bool restart, const std::string &name,
              const ModuleCatalog &catalog)
      : mesh_(mesh), name_(name) {
    if (!restart && value(config, "mesh", "").empty() && (name == "vortex" || name == "shu_osher")) {
      Vec3 lower{}, upper{1, 1, 1};
      if (name == "vortex") { lower = {-5, -5, -5}; upper = {5, 5, 5}; }
      if (name == "shu_osher") { lower = {-5, 0, 0}; upper = {5, 1, 1}; }
      mesh_ = Mesh::cartesian(number<Index>(config, "nx", 80), number<Index>(config, "ny", 1),
                              number<Index>(config, "nz", 1), lower, upper,
                              number<int>(config, "dimension", 0));
    }
    if (name == "advection" || name == "diffusion") {
      const auto &method = config.at("discretization");
      std::map<std::string, ScalarBoundary> boundaries;
      Vec3 velocity{};
      double diffusivity = 0;
      if (name == "advection") {
        if (!restart) mesh_.pair_periodic("xmin", "xmax", {1, 0, 0});
        velocity = {1, 0, 0};
        ScalarBoundary periodic;
        periodic.kind = ScalarBoundary::Kind::periodic;
        boundaries = {{"xmin", periodic}, {"xmax", periodic}};
      } else {
        diffusivity = number<double>(config, "diffusivity", 0.01);
        ScalarBoundary zero;
        zero.kind = ScalarBoundary::Kind::dirichlet;
        boundaries = {{"xmin", zero}, {"xmax", zero}, {"ymin", zero}, {"ymax", zero}};
        if (mesh_.dimension == 3) { boundaries.emplace("zmin", zero); boundaries.emplace("zmax", zero); }
      }
      auto initial = [&](Vec3 position) {
        if (name == "advection") {
          double radius = position[0] - 0.3;
          return std::exp(-100 * radius * radius);
        }
        double result = std::sin(std::numbers::pi * position[0]) * std::sin(std::numbers::pi * position[1]);
        if (mesh_.dimension == 3) result *= std::sin(std::numbers::pi * position[2]);
        return result;
      };
      auto scalar_config = make_scalar_configuration();
      scalar_config.set("velocity_x", velocity[0]);
      scalar_config.set("velocity_y", velocity[1]);
      scalar_config.set("velocity_z", velocity[2]);
      scalar_config.set("diffusivity", diffusivity);
      op_ = catalog.discretizations().create_configured(method, config,
          DiscretizationContext{mesh_, nullptr, scalar_config, ScalarBoundarySpecification{boundaries}, config});
      projection_ = dynamic_cast<const ScalarProjection *>(op_.get());
      if (!projection_) throw Error("missing scalar projection interface: " + method);
      if (!restart) initial_ = projection_->project(initial);
      if (!dynamic_cast<const StableTimeStep *>(op_.get()) && op_->size() == mesh_.cells.size()) {
        double min_width = std::numeric_limits<double>::infinity();
        for (const auto &cell : mesh_.cells)
          for (Index face_index : cell.faces)
            min_width = std::min(min_width, cell.volume / mesh_.faces[face_index].area);
        scalar_step_factor_ = name == "advection" ? min_width
            : min_width * min_width / (2 * mesh_.dimension * diffusivity);
      }
      return;
    }
    const auto &physics_name = config.at("physics");
    physics_ = std::dynamic_pointer_cast<CompressiblePhysics>(
        catalog.physics().create_configured(physics_name, config));
    auto *gas = physics_.get();
    if (!gas)
      throw Error("built-in compressible case needs compressible physics");
    const auto model = catalog.physics().describe(physics_name, config);
    bool viscous = model.provides & capability(Capability::viscous);
    FvmBoundarySpecification specification;
    auto &boundaries = specification.conditions;
    if (name == "vortex") {
      if (!restart) {
        mesh_.pair_periodic("xmin", "xmax", {10, 0, 0});
        mesh_.pair_periodic("ymin", "ymax", {0, 10, 0});
      }
      BoundaryCondition periodic;
      periodic.kind = BoundaryKind::periodic;
      boundaries = {{"xmin", periodic}, {"xmax", periodic}, {"ymin", periodic}, {"ymax", periodic}};
    } else if (name == "couette") {
      BoundaryCondition bottom, top;
      bottom.kind = top.kind = BoundaryKind::no_slip_wall;
      top.wall_velocity = {1, 0, 0};
      boundaries = {{"ymin", bottom}, {"ymax", top}};
    }
    double density = number<double>(config, "density", 1), pressure = number<double>(config, "pressure", 1);
    double mach = number<double>(config, "mach", 0.5);
    double angle = number<double>(config, "angle", 0) * std::numbers::pi / 180;
    if (density <= 0 || pressure <= 0 || mach < 0)
      throw Error("free stream needs positive density and pressure and a nonnegative Mach");
    gas->layout(mesh_.dimension)
        .validate(gas->variables(mesh_.dimension), mesh_.dimension, model.state_layout);
    double speed = mach * gas->sound_speed(gas->conservative(density, {}, pressure, mesh_.dimension), mesh_.dimension);
    auto free_stream = gas->conservative(density, {speed * std::cos(angle), speed * std::sin(angle), 0},
                                          pressure, mesh_.dimension);
    for (const auto &[key, setting] : config) if (key.starts_with("bc.")) {
      auto patch = key.substr(3);
      if (!mesh_.available_ghost_layers &&
          !std::ranges::any_of(mesh_.faces, [&](const Face &face) { return face.boundary == patch; }))
        throw Error("unknown mesh boundary: " + patch);
      if (catalog.boundaries().contains(setting)) {
        require_compatible(model, catalog.boundaries().describe(setting, config), setting);
        specification.operators[patch] = catalog.boundaries().create_configured(setting, config, *gas);
        continue;
      }
      BoundaryCondition boundary;
      boundary.kind = boundary_kind(setting);
      boundary.state = free_stream;
      boundary.temperature = number<double>(config, "wall_temperature", 300);
      boundary.pressure = number<double>(config, "outlet_pressure", pressure);
      boundaries[key.substr(3)] = boundary;
    }
    auto fvm_config = make_fvm_configuration();
    fvm_config.set("flux", value(config, "flux", "hllc"));
    fvm_config.set("reconstruction", value(config, "reconstruction", "muscl"));
    fvm_config.set("viscous", viscous);
    fvm_config.set("backend", value(config, "backend", "serial"));
    compose(catalog, mesh_, fvm_config, specification, config);
    variables_ = gas->variables(mesh_.dimension);
    if (restart) return;
    for (const auto &cell : mesh_.cells) {
      auto position = cell.center;
      Vector state;
      if (name == "sod") {
        bool left = position[0] < 0.5;
        state = gas->conservative(left ? 1.0 : 0.125, {}, left ? 1.0 : 0.1, mesh_.dimension);
      } else if (name == "uniform") state = gas->conservative(1, {0.2, 0, 0}, 1, mesh_.dimension);
      else if (name == "freestream") state = free_stream;
      else if (name == "couette") state = gas->conservative(1, {position[1], 0, 0}, 1, mesh_.dimension);
      else if (name == "vortex") state = vortex(*gas, position, mesh_.dimension);
      else if (name == "shu_osher") {
        bool shocked = position[0] < -4;
        state = gas->conservative(shocked ? 3.857143 : 1 + 0.2 * std::sin(5 * position[0]),
                                   shocked ? Vec3{2.629369, 0, 0} : Vec3{},
                                   shocked ? 10.33333 : 1.0, mesh_.dimension);
      }
      if (state.size() != variables_)
        throw Error("compressible layout width mismatch");
      initial_.insert(initial_.end(), state.begin(), state.end());
    }
  }
  Vector initial_primary() const override { return initial_; }
  double stable_step(std::span<const double> state, double cfl) const override {
    if (scalar_step_factor_ > 0) return cfl * scalar_step_factor_;
    return FlowCase::stable_step(state, cfl);
  }
  void validate_primary(std::span<const double> state) const override {
    if (physics_) check_physical(mesh_, *physics_, state);
  }
  FieldRegistry primary_output(std::span<const double> state, double, std::span<const double>) const override {
    FieldRegistry fields;
    Vector values = projection_ ? projection_->means(state) : Vector(state.begin(), state.end());
    if (values.size() != mesh_.cells.size() * variables_) throw Error("invalid case output layout");
    auto field = std::make_unique<Field<>>(name_, Location::cell, FieldRole::primary,
                                           mesh_.cells.size(), variables_);
    std::copy(values.begin(), values.end(), field->values().begin());
    fields.add(std::move(field));
    return fields;
  }
private:
  Mesh &mesh_;
  std::string name_;
  Index variables_ = 1;
  double scalar_step_factor_ = 0;
  Vector initial_;
  const ScalarProjection *projection_ = nullptr;
};
} // namespace
ModuleMetadata flow_options(ModuleCatalog &catalog, const std::string &physics, bool viscous, bool ideal) {
  ModuleMetadata metadata;
  metadata.select("discretization", catalog.discretizations());
  metadata.config_defaults = {{"backend", "serial"}, {"discretization", "euler_fvm"}, {"flux", "hllc"},
                              {"reconstruction", "muscl"}, {"physics", physics}};
  metadata.select("physics", catalog.physics());
  metadata.select("auxiliary", catalog.extension<AuxiliaryModels>());
  metadata.select("auxiliary.*", catalog.extension<AuxiliaryModels>());
  metadata.select("flux", catalog.fluxes());
  metadata.select("reconstruction", catalog.reconstructions());
  metadata.select("backend", catalog.execution_backends());
  metadata.select("positivity", catalog.positivity());
  metadata.select("gradient", catalog.gradients());
  metadata.select("limiter", catalog.limiters());
  metadata.select("shock_sensor", catalog.shock_sensors());
  auto &device_models = catalog.extension<DeviceAuxiliaryKernels>();
  auto device_key = [&device_models](const CaseParameters &config, const std::string &selection) {
    auto id = auxiliary_kernel_key(config.at("backend"), selection);
    if (!device_models.contains(id)) throw Error("missing capability: device auxiliary kernel " + id);
    return id;
  };
  metadata.specializations = [&catalog, &device_models, device_key](const CaseParameters &config) {
    ModuleMetadata::Selections selected;
    if (catalog.execution_backends().describe(config.at("backend"), config).provides & capability(Capability::device))
      for (const auto &[key, name] : config)
        if (key == "auxiliary" || key.starts_with("auxiliary."))
          selected[key] = &device_models.metadata(device_key(config, name));
    return selected;
  };
  metadata.refine = [&catalog, &device_models, device_key, viscous, ideal](
      const CaseParameters &config, ModuleMetadata &result) {
    const auto model = catalog.physics().describe(config.at("physics"), config);
    const auto &method = config.at("discretization");
    const auto space = catalog.discretizations().describe(method, config);
    require_compatible(model,
                       {0, (viscous ? capability(Capability::viscous) : 0) |
                               (ideal ? capability(Capability::calorically_perfect) : 0)},
                       config.at("physics"));
    require_compatible(model, catalog.fluxes().describe(config.at("flux"), config), config.at("flux"));
    require_compatible(model, catalog.reconstructions().describe(config.at("reconstruction"), config), config.at("reconstruction"));
    require_compatible(model, space, method);
    require_compatible(space, {0, model.provides & capability(Capability::viscous)}, method);
    auto backend = catalog.execution_backends().describe(config.at("backend"), config);
    bool resident = backend.provides & capability(Capability::device);
    if (!resident) require_compatible(backend, {0, capability(Capability::serial)}, config.at("backend"));
    auto check_optional = [&](const char *key, const auto &registry) {
      if (auto found = config.find(key); found != config.end())
        require_compatible(model, registry.describe(found->second, config), found->second);
    };
    check_optional("positivity", catalog.positivity());
    check_optional("limiter", catalog.limiters());
    check_optional("shock_sensor", catalog.shock_sensors());
    check_optional("gradient", catalog.gradients());
    result.provides = space.provides;
    const auto distributed = capability(Capability::distributed);
    const auto local = capability(Capability::local_step);
    const auto device = capability(Capability::device);
    result.provides &= ~distributed | backend.provides;
    if (resident) {
      result.needs |= capability(Capability::device);
      require_compatible(space, {0, capability(Capability::device)}, method);
    }
    result.provides_tags = space.provides_tags;
    result.state_layout = model.state_layout;
    for (const auto &[key, selection] : config) {
      if (key != "auxiliary" && !key.starts_with("auxiliary.")) continue;
      auto part = catalog.extension<AuxiliaryModels>().describe(selection, config);
      bool wall_distance = part.needs_tags.erase(std::string(wall_distance_metric)) != 0;
      result.needs |= part.needs & capability(Capability::stage_callback);
      part.needs &= ~capability(Capability::stage_callback);
      require_compatible(model, part, selection);
      if (wall_distance) result.provides_tags.insert(std::string(wall_distance_metric));
      auto support = part.provides;
      if (resident) {
        auto id = device_key(config, selection);
        auto kernel = device_models.describe(id, config);
        result.needs |= kernel.needs & capability(Capability::stage_callback);
        kernel.needs &= ~capability(Capability::stage_callback);
        require_compatible(kernel, {0, device}, id);
        auto available = space;
        available.state_layout = model.state_layout;
        require_compatible(available, kernel, id);
        result.provides_tags.insert(kernel.provides_tags.begin(), kernel.provides_tags.end());
        support &= kernel.provides & DeviceAuxiliarySystem::execution_modes;
      }
      result.provides &= ~(local | distributed) | support;
      result.provides |= capability(Capability::block);
      result.provides_tags.insert(part.provides_tags.begin(), part.provides_tags.end());
      result.state_layout += "+" + key + "=" + selection;
    }
  };
  return metadata;
}
void register_builtin_cases(ModuleCatalog &catalog) {
  catalog.default_case("sod");
  for (std::string name : {"sod", "shu_osher", "vortex", "couette", "uniform", "freestream",
                           "advection", "diffusion"}) {
    ModuleMetadata metadata;
    if (name == "advection" || name == "diffusion") {
      metadata.select("discretization", catalog.discretizations());
      if (name == "diffusion") metadata.config_keys = {"diffusivity"};
      metadata.config_defaults = {{"discretization", "scalar_fvm"}, {"dg_limiter", "none"}};
      metadata.select("backend", catalog.execution_backends());
      metadata.select("dg_limiter", catalog.stage_limiters());
      metadata.refine = [&catalog](const CaseParameters &config, ModuleMetadata &result) {
        const auto &method = config.at("discretization");
        const auto space = catalog.discretizations().describe(method, config);
        if (auto it = config.find("backend"); it != config.end()) {
          ModuleMetadata required;
          required.needs_tags.insert("flotelle.sequential");
          require_compatible(catalog.execution_backends().describe(it->second, config), required, it->second);
        }
        const auto limiter = catalog.stage_limiters().describe(config.at("dg_limiter"), config);
        require_compatible(space, limiter, config.at("dg_limiter"));
        result.needs |= limiter.needs & capability(Capability::stage_callback);
        require_compatible(space, {0, capability(Capability::scalar_projection) | result.needs}, method);
        require_compatible({capability(Capability::serial), 0, space.state_layout}, space, method);
        result.provides = space.provides;
        result.provides_tags = space.provides_tags;
        result.state_layout = space.state_layout;
      };
    } else {
      metadata = flow_options(catalog, name == "couette" ? "navier_stokes" : "euler", name == "couette", name == "vortex");
      metadata.config_keys = {"density", "pressure", "mach", "angle", "wall_temperature", "outlet_pressure"};
      metadata.dependencies["bc.*"] = [&catalog](const std::string &setting) -> const ModuleMetadata & {
        if (catalog.boundaries().contains(setting)) return catalog.boundaries().metadata(setting);
        boundary_kind(setting);
        static const ModuleMetadata builtin;
        return builtin;
      };
    }
    catalog.cases().add(name, [&catalog, name](Mesh &mesh, const CaseParameters &config, bool restart) {
      return std::make_unique<BuiltinCase>(mesh, config, restart, name, catalog);
    }, std::move(metadata));
  }
}
} // namespace flotelle
