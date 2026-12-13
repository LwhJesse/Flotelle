// SPDX-License-Identifier: MIT
#include <flotelle/flow_case.h>
#include <flotelle/geometry.h>

namespace flotelle {
namespace {
bool wall_kind(BoundaryKind kind) {
  return kind == BoundaryKind::slip_wall || kind == BoundaryKind::no_slip_wall ||
         kind == BoundaryKind::adiabatic_wall || kind == BoundaryKind::isothermal_wall;
}
void ensure_wall_distance(Mesh &mesh, const BoundarySpecification &boundaries) {
  if (mesh.has_cell_metric(wall_distance_metric)) return;
  if (mesh.available_ghost_layers)
    throw Error("partitioned flow is missing global wall-distance metric");
  auto specified = dynamic_cast<const FvmBoundarySpecification *>(&boundaries);
  if (!specified) throw Error("wall distance requires FVM boundary metadata");
  std::vector<std::string> walls;
  for (const auto &[name, condition] : specified->conditions)
    if (wall_kind(condition.kind)) walls.push_back(name);
  if (walls.empty()) throw Error("wall distance requested without a wall boundary");
  auto generator = [walls](const Mesh &grid) { return wall_distance(grid, walls); };
  auto values = generator(mesh);
  mesh.set_cell_metric(std::string(wall_distance_metric), std::move(values), std::move(generator));
}
class FlowSystem : public AuxiliarySystem {
protected:
  const CoupledTransport *transport_;
  std::vector<std::pair<Index, const TransportClosure *>> closures_;
  TransportFeedback feedback(std::span<const double> state, double time) const {
    // Bind once per trial, outside the parallel face loop.
    std::vector<std::pair<AuxiliaryState, const TransportClosure *>> bound;
    for (auto [i, closure] : closures_) bound.emplace_back(view(i, state, time), closure);
    return [bound = std::move(bound)](const TransportFace &face, TransportCoefficients base) {
      auto result = base;
      for (auto &[trial, closure] : bound) {
        auto extra = closure->correction(trial, face, base);
        result.viscosity += extra.viscosity;
        result.conductivity += extra.conductivity;
      }
      return result;
    };
  }
  void primary_residual(std::span<const double> full, double time, std::span<double> out) const override {
    if (closures_.empty()) return AuxiliarySystem::primary_residual(full, time, out);
    transport_->residual_with_transport(primary_state(full), time, out, feedback(full, time));
  }
public:
  FlowSystem(std::shared_ptr<SpatialOperator> op, Models parts, bool viscous)
      : AuxiliarySystem(std::move(op), std::move(parts)),
        transport_(dynamic_cast<const CoupledTransport *>(&primary())) {
    for (Index i = 0; i < models().size(); ++i)
      if (auto closure = dynamic_cast<const TransportClosure *>(models()[i].get())) {
        if (!viscous || !transport_) throw Error("missing coupled viscous transport");
        closures_.emplace_back(i, closure);
      }
  }
};
struct LoadedFlowSystem : FlowSystem, ViscousLoad {
  using FlowSystem::FlowSystem;
  std::pair<Vec3, Vec3> viscous_load(std::span<const double> full, double time,
                                    const std::string &patch, Vec3 origin) const override {
    if (!closures_.empty())
      return transport_->load_with_transport(primary_state(full), time, patch, origin, feedback(full, time));
    return dynamic_cast<const ViscousLoad &>(primary()).viscous_load(primary_state(full), time, patch, origin);
  }
};
}
CellStateLayout::Fields FlowCase::cell_fields() const {
  if (!cells_) throw Error("missing cell state layout");
  Fields fields{{"", (system_ ? system_->primary().size() : size()) / cells_}};
  if (system_)
    for (const auto &field : system_->fields()) {
      if (field.location != Location::cell || field.entities != cells_)
        throw Error("distributed and local stepping require cell fields");
      fields.emplace_back(field.name, field.components);
    }
  return fields;
}
void FlowCase::compose(const ModuleCatalog &catalog, Mesh &mesh, const Configuration &options,
                       const BoundarySpecification &boundaries, const CaseParameters &config) {
  if (!physics_) throw Error("missing flow physics");
  bool needs_wall_distance = false;
  for (const auto &[key, name] : config)
    if (key == "auxiliary" || key.starts_with("auxiliary."))
      needs_wall_distance = needs_wall_distance ||
          catalog.extension<AuxiliaryModels>().describe(name, config).needs_tags.contains(std::string(wall_distance_metric));
  if (needs_wall_distance) ensure_wall_distance(mesh, boundaries);
  DiscretizationContext context{mesh, physics_.get(), options, boundaries, config};
  auto op = catalog.discretizations().create_configured(config.at("discretization"), config, context);
  if (op->size() != context.mesh.cells.size() * context.physics->variables(context.mesh.dimension))
    throw Error("flow case needs cell-centered state");
  AuxiliarySystem::Models models;
  DeviceAuxiliarySystem::Kernels kernels;
  auto device = std::dynamic_pointer_cast<DeviceSpatialOperator>(op);
  bool local = dynamic_cast<const CellTimeSteps *>(op.get()) != nullptr;
  for (const auto &[key, name] : config)
    if (key == "auxiliary" || key.starts_with("auxiliary.")) {
      models.push_back(catalog.extension<AuxiliaryModels>().create_configured(name, config, context));
      local = local && (catalog.extension<AuxiliaryModels>().describe(name, config).provides &
                        capability(Capability::local_step));
      if (device) {
        auto id = auxiliary_kernel_key(options.get<std::string>("backend"), name);
        const auto &registry = catalog.extension<DeviceAuxiliaryKernels>();
        if (!registry.contains(id)) throw Error("missing capability: device auxiliary kernel " + id);
        kernels.push_back(registry.create_configured(id, config, context, *device, *models.back()));
      }
    }
  if (!models.empty()) {
    bool viscous = options.get<bool>("viscous");
    auto wrap = [&]<class Base>() -> std::shared_ptr<SpatialOperator> {
      if (local) return std::make_shared<LocalAuxiliarySystem<Base>>(op, std::move(models), viscous);
      return std::make_shared<Base>(op, std::move(models), viscous);
    };
    if (device)
      op = std::make_shared<DeviceAuxiliarySystem>(device, std::move(models), std::move(kernels));
    else if (dynamic_cast<const ViscousLoad *>(op.get()))
      op = wrap.operator()<LoadedFlowSystem>();
    else
      op = wrap.operator()<FlowSystem>();
  }
  mesh.require_ghost_layers(op->required_ghost_layers());
  op_ = std::move(op);
  cells_ = mesh.cells.size();
  system_ = dynamic_cast<const AuxiliaryLayout *>(op_.get());
}
double FlowCase::stable_step(std::span<const double> state, double cfl) const {
  auto provider = dynamic_cast<const StableTimeStep *>(op_.get());
  if (!provider) throw Error("case has no stable step provider");
  return provider->stable_step(state, cfl);
}
Vector FlowCase::initial_state() const {
  return system_ ? system_->initialize(initial_primary()) : initial_primary();
}
void FlowCase::validate(std::span<const double> state) const {
  validate_primary(system_ ? system_->primary_state(state) : state);
  if (system_) system_->validate(state);
}
FieldRegistry FlowCase::output(std::span<const double> state, double time) const {
  auto fields = primary_output(system_ ? system_->primary_state(state) : state, time, state);
  if (system_) system_->output(fields, state);
  return fields;
}
} // namespace flotelle
