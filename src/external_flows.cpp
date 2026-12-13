#include <flotelle/diagnostics.h>
#include <flotelle/flow_case.h>
#include <numbers>

namespace flotelle {
namespace {
class ExternalFlow final : public FlowCase {
public:
  ExternalFlow(Mesh &mesh, const CaseParameters &parameters, bool restart, const std::string &name,
               const ModuleCatalog &catalog)
      : mesh_(mesh), plate_(name == "flat_plate") {
    if (mesh.dimension != 2) throw Error("external flow requires a 2D unit grid");
    bool wing = name == "airfoil", wedge = name == "wedge";
    if (!restart) {
      for (auto &point : mesh.points) {
        double axial = point.current[0], radial = point.current[1];
        if (axial < 0 || axial > 1 || radial < 0 || radial > 1)
          throw Error("external flow requires a unit grid");
        if (wing) {
          double angle = 2 * std::numbers::pi * axial;
          double chord = 0.5 * (1 + std::cos(angle));
          double thickness = 0.6 * (0.2969 * std::sqrt(chord) - 0.126 * chord - 0.3516 * chord * chord +
                                    0.2843 * std::pow(chord, 3) - 0.1036 * std::pow(chord, 4));
          Vec3 surface{chord, axial < 0.5 ? thickness : -thickness, 0};
          Vec3 outer{0.5 + 3 * std::cos(angle), 3 * std::sin(angle), 0};
          point.current = surface + radial * (outer - surface);
        } else if (wedge) {
          double ramp = std::max(axial - 0.25, 0.0) * std::tan(std::numbers::pi / 18);
          point.current[1] += (1 - radial) * ramp;
        } else
          point.current[1] *= 0.2;
        point.reference = point.current;
      }
      mesh.rebuild_geometry();
      if (wing)
        mesh.pair_periodic("xmin", "xmax", {});
    }
    const auto &physics = parameters.at("physics");
    physics_ = std::dynamic_pointer_cast<CompressiblePhysics>(
        catalog.physics().create_configured(physics, parameters));
    if (!physics_)
      throw Error("external flow requires compressible physics");
    layout_ = physics_->layout(2);
    layout_.validate(physics_->variables(2), 2, catalog.physics().describe(physics, parameters).state_layout);
    stream_ = physics_->conservative(
        1, {(wedge ? 2 : 0.3) * physics_->sound_speed(physics_->conservative(1, {}, 1, 2), 2), 0, 0}, 1, 2);
    std::map<std::string, BoundaryCondition> boundaries;
    boundaries["ymin"].kind = plate_ ? BoundaryKind::adiabatic_wall : BoundaryKind::slip_wall;
    boundaries["ymax"] = {BoundaryKind::far_field, stream_};
    boundaries["xmin"] = {wing ? BoundaryKind::periodic : BoundaryKind::inlet, stream_};
    boundaries["xmax"].kind = wing ? BoundaryKind::periodic : BoundaryKind::outlet;
    auto options = make_fvm_configuration();
    for (const auto *key : {"flux", "reconstruction", "backend"}) options.set(key, parameters.at(key));
    options.set("viscous", bool(catalog.physics().describe(physics, parameters).provides & capability(Capability::viscous)));
    compose(catalog, mesh, options, FvmBoundarySpecification{std::move(boundaries)}, parameters);
    load_ = dynamic_cast<const ViscousLoad *>(op_.get());
    if (plate_ && !load_) throw Error("flat plate requires wall viscous loads");
    if (stream_.size() != physics_->variables(2))
      throw Error("external flow requires cell-centered state");
  }
  Vector initial_primary() const override {
    Vector state;
    for (Index cell = 0; cell < mesh_.cells.size(); ++cell)
      state.insert(state.end(), stream_.begin(), stream_.end());
    return state;
  }
  void validate_primary(std::span<const double> state) const override { check_physical(mesh_, *physics_, state); }
  double stable_step(std::span<const double> state, double cfl) const override {
    double step = FlowCase::stable_step(state, cfl);
    if (plate_)
      for (const auto &face : mesh_.faces) {
        double width = mesh_.cells[face.owner].volume / face.area;
        step = std::min(step, cfl * width * width / 0.008);
      }
    return step;
  }
  FieldRegistry primary_output(std::span<const double> state, double time,
                               std::span<const double> full) const override {
    FieldRegistry fields;
    for (std::string name : {"pressure", "velocity_x"}) {
      auto field = std::make_unique<Field<>>(name, Location::cell, FieldRole::derived, mesh_.cells.size(), 1);
      for (Index cell = 0; cell < mesh_.cells.size(); ++cell) {
        auto local = state.subspan(cell * stream_.size(), stream_.size());
        field->value(cell, 0) = name == "pressure" ? physics_->pressure(local, 2)
                                                   : local[layout_.momentum.front()] / local[layout_.density];
      }
      fields.add(std::move(field));
    }
    auto load = pressure_force(mesh_, *physics_, state, "ymin").force;
    if (plate_)
      load = load + load_->viscous_load(full, time, "ymin").first;
    auto force = std::make_unique<Field<>>("wall_force", Location::quadrature, FieldRole::derived, 1, 2);
    force->value(0, 0) = load[0];
    force->value(0, 1) = load[1];
    fields.add(std::move(force));
    return fields;
  }

private:
  const Mesh &mesh_;
  bool plate_;
  ConservativeLayout layout_;
  Vector stream_;
  const ViscousLoad *load_ = nullptr;
};
}
void register_external_flows(ModuleCatalog &catalog) {
  ModuleMetadata plate_model;
  plate_model.config_defaults["plate_mu"] = "0.001";
  catalog.extension<TransportModels>().add_configured(
      "plate_transport",
      [](const CaseParameters &parameters) {
        auto transport = std::make_unique<ConstantTransport>();
        const auto &value = parameters.at("plate_mu");
        Index used = 0;
        transport->dynamic_viscosity = std::stod(value, &used);
        if (used != value.size() ||
            !(transport->dynamic_viscosity > 0 && std::isfinite(transport->dynamic_viscosity)))
          throw Error("invalid plate viscosity");
        return transport;
      },
      plate_model);
  for (std::string name : {"wedge", "airfoil", "flat_plate"}) {
    bool plate = name == "flat_plate";
    auto metadata = flow_options(catalog, plate ? "navier_stokes" : "euler", plate, true);
    if (plate) metadata.config_defaults["transport"] = "plate_transport";
    metadata.config_defaults["reconstruction"] = "first_order";
    catalog.cases().add(name, [name, &catalog](Mesh &mesh, const CaseParameters &parameters, bool restart) {
      return std::make_unique<ExternalFlow>(mesh, parameters, restart, name, catalog);
    }, std::move(metadata));
  }
}
}
