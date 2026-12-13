// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/auxiliary.h>
#include <flotelle/fvm.h>
#include <flotelle/simulation.h>

namespace flotelle {
ModuleMetadata flow_options(ModuleCatalog &, const std::string &physics, bool viscous, bool ideal);
// Optional face feedback. Each contribution sees the same unmodified base coefficients.
struct TransportClosure {
  virtual ~TransportClosure() = default;
  virtual TransportCoefficients correction(AuxiliaryState, const TransportFace &, TransportCoefficients) const = 0;
};

class FlowCase : public SimulationCase, public StableTimeStep, public CellStateLayout {
public:
  Fields cell_fields() const override;
  Index size() const override { return spatial().size(); }
  Index required_ghost_layers() const override { return spatial().required_ghost_layers(); }
  const SpatialOperator &spatial() const override { return *op_; }
  std::string restart_schema() const override { return system_ ? system_->schema() : std::string{}; }
  void residual(std::span<const double> state, double time, std::span<double> out) const override {
    spatial().residual(state, time, out);
  }
  void after_stage(std::span<double> state, double time) const override { spatial().after_stage(state, time); }
  double stable_step(std::span<const double>, double) const override;
  Vector initial_state() const override;
  void validate(std::span<const double>) const override;
  FieldRegistry output(std::span<const double>, double) const override;

protected:
  void compose(const ModuleCatalog &, Mesh &, const Configuration &, const BoundarySpecification &,
               const CaseParameters &);
  virtual Vector initial_primary() const = 0;
  virtual void validate_primary(std::span<const double>) const = 0;
  virtual FieldRegistry primary_output(std::span<const double> primary, double time,
                                       std::span<const double> full) const = 0;
  std::shared_ptr<CompressiblePhysics> physics_;
  std::shared_ptr<SpatialOperator> op_;
private:
  Index cells_ = 0;
  const AuxiliaryLayout *system_ = nullptr;
};
}
