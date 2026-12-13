// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/modules.h>

namespace flotelle {
// Packed in declaration order, entity-major within each field, as in advance_fields.
struct AuxiliaryField {
  std::string name;
  Index entities, components = 1;
  Location location = Location::cell;
};
class AuxiliaryDependencies {
public:
  bool contains(std::string_view name) const;
  std::span<const double> field(std::string_view name) const;
private:
  friend class AuxiliaryLayout;
  AuxiliaryDependencies(std::span<const AuxiliaryField> fields, std::span<const Index> offsets,
                        std::span<const Index> allowed, std::span<const double> state)
      : fields_(fields), offsets_(offsets), allowed_(allowed), state_(state) {}
  std::span<const AuxiliaryField> fields_;
  std::span<const Index> offsets_, allowed_;
  std::span<const double> state_;
};
struct AuxiliaryState {
  std::span<const double> primary, own;
  AuxiliaryDependencies dependencies;
  double time;
};
struct AuxiliaryModel {
  virtual ~AuxiliaryModel() = default;
  virtual std::vector<AuxiliaryField> fields() const = 0;
  // Names of fields owned by other auxiliary models that this model may read.
  // Dependencies are read-only and resolved by field name, never by packed offset.
  virtual std::vector<std::string> dependencies() const { return {}; }
  virtual void initialize(std::span<const double> primary, std::span<double> own) const = 0;
  virtual void initialize(AuxiliaryState state, std::span<double> own) const { initialize(state.primary, own); }
  virtual void residual(AuxiliaryState, std::span<double> rate) const = 0;
  virtual void add_source(AuxiliaryState, std::span<double>) const {}
  virtual void add_primary_rate(AuxiliaryState, std::span<double>) const {}
  virtual void after_stage(std::span<const double>, std::span<double>, double) const {}
  virtual void after_stage(AuxiliaryState state, std::span<double> own) const {
    after_stage(state.primary, own, state.time);
  }
  virtual void validate(std::span<const double>, std::span<const double>) const {}
  virtual void validate(AuxiliaryState state) const { validate(state.primary, state.own); }
  virtual Index required_ghost_layers() const { return 0; }
  // Empty means no additional per-cell restriction. Both bounds apply.
  virtual Vector local_limits(std::span<const double>, std::span<const double>, double) const {
    return {};
  }
  virtual Vector local_limits(AuxiliaryState state, double cfl) const {
    return local_limits(state.primary, state.own, cfl);
  }
  // An unconstrained block leaves the primary CFL bound unchanged.
  virtual double step_limit(std::span<const double>, std::span<const double>, double) const {
    return std::numeric_limits<double>::infinity();
  }
  virtual double step_limit(AuxiliaryState state, double cfl) const {
    return step_limit(state.primary, state.own, cfl);
  }
};
using AuxiliaryModels = Registry<AuxiliaryModel, const DiscretizationContext &>;

class AuxiliaryLayout {
public:
  using Models = std::vector<std::shared_ptr<const AuxiliaryModel>>;
  AuxiliaryLayout(std::shared_ptr<const SpatialOperator> primary, Models models);
  Index packed_size() const { return offsets_.back(); }
  Index ghost_layers() const;
  const auto &fields() const { return fields_; }
  const SpatialOperator &primary() const { return *primary_; }
  const Models &models() const { return models_; }
  const std::string &schema() const { return schema_; }
  std::span<const double> primary_state(std::span<const double>) const;
  AuxiliaryState view(Index model, std::span<const double> state, double time) const;
  Vector initialize(Vector primary) const;
  void validate(std::span<const double>) const;
  void output(FieldRegistry &, std::span<const double>) const;
protected:
  double stable_limit(std::span<const double>, double) const;
  std::span<double> block(Index i, std::span<double> state) const;
  std::shared_ptr<const SpatialOperator> primary_;
  Models models_;
  std::vector<Index> offsets_;
private:
  std::vector<AuxiliaryField> fields_;
  std::vector<Index> field_offsets_, field_models_, initialization_order_;
  std::vector<std::vector<Index>> dependencies_;
  std::string schema_;
};

class AuxiliarySystem : public SpatialOperator, public StableTimeStep, public AuxiliaryLayout {
public:
  AuxiliarySystem(std::shared_ptr<const SpatialOperator> primary, Models models);
  AuxiliarySystem(const AuxiliarySystem &) = delete;
  AuxiliarySystem &operator=(const AuxiliarySystem &) = delete;
  Index size() const override { return packed_size(); }
  Index required_ghost_layers() const override { return ghost_layers(); }
  void residual(std::span<const double>, double, std::span<double>) const override;
  void after_stage(std::span<double>, double) const override;
  double stable_step(std::span<const double> state, double cfl) const override { return stable_limit(state, cfl); }

protected:
  virtual void primary_residual(std::span<const double> full, double, std::span<double>) const;
  Vector combined_steps(std::span<const double>, double) const;
  void update_cells(std::span<double>, std::span<const double>, double) const;

private:
  BlockSpatialOperator blocks_;
};

// Opt in only for cell fields and a primary that supplies per-cell increments.
template<class Base = AuxiliarySystem> class LocalAuxiliarySystem final : public Base, public CellTimeSteps {
public:
  using Base::Base;
  Vector local_steps(std::span<const double> state, double cfl) const override {
    return this->combined_steps(state, cfl);
  }
  void local_update(std::span<double> state, std::span<const double> rate, double cfl) const override {
    this->update_cells(state, rate, cfl);
  }
};

// All spans below are resident on the primary operator's backend. Write the
// complete model rate and optionally accumulate feedback into the primary rate.
struct DeviceAuxiliaryKernel {
  virtual ~DeviceAuxiliaryKernel() = default;
  virtual void evaluate(AuxiliaryState, std::span<double> rate, std::span<double> primary_rate) const = 0;
  virtual void after_stage(AuxiliaryState, std::span<double>) const {}
};
using DeviceAuxiliaryKernels = Registry<DeviceAuxiliaryKernel, const DiscretizationContext &,
                                        const DeviceSpatialOperator &, const AuxiliaryModel &>;
std::string auxiliary_kernel_key(const std::string &backend, const std::string &model);
class DeviceAuxiliarySystem final : public DeviceSpatialOperator, public StableTimeStep, public AuxiliaryLayout {
public:
  // The resident adapter operates on a single device with a global increment.
  static constexpr auto execution_modes = capability(Capability::serial) | capability(Capability::device);
  using Kernels = std::vector<std::shared_ptr<DeviceAuxiliaryKernel>>;
  DeviceAuxiliarySystem(std::shared_ptr<const DeviceSpatialOperator>, Models, Kernels);
  Index size() const override { return packed_size(); }
  Index required_ghost_layers() const override { return ghost_layers(); }
  DeviceBackend &backend() const override;
  double stable_step(std::span<const double> host, double cfl) const override { return stable_limit(host, cfl); }
  void residual(std::span<const double>, double, std::span<double>) const override;
  void after_stage(std::span<double>, double) const override;
private:
  Kernels kernels_;
};
} // namespace flotelle
