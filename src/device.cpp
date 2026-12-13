// SPDX-License-Identifier: MIT
#include <flotelle/memory.h>
#include <flotelle/modules.h>

namespace flotelle {
namespace {
struct DeviceJacobi final : Preconditioner {
  DeviceBuffer<> inverse;
  explicit DeviceJacobi(const LinearOperator &op) : inverse(*op.device(), op.size()) {
    inverse.backend.combine(inverse.view, 1, op.inverse_diagonal(), 0);
  }
  DeviceBackend *device() const override { return &inverse.backend; }
  void apply(std::span<const double> x, std::span<double> y) const override {
    device()->multiply(y, x, inverse.view);
  }
};
struct ResidentRk2 final : TimeStepper {
  void advance(const SpatialOperator &op, Vector &state, double &time, double dt) const override {
    auto *resident = dynamic_cast<const DeviceSpatialOperator *>(&op);
    if (!resident || state.size() != op.size() || !(dt > 0 && std::isfinite(dt)))
      throw Error("resident RK2 requires a matching device operator and positive dt");
    auto &device = resident->backend();
    DeviceBuffer<> base(device, op.size()), stage(device, op.size()), rate(device, op.size());
    base.upload(state);
    op.residual(base.view, time, rate.view);
    device.combine(stage.view, 1, base.view, 0);
    device.combine(stage.view, dt, rate.view, 1);
    op.residual(stage.view, time + dt, rate.view);
    device.combine(stage.view, dt, rate.view, 1);
    device.combine(stage.view, 0.5, base.view, 0.5);
    stage.download(state);
    time += dt;
  }
};
} // namespace
void register_device_modules(ModuleCatalog &catalog) {
  auto gpu = capability(Capability::device);
  catalog.time_steppers().add("resident_rk2", [] { return std::make_unique<ResidentRk2>(); },
                              {gpu, gpu | capability(Capability::stable_step)});
  catalog.preconditioners().add("device_jacobi",
                                [](const LinearOperator &op, const Configuration &) {
                                  if (!op.device())
                                    throw Error("device Jacobi requires device operator");
                                  return std::make_unique<DeviceJacobi>(op);
                                },
                                {gpu, gpu});
}
} // namespace flotelle
