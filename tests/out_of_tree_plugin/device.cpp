// SPDX-License-Identifier: MIT
#include <flotelle/device_fvm.h>
#include <flotelle/modules.h>
#include <cstring>
#include <numeric>

namespace {
using namespace flotelle;
// Host memory emulates a separate address space for the installed SDK test.
struct TestDevice final : DeviceBackend {
  void *allocate(Index bytes) override { return ::operator new(bytes); }
  void release(void *p) override { ::operator delete(p); }
  void copy_to_device(void *d, const void *h, Index bytes) override { std::memcpy(d, h, bytes); }
  void copy_to_host(void *h, const void *d, Index bytes) override { std::memcpy(h, d, bytes); }
  void synchronize() override {}
  void combine(std::span<double> y, double a, std::span<const double> x, double b) override {
    for (Index i = 0; i < x.size(); ++i) y[i] = a * x[i] + (b ? b * y[i] : 0);
  }
  double product(std::span<const double> x, std::span<const double> y) override {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
  }
  void multiply(std::span<double> y, std::span<const double> x, std::span<const double> z) override {
    for (Index i = 0; i < y.size(); ++i) y[i] = x[i] * z[i];
  }
};
struct Decay final : DeviceSpatialOperator {
  std::shared_ptr<DeviceBackend> device;
  Index n;
  double rate;
  Decay(std::shared_ptr<DeviceBackend> d, Index size, double r) : device(std::move(d)), n(size), rate(r) {}
  DeviceBackend &backend() const override { return *device; }
  Index size() const override { return n; }
  void residual(std::span<const double> x, double, std::span<double> out) const override {
    device->combine(out, -rate, x, 0);
  }
};
}
void register_test_device(flotelle::ModuleCatalog &catalog) {
  catalog.execution_backends().add("test_device", [] { return std::make_unique<TestDevice>(); },
                                   {capability(Capability::device)});
  ModuleMetadata kernel{capability(Capability::viscous), capability(Capability::viscous)};
  kernel.restart_version = "decay-v1";
  kernel.config_defaults["test_rate"] = "2";
  kernel.config_validators["test_rate"] = [](std::string_view rate) { return rate == "1" || rate == "2"; };
  catalog.extension<DeviceFvmKernels>().add_configured(
      fvm_kernel_key("test_device", "navier_stokes", "hllc", "first_order"),
      [](const CaseParameters &config, const DiscretizationContext &request, const FvmOptions &,
         std::shared_ptr<DeviceBackend> device) {
        return std::make_unique<Decay>(std::move(device),
            request.mesh.cells.size() * request.physics->variables(request.mesh.dimension),
            std::stod(config.at("test_rate")));
      }, kernel);
}
