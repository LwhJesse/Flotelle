// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/operator.h>
#include <flotelle/registry.h>
#include <flotelle/linear_operator.h>
#include <flotelle/memory.h>

namespace flotelle {
// Borrowed device spans. The operator retains the backend, borrows the mesh and
// outlives each stage. The stage snapshots its linearization point.
struct ResidentOperator : DeviceSpatialOperator {
  virtual std::unique_ptr<LinearOperator> stage(std::span<const double>, double factor) const = 0;
};
struct DiscretizationContext;
struct FvmOptions;
using DeviceFvmKernels = Registry<DeviceSpatialOperator, const DiscretizationContext &, const FvmOptions &,
                                  std::shared_ptr<DeviceBackend>>;
inline std::string fvm_kernel_key(const std::string &backend, const std::string &physics,
                                  const std::string &flux, const std::string &trace) {
  for (const auto *key : {&backend, &physics, &flux, &trace})
    if (key->find('/') != key->npos) throw Error("invalid device kernel key");
  return backend + "/" + physics + "/" + flux + "/" + trace;
}
} // namespace flotelle
