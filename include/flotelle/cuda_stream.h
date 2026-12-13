// SPDX-License-Identifier: MIT
#pragma once
namespace flotelle {
struct CudaStream {
  virtual ~CudaStream() = default;
  virtual void *native_stream() const = 0;
};
} // namespace flotelle
