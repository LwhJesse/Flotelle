// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <new>

namespace flotelle {
enum class MemorySpace { host, device };
template <class T, Index Alignment = 64> class AlignedBuffer {
public:
  explicit AlignedBuffer(Index count) : size_(count) {
    if (count) {
      data_ = static_cast<T *>(::operator new[](count * sizeof(T), std::align_val_t{Alignment}));
      Index constructed = 0;
      try {
        for (; constructed < count; ++constructed)
          new (data_ + constructed) T{};
      } catch (...) {
        for (Index i = 0; i < constructed; ++i)
          data_[i].~T();
        ::operator delete[](data_, std::align_val_t{Alignment});
        throw;
      }
    }
  }
  ~AlignedBuffer() {
    for (Index i = 0; i < size_; ++i)
      data_[i].~T();
    if (data_)
      ::operator delete[](data_, std::align_val_t{Alignment});
  }
  AlignedBuffer(const AlignedBuffer &) = delete;
  AlignedBuffer &operator=(const AlignedBuffer &) = delete;
  AlignedBuffer(AlignedBuffer &&other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  T &operator[](Index i) { return data_[i]; }
  const T &operator[](Index i) const { return data_[i]; }
  std::span<T> view() { return {data_, size_}; }

private:
  T *data_ = nullptr;
  Index size_ = 0;
};
struct DeviceMemory {
  virtual ~DeviceMemory() = default;
  virtual void *allocate(Index bytes) = 0;
  virtual void release(void *pointer) = 0;
  virtual void copy_to_device(void *device, const void *host, Index bytes) = 0;
  virtual void copy_to_host(void *host, const void *device, Index bytes) = 0;
  virtual void synchronize() = 0;
};
struct DeviceBackend : virtual ExecutionBackend, DeviceMemory {
  virtual void combine(std::span<double> y, double a, std::span<const double> x, double b) = 0;
  virtual double product(std::span<const double>, std::span<const double>) = 0;
  virtual void multiply(std::span<double>, std::span<const double>, std::span<const double>) = 0;
};
template <class T = double> struct DeviceBuffer {
  DeviceBackend &backend;
  std::span<T> view;
  DeviceBuffer(DeviceBackend &b, Index n)
      : backend(b), view(static_cast<T *>(b.allocate(n * sizeof(T))), n) {}
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  ~DeviceBuffer() { backend.release(view.data()); }
  void upload(std::span<const T> x) const {
    if (x.size() != view.size())
      throw Error("device upload size mismatch");
    backend.copy_to_device(view.data(), x.data(), x.size_bytes());
  }
  void download(std::span<T> x) const {
    if (x.size() != view.size())
      throw Error("device download size mismatch");
    backend.copy_to_host(x.data(), view.data(), x.size_bytes());
  }
};
class Workspace {
public:
  std::span<double> doubles(Index count) {
    if (buffer_.size() < count)
      buffer_.resize(count);
    return {buffer_.data(), count};
  }

private:
  Vector buffer_;
};
} // namespace flotelle
