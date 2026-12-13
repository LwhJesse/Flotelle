// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <flotelle/cuda_stream.h>
#include <flotelle/memory.h>
#include <flotelle/registry.h>

namespace flotelle {
namespace {
void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw Error(std::string("CUDA: ") + cudaGetErrorString(code));
}
constexpr int threads = 256;
unsigned blocks(Index n) { return static_cast<unsigned>((n + threads - 1) / threads); }
__global__ void update(Index n, double *y, double a, const double *x, double b, const double *z) {
  Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = z ? x[i] * z[i] : a * x[i] + (b == 0 ? 0 : b * y[i]);
}
__global__ void reduce(Index n, const double *x, const double *y, double *result) {
  __shared__ double sum[threads];
  int t = threadIdx.x;
  double s = 0;
  for (Index i = Index(blockIdx.x) * blockDim.x + t; i < n; i += gridDim.x * blockDim.x)
    s += x[i] * (y ? y[i] : 1);
  sum[t] = s;
  for (int k = threads / 2; k; k /= 2) {
    __syncthreads();
    if (t < k)
      sum[t] += sum[t + k];
  }
  if (!t)
    result[blockIdx.x] = sum[0];
}
struct Cuda final : DeviceBackend, CudaStream {
  cudaStream_t stream{};
  double *scratch{};
  Cuda() {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (!count)
      throw Error("CUDA: no devices");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      scratch = static_cast<double *>(allocate(257 * sizeof(double)));
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  }
  ~Cuda() {
    release(scratch);
    cudaStreamDestroy(stream);
  }
  void *allocate(Index n) override {
    void *p = nullptr;
    if (n)
      check(cudaMalloc(&p, n));
    return p;
  }
  void release(void *p) override {
    if (p)
      cudaFree(p);
  }
  void synchronize() override { check(cudaStreamSynchronize(stream)); }
  void copy_to_host(void *h, const void *d, Index n) override {
    check(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, stream));
    synchronize();
  }
  void copy_to_device(void *d, const void *h, Index n) override {
    check(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, stream));
    synchronize();
  }
  void combine(std::span<double> y, double a, std::span<const double> x, double b) override {
    if (y.size() != x.size())
      throw Error("CUDA update dimensions");
    if (y.empty())
      return;
    update<<<blocks(y.size()), threads, 0, stream>>>(y.size(), y.data(), a, x.data(), b, nullptr);
    check(cudaGetLastError());
  }
  void multiply(std::span<double> y, std::span<const double> x, std::span<const double> z) override {
    if (y.size() != x.size() || y.size() != z.size())
      throw Error("CUDA product dimensions");
    if (y.empty())
      return;
    update<<<blocks(y.size()), threads, 0, stream>>>(y.size(), y.data(), 1, x.data(), 0, z.data());
    check(cudaGetLastError());
  }
  double product(std::span<const double> x, std::span<const double> y) override {
    if (y.size() != x.size())
      throw Error("CUDA dot dimensions");
    if (x.empty())
      return 0;
    unsigned n = std::min(256u, blocks(x.size()));
    reduce<<<n, threads, 0, stream>>>(x.size(), x.data(), y.data(), scratch);
    reduce<<<1, threads, 0, stream>>>(n, scratch, nullptr, scratch + 256);
    double value;
    copy_to_host(&value, scratch + 256, sizeof(value));
    return value;
  }
  void *native_stream() const override { return stream; }
};
} // namespace
void register_cuda(Registry<ExecutionBackend> &backends) {
  backends.add("cuda", [] { return std::make_unique<Cuda>(); }, {capability(Capability::device)});
}
} // namespace flotelle
