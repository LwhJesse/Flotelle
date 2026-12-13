// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <flotelle/cuda_stream.h>
#include <flotelle/face_flux.h>
#include <flotelle/device_fvm.h>
#include <flotelle/fvm.h>
#include <flotelle/modules.h>

namespace flotelle {
namespace {
void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw Error(std::string("CUDA: ") + cudaGetErrorString(code));
}
constexpr int threads = 256;
unsigned blocks(Index n) { return static_cast<unsigned>((n + threads - 1) / threads); }
// Directed cell faces avoid scatter races. The reverse directed face uses
// the same two traces and the opposite normal, including across the seam.
struct Side {
  Index other;
  double normal[3], offset[3], scale;
};
struct Grid {
  Index cells;
  int dim;
  double gamma;
  const Index *start;
  const Side *side;
};
__global__ void gradient(Grid g, const double *u, double *grad) {
  Index c = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= g.cells)
    return;
  int m = g.dim + 2;
  for (int q = 0; q < m; ++q)
    for (int k = 0; k < g.dim; ++k) {
      double s = 0;
      for (Index j = g.start[c]; j < g.start[c + 1]; ++j) {
        auto f = g.side[j];
        s += 0.5 * f.scale * f.normal[k] * (u[c * m + q] + u[f.other * m + q]);
      }
      grad[3 * (c * m + q) + k] = s;
    }
}
__device__ double trace_flux(Grid g, Index c, const Side &f, const double *u, const double *grad, double *v,
                             double *flux) {
  int d = g.dim, m = d + 2;
  double p, un;
  for (int q = 0; q < m; ++q) {
    v[q] = u[c * m + q];
    if (grad)
      for (int k = 0; k < d; ++k)
        v[q] += grad[3 * (c * m + q) + k] * f.offset[k];
  }
  if (!(v[0] > 0))
    return -1;
  ideal_face_flux(v, g.gamma, f.normal, d, flux, p, un);
  if (!(p > 0 && isfinite(p)))
    return -1;
  return fabs(un) + ::sqrt(g.gamma * p / v[0]);
}
__global__ void evaluate(Grid g, const double *u, const double *grad, double *out, double *inv, double factor,
                         int *bad) {
  Index c = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= g.cells)
    return;
  int m = g.dim + 2;
  double rate[5] = {}, diag = 0;
  for (Index j = g.start[c]; j < g.start[c + 1]; ++j) {
    Side f = g.side[j];
    double l[5], r[5], fl[5], fr[5];
    double a = trace_flux(g, c, f, u, grad, l, fl);
    if (a < 0 && grad)
      a = trace_flux(g, c, f, u, nullptr, l, fl);
    for (int k = 0; k < g.dim; ++k)
      f.offset[k] = -f.offset[k];
    double b = trace_flux(g, f.other, f, u, grad, r, fr);
    if (b < 0 && grad)
      b = trace_flux(g, f.other, f, u, nullptr, r, fr);
    if (a < 0 || b < 0) {
      atomicExch(bad, 1);
      return;
    }
    double speed = fmax(a, b);
    diag += 0.5 * f.scale * speed;
    for (int q = 0; q < m; ++q)
      rate[q] -= f.scale * rusanov_component(fl[q], fr[q], speed, l[q], r[q]);
  }
  for (int q = 0; q < m; ++q) {
    if (!isfinite(rate[q]))
      atomicExch(bad, 1);
    out[c * m + q] = rate[q];
    if (inv)
      inv[c * m + q] = 1 / (1 + factor * diag);
  }
}
struct Fvm final : ResidentOperator {
  std::shared_ptr<DeviceBackend> owner;
  DeviceBackend &dev;
  cudaStream_t stream;
  MeshRevision::Token geometry;
  DeviceBuffer<Index> offsets;
  DeviceBuffer<Side> sides;
  DeviceBuffer<> grad;
  DeviceBuffer<int> bad;
  Grid grid;
  Fvm(std::shared_ptr<DeviceBackend> b, const Mesh &mesh, IdealGas gas, bool linear)
      : owner(std::move(b)), dev(*owner),
        stream(static_cast<cudaStream_t>(dynamic_cast<CudaStream &>(dev).native_stream())), geometry(mesh.geometry_token()), offsets(dev, mesh.cells.size() + 1),
        sides(dev, 2 * mesh.faces.size()), grad(dev, linear ? 3 * mesh.cells.size() * (mesh.dimension + 2) : 0),
        bad(dev, 1),
        grid{mesh.cells.size(), mesh.dimension, gas.gamma, offsets.view.data(), sides.view.data()} {
    gas.validate();
    mesh.validate();
    mesh.require_ghost_layers(linear ? 2 : 1);
    if (std::ranges::any_of(mesh.cells, &Cell::quadratic)) throw Error("device FVM requires linear geometry");
    std::vector<Index> start{0};
    std::vector<Side> rows;
    for (auto &p : mesh.points)
      if (norm(p.velocity) > 0)
        throw Error("device FVM requires stationary mesh");
    for (Index c = 0; c < grid.cells; ++c) {
      auto &cell = mesh.cells[c];
      for (auto i : cell.faces) {
        auto &f = mesh.faces[i];
        if (!f.neighbor && !f.periodic_partner)
          throw Error("device FVM requires periodic boundaries");
        auto &peer = f.neighbor ? f : mesh.faces.at(*f.periodic_partner);
        Index other = f.neighbor ? (f.owner == c ? *f.neighbor : f.owner) : peer.owner;
        Vec3 n = (f.owner == c ? 1. : -1.) * f.normal, dx = f.center - cell.center;
        if (linear && norm(dx + peer.center - mesh.cells[other].center) > 1e-11)
          throw Error("device MUSCL requires centered faces");
        rows.push_back({other, {n[0], n[1], n[2]}, {dx[0], dx[1], dx[2]}, f.area / cell.volume});
      }
      start.push_back(rows.size());
    }
    offsets.upload(start);
    dev.copy_to_device(sides.view.data(), rows.data(), rows.size() * sizeof(Side));
  }
  DeviceBackend &backend() const override { return dev; }
  Index required_ghost_layers() const override { return grad.view.empty() ? 1 : 2; }
  Index size() const override { return grid.cells * (grid.dim + 2); }
  void run(std::span<const double> x, std::span<double> y, double *inv = nullptr, double factor = 0) const {
    geometry.check();
    if (x.size() != size() || y.size() != size() || x.data() == y.data())
      throw Error("device residual dimensions or alias");
    auto s = stream;
    check(cudaMemsetAsync(bad.view.data(), 0, sizeof(int), s));
    if (!grad.view.empty())
      gradient<<<blocks(grid.cells), threads, 0, s>>>(grid, x.data(), grad.view.data());
    evaluate<<<blocks(grid.cells), threads, 0, s>>>(grid, x.data(), grad.view.data(), y.data(), inv, factor,
                                                    bad.view.data());
    check(cudaGetLastError());
    int error;
    bad.download({&error, 1});
    if (error)
      throw Error("nonphysical device Euler state");
  }
  void residual(std::span<const double> x, double, std::span<double> y) const override { run(x, y); }
  std::unique_ptr<LinearOperator> stage(std::span<const double>, double) const override;
};
struct Stage final : LinearOperator {
  const Fvm &op;
  double factor;
  DeviceBuffer<> base, temp, minus, inv;
  Stage(const Fvm &f, std::span<const double> x, double dt)
      : op(f), factor(dt), base(f.dev, f.size()), temp(f.dev, f.size()), minus(f.dev, f.size()),
        inv(f.dev, f.size()) {
    if (!(dt > 0 && std::isfinite(dt)))
      throw Error("invalid stage factor");
    op.dev.combine(base.view, 1, x, 0);
    op.run(base.view, minus.view, inv.view.data(), factor);
  }
  Index size() const override { return op.size(); }
  DeviceBackend *device() const override { return &op.dev; }
  std::span<const double> inverse_diagonal() const override { return inv.view; }
  void apply(std::span<const double> x, std::span<double> y) const override {
    double h = 1e-5 / std::max(1., std::sqrt(op.dev.product(x, x)));
    auto sample = [&](double delta, auto result) {
      op.dev.combine(temp.view, 1, base.view, 0);
      op.dev.combine(temp.view, delta, x, 1);
      op.run(temp.view, result);
    };
    sample(-h, minus.view);
    sample(h, y);
    op.dev.combine(y, -1, minus.view, 1);
    op.dev.combine(y, 1, x, -factor / (2 * h));
  }
};
std::unique_ptr<LinearOperator> Fvm::stage(std::span<const double> x, double dt) const {
  return std::make_unique<Stage>(*this, x, dt);
}
} // namespace
void register_cuda_fvm(ModuleCatalog &catalog) {
  auto bind = [&](const std::string &trace, bool linear) {
    catalog.extension<DeviceFvmKernels>().add(fvm_kernel_key("cuda", "euler", "rusanov", trace),
        [linear](const DiscretizationContext &request, const FvmOptions &options,
                 std::shared_ptr<DeviceBackend> backend) {
          const auto &physics = dynamic_cast<const Euler &>(*request.physics);
          const auto &bc = dynamic_cast<const FvmBoundarySpecification &>(request.boundaries);
          const auto &settings = request.parameters;
          if (typeid(physics) != typeid(Euler) || !physics.ideal() || options.viscous ||
              options.positivity_preserver || options.shock_sensor || !bc.operators.empty())
            throw Error("unsupported device FVM physics or correction");
          if (linear && (!settings.contains("limiter") || settings.at("limiter") != "none" ||
                         !settings.contains("gradient") || settings.at("gradient") != "green_gauss"))
            throw Error("device MUSCL requires unlimited Green-Gauss gradients");
          if (!linear && options.custom_gradient) throw Error("unused device gradient");
          for (const auto &face : request.mesh.faces)
            if (!face.neighbor && !bc.periodic(face)) throw Error("device FVM requires periodic boundaries");
          return std::make_unique<Fvm>(std::move(backend), request.mesh, physics.gas, linear);
        });
  };
  bind("first_order", false);
  bind("muscl", true);
}
} // namespace flotelle
