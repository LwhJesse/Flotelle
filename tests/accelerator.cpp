// SPDX-License-Identifier: MIT
#include <flotelle/device_fvm.h>
#include <flotelle/modules.h>
#include <flotelle/simulation.h>
#include <flotelle/fvm.h>
#include <flotelle/parallel.h>
#include <iostream>

using namespace flotelle;
void require(bool ok) {
  if (!ok)
    throw Error("accelerator comparison failed");
}
int main(int argc, char **argv) {
  PluginHost host;
  auto &catalog = host.catalog();
  auto backend = catalog.execution_backends().create("cuda");
  require(!dynamic_cast<HostExecution *>(backend.get()));
  auto &gpu = dynamic_cast<DeviceBackend &>(*backend);
#ifdef FLOTELLE_USE_MPI
  if (argc > 1) {
    MpiSession session(&argc, &argv);
    MpiRuntime world;
    require(world.size() == 2);
    int rank = int(world.rank());
    MpiRuntime runtime(MPI_COMM_WORLD, {2, {{1 - rank, {0}, {2}}}});
    Vector x = {double(rank), rank + 2., 7, 9, 0, 0};
    DeviceBuffer<> field(gpu, x.size());
    field.upload(x);
    require(runtime.exchange_staged(field.view, gpu) == 4 * sizeof(double));
    field.download(x);
    require(x == Vector{double(rank), rank + 2., 7, 9, 1. - rank, 3. - rank});
    return 0;
  }
#endif
  auto caps = capability(Capability::device) | capability(Capability::matrix_free);
  require(linear_compatibility_issue(catalog, {caps}, "fgmres", "device_jacobi").empty());
  require(!linear_compatibility_issue(catalog, {caps}, "fgmres", "ilu0").empty());
  CaseParameters config{{"case", "vortex"}, {"nx", "12"}, {"ny", "12"}, {"steps", "3"}, {"dt", "0.001"},
                        {"flux", "rusanov"}, {"reconstruction", "muscl"}, {"limiter", "none"},
                        {"gradient", "green_gauss"}, {"integrator", "rk2"}};
  auto reference = run_case(catalog, config);
  config["backend"] = "cuda";
  auto rejects = [&](CaseParameters request) {
    try { run_case(catalog, request); } catch (const Error &) { return; }
    throw Error("unsupported device configuration accepted");
  };
  rejects(config);
  config["integrator"] = "resident_rk2";
  auto result = run_case(catalog, config);
  require(result.steps == 3 && result.state.size() == reference.state.size());
  for (Index i = 0; i < result.state.size(); ++i)
    require(std::abs(result.state[i] - reference.state[i]) < 1e-11);
  for (auto [key, value] : CaseParameters{{"flux", "hllc"}, {"gradient", "least_squares"},
       {"limiter", "minmod"}, {"bc.xmin", "extrapolate"}, {"physics", "navier_stokes"}}) {
    auto request = config;
    request[key] = value;
    rejects(request);
  }
  auto model = catalog.physics().create("euler");
  auto &physics = dynamic_cast<Euler &>(*model);
  for (int d : {2, 3})
    for (auto method : {Reconstruction::first_order, Reconstruction::muscl}) {
      Mesh mesh = Mesh::cartesian(8, 6, d == 2 ? 1 : 4);
      std::map<std::string, BoundaryCondition> bc;
      for (int k = 0; k < d; ++k) {
        std::string axis(1, "xyz"[k]);
        Vec3 shift{};
        shift[k] = 1;
        mesh.pair_periodic(axis + "min", axis + "max", shift);
        bc[axis + "min"] = bc[axis + "max"] = {BoundaryKind::periodic};
      }
      FvmOptions options;
      options.gradient = GradientKind::green_gauss;
      options.reconstruction = method;
      options.limiter = LimiterKind::none;
      EulerFvm cpu(mesh, physics, options, bc);
      auto settings = make_fvm_configuration();
      settings.set("backend", std::string("cuda"));
      settings.set("reconstruction", std::string(method == Reconstruction::muscl ? "muscl" : "first_order"));
      CaseParameters parameters;
      if (method == Reconstruction::muscl) parameters = {{"limiter", "none"}, {"gradient", "green_gauss"}};
      auto op = std::dynamic_pointer_cast<ResidentOperator>(catalog.discretizations().create(
          "euler_fvm", DiscretizationContext{mesh, &physics, settings, FvmBoundarySpecification{bc}, parameters}));
      require(op != nullptr);
      auto &device = op->backend();
      Index n = cpu.size();
      Vector u, r(n), y(n), v(n);
      for (auto &cell : mesh.cells) {
        auto x = cell.center;
        auto a = physics.conservative(1 + 0.04 * sin(6 * x[0]), {0.2 + x[1] * 0.03, 0.1, 0.05},
                                      1 + 0.02 * cos(7 * x[d - 1]), d);
        u.insert(u.end(), a.begin(), a.end());
      }
      DeviceBuffer<> state(device, n), out(device, n), rhs(device, n), solution(device, n);
      state.upload(u);
      cpu.residual(u, 0, r);
      for (int i = 0; i < 3; ++i)
        op->residual(state.view, 0, out.view);
      out.download(y);
      double err = 0;
      Vector mass(d + 2);
      for (Index i = 0; i < n; ++i) {
        require(std::abs(r[i] - y[i]) < 1e-11);
        err = std::max(err, std::abs(r[i] - y[i]));
        mass[i % (d + 2)] += mesh.cells[i / (d + 2)].volume * y[i];
        v[i] = 0.02 * sin(i * 1.234);
      }
      require(magnitude(mass) < 1e-12);
      auto stage = op->stage(state.view, 0.002);
      auto pre = catalog.preconditioners().create("device_jacobi", *stage, Configuration{});
      auto solver = catalog.linear_solvers().create("fgmres");
      auto plus = u, minus = u;
      double h = 1e-5;
      for (Index i = 0; i < n; ++i) {
        plus[i] += h * v[i];
        minus[i] -= h * v[i];
      }
      cpu.residual(plus, 0, r);
      cpu.residual(minus, 0, y);
      for (Index i = 0; i < n; ++i)
        r[i] = v[i] - 0.002 * (r[i] - y[i]) / (2 * h);
      rhs.upload(r);
      solution.upload(Vector(n));
      auto info = solver->solve(*stage, rhs.view, solution.view, *pre, 1e-9, 60);
      solution.download(y);
      for (Index i = 0; i < n; ++i)
        y[i] -= v[i];
      std::cout << d << "D residual " << err << " conservation " << magnitude(mass) << " solution "
                << magnitude(y) << " iterations " << info.iterations << std::endl;
      require(info.converged && magnitude(y) < 1e-8);
      mesh.rebuild_geometry();
      try {
        op->residual(state.view, 0, out.view);
        return 1;
      } catch (const Error &) {
      }
    }
}
