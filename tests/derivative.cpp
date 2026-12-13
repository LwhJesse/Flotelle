// SPDX-License-Identifier: MIT
#include <flotelle/adjoint.h>
#include <flotelle/io.h>
#include <flotelle/parallel.h>
#include <flotelle/time.h>
#include <iostream>
#include <numeric>
using namespace flotelle;
void check(bool ok) {
  if (!ok)
    throw Error("derivative check failed");
}
void reject(auto call) {
  try {
    call();
  } catch (const Error &) {
    return;
  }
  throw Error("missing derivative rejection");
}
double product(const Vector &a, const Vector &b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
Vector seed(Index size, double shift = 0) {
  Vector out(size);
  for (Index i = 0; i < size; ++i)
    out[i] = .17 * std::sin(i * 1.17 + shift);
  return out;
}
Vector initial(Index n) {
  Vector x;
  for (Index i = 0; i < n; ++i) {
    auto u = Euler{}.conservative(1 + .08 * std::sin(i + .4),
                                  {.3 + .07 * std::cos(3 * i), .2 + .03 * std::sin(2 * i), 0},
                                  1 + .1 * std::sin(i * 3 + .2), 2);
    x.insert(x.end(), u.begin(), u.end());
  }
  return x;
}
void verify(const PrimalDerivative &jac, const Vector &x, auto map) {
  auto v = seed(x.size()), jv = jac.jvp(v), w = seed(jv.size(), 1);
  double dual = std::abs(product(jv, w) - product(v, jac.vjp(w)));
  Vector a = x, b = x;
  double h = 2e-6;
  for (Index i = 0; i < x.size(); ++i) {
    a[i] += h * v[i];
    b[i] -= h * v[i];
  }
  auto p = map(a), m = map(b);
  double error = 0;
  for (Index i = 0; i < p.size(); ++i)
    error = std::max(error, std::abs(jv[i] - (p[i] - m[i]) / (2 * h)));
  std::cout << "transpose " << dual << " directional " << error << std::endl;
  check(dual < 1e-11 && error < 1e-7);
}
struct Sensor : ShockSensor {
  double indicator(const Mesh &, std::span<const double> x, Index n, Index i) const override {
    return .2 * x[i * n];
  }
};
struct Positive : PositivityPreserver {
  void enforce(std::span<const double> u, std::span<double> y) const override {
    y[0] = std::max(y[0], u[0] * .99);
  }
};
void spatial() {
  auto mesh = Mesh::cartesian(4, 3);
  NavierStokes gas;
  auto x = initial(12);
  FvmOptions opts;
  for (bool viscous : {true, false}) {
    opts.viscous = viscous;
    if (!viscous) {
      opts.reconstruction = Reconstruction::muscl;
      opts.shock_sensor = std::make_shared<Sensor>();
      opts.positivity_preserver = std::make_shared<Positive>();
    }
    EulerFvm op(mesh, gas, opts);
    auto jac = differentiate(op, x, 0, mesh);
    verify(jac, x, [&](auto u) {
      Vector y(op.size());
      op.residual(u, 0, y);
      return y;
    });
    if (!viscous) {
      Vector flat = x;
      for (Index i = 0; i < 12; ++i)
        flat[i * 4] = 1;
      reject([&] { differentiate(op, flat, 0, mesh); });
      reject([&] { PrimalDerivative([](auto u) { return Vector{std::max(0., u[0])}; }, {0}, mesh); });
    }
  }
}
#ifdef FLOTELLE_USE_MPI
void distributed() {
  MpiRuntime world;
  auto mesh = Mesh::cartesian(8, 2);
  auto part = partition_mesh(mesh, balanced_owners(mesh, 2), world.rank(), 2, 4, 2);
  MpiRuntime rt(world.communicator(), part.halo);
  auto restrict_owned = [&](const Vector &v) {
    Vector out;
    for (Index i = 0; i < part.owned_cells; ++i)
      for (Index k = 0; k < 4; ++k)
        out.push_back(v[4 * part.global_cell_ids[i] + k]);
    return out;
  };
  NavierStokes gas;
  FvmOptions opts;
  opts.viscous = true;
  EulerFvm local(part.local, gas, opts), global(mesh, gas, opts);
  auto x = initial(16), v = seed(64), w = seed(64, 1);
  auto state = restrict_owned(x);
  state.resize(local.size(), -1);
  DistributedDerivative jac(rt, local, state, 0, part.local, 4 * part.owned_cells);
  auto u = restrict_owned(v), z = restrict_owned(w), a = jac.jvp(u), b = jac.vjp(z);
  auto dual = std::abs(rt.sum(product(a, z) - product(u, b)));
  auto reference = differentiate(global, x, 0, mesh);
  auto p = restrict_owned(reference.jvp(v)), q = restrict_owned(reference.vjp(w));
  double error = 0;
  for (Index i = 0; i < a.size(); ++i)
    error = std::max({error, std::abs(a[i] - p[i]), std::abs(b[i] - q[i])});
  error = rt.maximum(error);
  std::cout << "distributed transpose " << dual << " serial difference " << error << std::endl;
  check(error < 1e-7 && dual < 1e-11);
}
#endif
void moving() {
  Mesh mesh = Mesh::cartesian(2, 2);
  for (auto &p : mesh.points)
    p.velocity = {.05 * p.current[1], .04 * p.current[0], 0};
  auto x = moving_inputs(mesh, initial(4));
  auto map = [&](auto u) { return moving_rate(mesh, Euler{}, {}, {}, u, .1, .03); };
  PrimalDerivative jac(map, x, mesh);
  verify(jac, x, map);
  auto dir = seed(x.size());
  std::fill_n(dir.begin(), 16, 0.);
  check(magnitude(jac.jvp(dir)) > 1e-3);
  mesh.rebuild_geometry();
  reject([&] { jac.jvp(dir); });
}
struct Decay : SpatialOperator {
  double k;
  explicit Decay(double a) : k(a) {}
  Index size() const override { return 1; }
  void residual(std::span<const double> x, double t, std::span<double> y) const override {
    y[0] = -k * x[0] + t;
  }
};
void transient() {
  Checkpoint c{Mesh::cartesian(1, 1), {.95}, .1, {1}, .1, 1};
  save_checkpoint("time-gradient.chk", c);
  auto start = load_checkpoint("time-gradient.chk");
  Vector steps{.05, .07, .04, .06};
  auto make = [](const Mesh &, auto p) { return std::make_unique<Decay>(p[0]); };
  auto cost = [](auto x, auto p, double t, double dt) { return dt * (t * x[0] * x[0] + p[0]); };
  for (auto kind : {IntegratorKind::rk2, IntegratorKind::bdf2}) {
    TimeIntegrator integrator(kind);
    auto solve = [&](double h) {
      Decay op(.6 + h);
      double t = c.time, y = 0;
      Vector x{.95 + .3 * h}, prev{1 - .5 * h};
      double last = .1;
      Index count = 1;
      for (double dt : steps) {
        auto saved = x;
        integrator.advance(op, {x, t, prev, last, count++, dt, 0});
        prev = saved;
        last = dt;
        y += cost(x, Vector{op.k}, t, dt);
      }
      return y;
    };
    reject([&] { reverse_time(start, integrator, make, {.6}, Vector{.05, -.1}, cost); });
    auto grad = reverse_time(start, integrator, make, {.6}, steps, cost);
    double error = std::abs(.3 * grad.state[0] - .5 * grad.previous[0] + grad.parameters[0] -
                            (solve(1e-4) - solve(-1e-4)) / 2e-4);
    std::cout << "transient error " << error << std::endl;
    check(error < 1e-7 && std::abs(grad.objective - solve(0)) < 1e-12 && start.state == c.state);
  }
}
int main(int argc, char **argv) {
#ifdef FLOTELLE_USE_MPI
  if (argc > 1) {
    MpiSession session(&argc, &argv);
    distributed();
    return 0;
  }
#endif
  spatial();
  moving();
  transient();
}
