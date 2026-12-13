// SPDX-License-Identifier: MIT
#include <flotelle/fsi.h>
#include <flotelle/time.h>
using namespace flotelle;
void check(bool x) {
  if (!x)
    throw Error("exchange assertion failed");
}
void curved(int d) {
  Mesh a = Mesh::cartesian(1, 4, d == 2 ? 1 : 3), b = Mesh::cartesian(1, 7, d == 2 ? 1 : 5);
  for (double t : {.07, .1}) {
    auto move = [&](Mesh &mesh) {
      for (auto &p : mesh.points) {
        auto x = p.reference;
        p.current[0] = x[0] + t * (x[1] * x[1] + x[2] * x[2]);
      }
      mesh.rebuild_geometry();
    };
    move(a);
    move(b);
    InterfaceMap map(a, "xmax", b, "xmax");
    Vec3 force{}, moment{}, omega{0, 0, .7}, translation{1, .5, 0};
    double work = 0;
    Vector loads(d * a.points.size());
    auto velocity = [&](Index i) {
      auto x = a.points[i].current;
      return Vec3{x[1] * x[1], x[0], x[2]};
    };
    for (auto &[i, row] : map.rows()) {
      auto x = b.points[i].current;
      auto rigid = map.motion(i, [&](Index j) { return translation + cross(omega, a.points[j].current); });
      check(norm(rigid - translation - cross(omega, x)) < 1e-11);
      Vec3 f{.2 + x[1], .1, x[2]};
      force = force + f;
      moment = moment + cross(x, f);
      work += dot(map.motion(i, velocity), f);
      map.load(i, f, loads, d);
    }
    for (Index i = 0; i < a.points.size(); ++i) {
      Vec3 f{};
      for (int k = 0; k < d; ++k)
        f[k] = loads[i * d + k];
      force = force - f;
      moment = moment - cross(a.points[i].current, f);
      work -= dot(f, velocity(i));
    }
    check(norm(force) + norm(moment) + std::abs(work) < 1e-10);
    a.rebuild_geometry();
    bool failed = false;
    try {
      map.rows();
    } catch (const Error &) {
      failed = true;
    }
    check(failed);
  }
}
void open_flow() {
  auto mesh = Mesh::cartesian(4, 5), structure = Mesh::cartesian(2, 3, 1, {1, 0, 0}, {2, 1, 1});
  LinearElasticity material;
  material.young = 40;
  ElasticityFem solid(structure, material, 2);
  auto fixed = [](Vec3, Index) { return 0.; };
  auto supports = solid.constraints({{"xmax", fixed}, {"ymin", fixed}, {"ymax", fixed}});
  Euler gas;
  auto far = gas.conservative(1, {0, .2, 0}, 1, 2);
  Vector state, displacement(solid.size());
  for (auto &cell : mesh.cells)
    state.insert(state.end(), far.begin(), far.end());
  PlanarFsiOptions controls{"xmax", "xmin"};
  for (auto name : {"xmin", "ymin", "ymax"})
    controls.exterior[name] = {BoundaryKind::far_field, far};
  double t = 0;
  auto step = [&] {
    return advance_deforming_fsi(mesh, gas, state, solid, supports, displacement, t, .001, controls);
  };
  auto before = state;
  controls.max_iterations = 1;
  check(!step().converged && state == before && t == 0 && magnitude(displacement) == 0);
  controls.max_iterations = 60;
  check(step().converged && step().converged && magnitude(displacement) > 0);
}
struct Rate : SpatialOperator {
  Index size() const override { return 1; }
  void residual(std::span<const double>, double, std::span<double> y) const override { y[0] = 1; }
};
struct History : TimeStepper, StepTransaction {
  mutable int count = 0;
  int saved = 0;
  bool enabled = true;
  bool has_side_effects() const override { return true; }
  StepTransaction *transaction() const override { return enabled ? const_cast<History *>(this) : nullptr; }
  void begin() override { saved = count; }
  void rollback() noexcept override { count = saved; }
  void commit() noexcept override {}
  void advance(const SpatialOperator &op, Vector &x, double &t, double dt) const override {
    ++count;
    Vector y(1);
    op.residual(x, t, y);
    x[0] += dt * y[0];
    t += dt;
  }
};
void wave() {
  Rate op;
  History h;
  Vector a{0}, b{1};
  double ta = 0, tb = 0;
  MultirateZone zones[] = {{op, a, ta, h, 2}, {op, b, tb, h, 3}};
  auto coupling = [](Index i, double, std::span<const Vector> x, std::span<double> y) {
    y[0] += x[1 - i][0];
  };
  WaveformPolicy policy;
  policy.interpolate = [](std::span<const Vector> path, double t) {
    return path[Index(t * (path.size() - 1))];
  };
  policy.relaxation = [](Index i, double, double) { return i == 0 ? .5 : 1.; };
  NonlinearOptions opts;
  opts.max_iterations = 1;
  auto step = [&] { return MultirateIntegrator{}.advance_coupled(zones, .1, coupling, opts, policy); };
  check(!step().converged && h.count == 0 && ta == 0);
  opts.max_iterations = 50;
  check(step().converged && h.count == 5);
  policy = {};
  check(step().converged && h.count == 10);
  h.enabled = false;
  bool failed = false;
  try {
    step();
  } catch (const Error &) {
    failed = true;
  }
  check(failed && h.count == 10);
}
int main() {
  curved(2);
  curved(3);
  open_flow();
  wave();
}
