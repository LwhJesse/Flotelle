// SPDX-License-Identifier: MIT
#include <flotelle/adjoint.h>
#include <flotelle/flotelle.h>
#include <flotelle/materials.h>
#include <flotelle/simulation.h>
#include <iostream>
using namespace flotelle;
void check(bool value) {
  if (!value)
    throw Error("closure assertion failed");
}
void rejects(auto f, std::string_view reason) {
  try {
    f();
  } catch (const Error &e) {
    if (std::string_view(e.what()).find(reason) != std::string_view::npos)
      return;
    throw;
  }
  throw Error("expected rejection");
}
struct Extended : CompressiblePhysics {
  Index variables(int) const override { return 5; }
  ConservativeLayout layout(int) const override { return {"aux", 1, 2, {4, 3}}; }
  Vector conservative(double r, Vec3 v, double p, int) const override {
    return {7, r, 2.5 * p + 0.5 * r * dot(v, v), r * v[1], r * v[0]};
  }
  double pressure(std::span<const double> u, int) const override {
    return 0.4 * (u[2] - 0.5 * (u[3] * u[3] + u[4] * u[4]) / u[1]);
  }
  double sound_speed(std::span<const double> u, int d) const override {
    return std::sqrt(1.4 * pressure(u, d) / u[1]);
  }
  bool admissible(std::span<const double> u, int d) const override { return u[1] > 0 && pressure(u, d) > 0; }
  double wave_speed(std::span<const double> u, Vec3, int d) const override { return sound_speed(u, d); }
  void flux(std::span<const double>, Vec3, int, std::span<double> y) const override {
    std::ranges::fill(y, 0);
  }
};
struct AuxDecay : SpatialOperator {
  Index n;
  explicit AuxDecay(Index count) : n(count) {}
  Index size() const override { return n; }
  void residual(std::span<const double> x, double, std::span<double> y) const override {
    std::ranges::fill(y, 0);
    for (Index i = 0; i < n; i += 5)
      y[i] = -x[i];
  }
};
void contracts() {
  PluginHost host;
  auto &c = host.catalog();
  c.physics().add("extended", [] { return std::make_unique<Extended>(); }, {0, 0, "aux"});
  struct Flux : NumericalFlux {
    Vector evaluate(const Physics &, std::span<const double> a, std::span<const double>, Vec3, int,
                    double) const override {
      return Vector(a.size());
    }
  };
  c.fluxes().add("aux", [] { return std::make_unique<Flux>(); }, {0, 0, "aux"});
  c.discretizations().add("aux",
                          [](const DiscretizationContext &ctx) {
                            auto &p = dynamic_cast<const CompressiblePhysics &>(*ctx.physics);
                            check(p.layout(2).density == 1);
                            return std::make_unique<AuxDecay>(ctx.mesh.cells.size() * p.variables(2));
                          },
                          {capability(Capability::serial) | capability(Capability::stable_step), 0, "aux"});
  CaseParameters params{{"case", "uniform"},
                        {"nx", "2"},
                        {"steps", "1"},
                        {"dt", "0.01"},
                        {"physics", "extended"},
                        {"flux", "aux"},
                        {"discretization", "aux"},
                        {"integrator", "backward_euler"},
                        {"checkpoint", "aux.chk"},
                        {"output", "aux.vtu"}};
  auto a = run_case(c, params);
  check(a.state.size() == 10 && std::abs(a.state[0] - 7 / 1.01) < 1e-9 && a.state[4] == 0.2);
  auto archive = c.archives().create("native");
  archive->write("aux.chk", a);
  auto loaded = archive->read("aux.chk");
  check(loaded.identity.at("state_layout") == "aux" && loaded.fields.all().at("uniform")->value(0, 4) == 0.2);
  params["restart"] = "aux.chk";
  auto b = run_case(c, params);
  check(b.steps == 2 && std::abs(b.state[0] - 7 / 1.0201) < 1e-9);
  params.erase("restart");
  params["preconditioner"] = "frozen_wave";
  rejects([&] { run_case(c, params); }, "block");
  rejects([] { ConservativeLayout{"aux", 1, 1, {2, 3}}.validate(5, 2, "aux"); }, "duplicate");
  auto eos = std::make_shared<VanDerWaalsGas>();
  eos->excluded_volume = 0.05;
  eos->attraction = 0.1;
  NavierStokes gas(eos);
  auto mesh = Mesh::cartesian(2, 2);
  auto stream = gas.conservative(1, {0.2, 0, 0}, 2, 2);
  FvmOptions options;
  options.viscous = true;
  EulerFvm op(mesh, gas, options, {{"xmin", {BoundaryKind::far_field, stream}}});
  Vector u, r(op.size());
  for (auto &cell : mesh.cells)
    u.insert(u.end(), stream.begin(), stream.end());
  op.residual(u, 0, r);
  check(magnitude(r) < 1e-11);
  u[3] += 0.03;
  op.residual(u, 0, r);
  EulerPreconditioner pre(Linearization{&op, u, 0, 0.01});
  Vector y(r.size());
  pre.apply(r, y);
  check(magnitude(y) > 0 && std::isfinite(magnitude(y)));
  struct Missing : EquationOfState {
    double pressure(double, double e) const override { return e; }
    double temperature(double, double e) const override { return e; }
  };
  NavierStokes unsupported(std::make_shared<Missing>());
  rejects([&] { EulerFvm bad(mesh, unsupported, options); }, "thermal derivatives");
}
int main() { contracts(); }
