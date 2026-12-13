// SPDX-License-Identifier: MIT
#include <flotelle/io.h>
#include <flotelle/physics.h>
#include <flotelle/transport.h>
#include <fstream>
using namespace flotelle;
void check(bool value) {
  if (!value)
    throw Error("nodal test failed");
}
Mesh mixed() {
  std::ofstream("mixed.msh") << R"($MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
10
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 0 0 1
6 1 0 1
7 1 1 1
8 0 1 1
9 2 0 0
10 2 0 1
$EndNodes
$Elements
2
1 5 2 1 1 1 2 3 4 5 6 7 8
2 6 2 1 1 2 9 3 6 10 7
$EndElements
)";
  return Mesh::from_gmsh("mixed.msh");
}
void round_trip(const Checkpoint &cp) {
  auto test = [&](auto format, std::string path) {
    format.write(path, cp);
    auto loaded = format.read(path);
    auto layout = NodalLayout::restore(loaded.mesh, loaded.fields);
    check(layout.size() == NodalLayout::restore(cp.mesh, cp.fields).size());
    check(loaded.state == cp.state && loaded.previous_state == cp.previous_state);
    for (Index i = 0; i < cp.mesh.cells.size(); ++i)
      check(loaded.mesh.cells[i].vertices == cp.mesh.cells[i].vertices);
    for (auto &[name, f] : cp.fields.all())
      for (Index k = 0; k < f->time_levels(); ++k)
        check(std::ranges::equal(f->values(k), loaded.fields.at(name).values(k)));
  };
#ifdef FLOTELLE_USE_CGNS
  test(CgnsArchive{}, "nodal.cgns");
#endif
#ifdef FLOTELLE_USE_HDF5
  test(Hdf5Archive{}, "nodal.h5");
#endif
}
void nodal() {
  auto mesh = mixed();
  std::vector<int> orders{3, 3};
  NodalLayout high(mesh, orders), low(mesh, std::vector<int>{1, 1});
  check(high.size() == 104 && high.index(1) == 64);
  auto field = low.field("linear", FieldRole::primary, 1, 2);
  for (Index c = 0; c < 2; ++c)
    for (Index i = 0; i < low.element(c).size(); ++i)
      field.value(low.index(c, i), 0, 1) = mesh.points[mesh.cells[c].vertices[i]].current[0];
  auto up = high.transfer(low, field), down = low.transfer(high, up);
  for (Index i = 0; i < low.size(); ++i)
    check(std::abs(field.value(i, 0, 1) - down.value(i, 0, 1)) < 1e-11);
  int interfaces = 0;
  for (auto &face : mesh.faces)
    if (face.neighbor) {
      ++interfaces;
      auto a = high.element(0).trace_nodes(face), b = high.element(1).trace_nodes(face);
      check(a.size() == 16 && b.size() == 16);
      for (Index i = 0; i < 16; ++i) {
        auto position = [&](Index c, Index j) {
          return map_cell_coordinate(mesh, c, high.element(c).nodes()[j], CoordinateFrame::current);
        };
        check(norm(position(0, a[i]) - position(1, b[i])) < 1e-13);
      }
    }
  check(interfaces == 1);
  ScalarAdvectionDg dg(mesh, Vec3{}, {}, 0, 3);
  auto u = dg.project([](Vec3 x) { return x[0] * x[1] * x[2]; });
  check(u.size() == 104);
  for (Index c = 0; c < 2; ++c) {
    Vec3 r{.22, .31, .44}, x = map_cell_coordinate(mesh, c, r, CoordinateFrame::current);
    check(std::abs(high.element(c).evaluate(std::span(u).subspan(high.index(c), high.element(c).size()), r) -
                   x[0] * x[1] * x[2]) < 1e-11);
  }
  Checkpoint checkpoint{mesh, u};
  checkpoint.fields.add(std::make_unique<Field<>>(high.order_field()));
  checkpoint.fields.add(std::make_unique<Field<>>(up));
  round_trip(checkpoint);
  write_vtu("mixed.vtu", mesh, checkpoint.fields, 0);
  save_checkpoint("mixed.chk", checkpoint);
  auto restored = load_checkpoint("mixed.chk");
  auto layout = NodalLayout::restore(restored.mesh, restored.fields);
  check(restored.state == u && layout.size() == u.size() && layout.index(1) == 64);
  check(std::ranges::equal(up.values(1), restored.fields.at("linear").values(1)));
}
struct Scalar : Physics, NumericalFlux {
  Index variables(int) const override { return 1; }
  bool admissible(std::span<const double> x, int) const override { return std::isfinite(x[0]); }
  void flux(std::span<const double> x, Vec3 n, int, std::span<double> y) const override {
    y[0] = n[0] * x[0];
  }
  double wave_speed(std::span<const double>, Vec3 n, int) const override { return std::abs(n[0]); }
  Vector evaluate(const Physics &, std::span<const double> l, std::span<const double> r, Vec3 n, int,
                  double w) const override {
    return {(n[0] - w) * (n[0] > w ? l[0] : r[0])};
  }
};
void ale(const Physics &p, const NumericalFlux &flux, Vector constant) {
  std::ofstream("ale.msh") << R"($MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
6
1 0 0 0
2 1 0 0
3 0 1 0
4 0.5 -0.04 0
5 0.52 0.53 0
6 0 0.5 0
$EndNodes
$Elements
1
1 9 2 1 1 1 2 3 4 5 6
$EndElements
)";
  Checkpoint cp{Mesh::from_gmsh("ale.msh")};
  NodalLayout l(cp.mesh, std::vector<int>{3});
  cp.fields.add(std::make_unique<Field<>>(l.order_field()));
  for (Index i = 0; i < l.size(); ++i)
    cp.state.insert(cp.state.end(), constant.begin(), constant.end());
  auto start = cp.state;
  std::vector<Vec3> x;
  for (auto &pt : cp.mesh.points)
    x.push_back(pt.current);
  x[4][1] += .012;
  x[1][0] += .02;
  auto saved = cp.mesh.points[4].current;
  cp.mesh.points[4].current = x[4];
  bool stale = false, evaluated = false;
  try {
    advance_ale_dg(cp, p, flux, x, .01, [&](const auto &...) -> Vector {
      evaluated = true;
      return {};
    });
  } catch (const Error &) {
    stale = true;
  }
  check(stale && !evaluated && cp.steps == 0 && cp.state == start);
  cp.mesh.points[4].current = saved;
  advance_ale_dg(cp, p, flux, x, .01);
  round_trip(cp);
  save_checkpoint("ale.chk", cp);
  auto restored = load_checkpoint("ale.chk");
  x[3][1] += .015;
  advance_ale_dg(restored, p, flux, x, .02);
  advance_ale_dg(cp, p, flux, x, .02);
  check(restored.state == cp.state);
  for (Index i = 0; i < start.size(); ++i)
    check(std::abs(cp.state[i] - start[i]) < 1e-11);
  cp.fields.at("previous_coordinates").value(1, 0) += .1;
  bool rejected = false;
  try {
    advance_ale_dg(cp, p, flux, x, .02);
  } catch (const Error &) {
    rejected = true;
  }
  check(rejected && cp.steps == 2 && cp.state == restored.state);
}
void migrate() {
  Checkpoint cp{mixed()};
  NodalLayout layout(cp.mesh, std::vector<int>{2, 2});
  auto field = layout.field("q", FieldRole::primary, 2, 2, DataLayout::soa);
  for (Index c = 0; c < 2; ++c)
    for (auto r : layout.element(c).nodes()) {
      auto x = map_cell_coordinate(cp.mesh, c, r, CoordinateFrame::current);
      field.value(cp.state.size(), 1, 1) = x[1];
      cp.state.push_back(x[0]);
      cp.previous_state.push_back(1 + c);
    }
  cp.fields.add(std::make_unique<Field<>>(std::move(field)));
  cp.fields.add(std::make_unique<Field<>>(layout.order_field()));
  auto token = cp.mesh.geometry_token();
  auto replacement = mixed();
  for (auto &pt : replacement.points)
    if (pt.current[0] == 1 && pt.current[1] == 0)
      pt.current[0] = .8;
  replacement.rebuild_geometry();
  auto before = cp.state;
  bool failed = false;
  try {
    migrate_nodal(cp, Mesh::cartesian(1, 1), std::vector<int>{2});
  } catch (const Error &) {
    failed = true;
  }
  check(failed && cp.state == before && !token.stale());
  migrate_nodal(cp, replacement, std::vector<int>{2, 3});
  check(token.stale());
  auto next = NodalLayout::restore(cp.mesh, cp.fields);
  double mass = 0;
  for (Index c = 0; c < 2; ++c) {
    auto &e = next.element(c);
    for (Index i = 0; i < e.size(); ++i) {
      auto x = map_cell_coordinate(cp.mesh, c, e.nodes()[i], CoordinateFrame::current);
      check(std::abs(cp.state[next.index(c, i)] - x[0]) < 1e-10);
      check(std::abs(cp.fields.at("q").value(next.index(c, i), 1, 1) - x[1]) < 1e-10);
    }
    e.integrate(9, [&](auto q) {
      mass +=
          q.weight * e.evaluate(std::span(cp.previous_state).subspan(next.index(c), e.size()), q.reference);
    });
  }
  check(std::abs(mass - 2) < 1e-11);
}
int main() {
  nodal();
  Scalar scalar;
  ale(scalar, scalar, {1.5});
  Euler gas;
  ale(gas, *make_numerical_flux(FluxKind::rusanov), gas.conservative(1, {.1, .2, 0}, 1, 2));
  migrate();
}
