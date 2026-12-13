// SPDX-License-Identifier: MIT
#include <flotelle/simulation.h>
#include <flotelle/flow_case.h>
#include <flotelle/parallel.h>
#include <flotelle/partitioned_case.h>
#include <flotelle/fem.h>
#include <flotelle/fvm.h>
#include <filesystem>

using namespace flotelle;
#ifdef FLOTELLE_USE_MPI
static void exercise_partitions(ModuleCatalog &catalog, const MpiRuntime &rt) {
  auto require = [&](bool ok) {
    if (rt.maximum(!ok) != 0) throw Error("external partition check failed");
  };
  auto same = [&](const Vector &a, const Vector &b) {
    require(a.size() == b.size());
    bool match = true;
    for (Index i = 0; i < a.size(); ++i) match &= std::abs(a[i] - b[i]) < 1e-12;
    require(match);
  };
  CaseParameters flow{{"case", "sod"}, {"nx", "16"}, {"ny", "4"}, {"physics", "navier_stokes"},
                      {"discretization", "euler_fvm"}, {"reconstruction", "first_order"}, {"flux", "hllc"},
                      {"auxiliary", "tracer"}, {"integrator", "ssp_rk3"}, {"steps", "3"}};
  auto cap = capability(Capability::distributed);
  require(catalog.cases().describe("sod", flow).provides & cap);
  auto other = flow;
  other["backend"] = "external_reverse";
  require(!(catalog.cases().describe("sod", other).provides & cap));
  other = flow;
  other["auxiliary"] = "global_only";
  bool refused = false;
  try { run_case(catalog, other, rt); }
  catch (const Error &e) { refused = std::string(e.what()).find("distributed") != std::string::npos; }
  require(refused);
  other = flow;
  other["integrator"] = "bdf2";
  refused = false;
  try { run_case(catalog, other, rt); }
  catch (const Error &e) { refused = std::string(e.what()).find("distributed") != std::string::npos; }
  require(refused);
  auto reference = run_case(catalog, flow);
  auto split = flow;
  split["steps"] = "1";
  auto first = run_case(catalog, split, rt);
  require(first.time == 0.0002 && first.fields.at("tracer").value(7, 0) < 0.99960008);
  if (!rt.rank()) save_checkpoint(catalog, "distributed.chk", first);
  rt.barrier();
  split["restart"] = "distributed.chk";
  split["steps"] = "2";
  auto restarted = run_case(catalog, split, rt);
  same(restarted.state, reference.state);
  same(restarted.previous_state, reference.previous_state);
  if (!rt.rank()) std::filesystem::remove("distributed.chk");

  auto factory = [&](Mesh &mesh) { return catalog.cases().create("sod", mesh, flow, true); };
  auto problem = factory(first.mesh);
  auto fields = dynamic_cast<const CellStateLayout &>(*problem).cell_fields();
  Vector metric(first.mesh.cells.size());
  for (Index c = 0; c < metric.size(); ++c) metric[c] = first.mesh.cells[c].center[0] + 2 * first.mesh.cells[c].center[1];
  first.mesh.set_cell_metric("test.partition_metric", metric);
  auto owners = balanced_owners(first.mesh, rt.size());
  auto p = partition_mesh(first.mesh, owners, rt.rank(), rt.size(), 5, *problem);
  auto verify_metric = [&] {
    auto local_metric = p.local.cell_metric("test.partition_metric");
    bool ok = local_metric.size() == p.global_cell_ids.size();
    if (ok)
      for (Index c = 0; c < local_metric.size(); ++c)
        ok = ok && local_metric[c] == metric[p.global_cell_ids[c]];
    require(ok);
  };
  verify_metric();
  auto data = partition_state(first, fields, p);
  auto layout = data.cell_layout;
  auto poison_ghosts = [&] {
    for (auto rows : {&data.state, &data.previous_state})
      std::fill(rows->begin() + p.halo.components * p.owned_cells, rows->end(), std::numeric_limits<double>::quiet_NaN());
  };
  auto original = data;
  poison_ghosts();
  save_partition_checkpoint(catalog, "aux.chk", p, data, rt);
  data = load_partition_checkpoint(catalog, "aux.chk", p, rt);
  same(data.state, original.state);
  same(data.previous_state, original.previous_state);
  require(data.identity == first.identity && !layout.empty() && data.cell_layout == layout);
  std::filesystem::remove("aux.rank" + std::to_string(rt.rank()) + ".chk");
  auto before = p.owned_cells;
  rebalance(p, rt, Vector(before, rt.rank() ? 1 : 3), data);
  require(before != p.owned_cells && p.owned_cells < p.local.cells.size() &&
          p.local.owned_cell_count() == p.owned_cells && data.identity == first.identity);
  verify_metric();
  auto expected = partition_state(first, fields, p);
  same(data.state, expected.state);
  same(data.previous_state, expected.previous_state);
  auto method = catalog.time_steppers().describe("ssp_rk3", flow);
  struct BadTrial final : TimeStepper {
    void advance(const SpatialOperator &, Vector &, double &, double) const override { throw Error("missing context"); }
    void advance(const SpatialOperator &, Context ctx) const override {
      ctx.time += ctx.dt;
      if (ctx.runtime.rank() == 0) ctx.state.back() = std::numeric_limits<double>::quiet_NaN();
    }
  };
  bool rejected = false;
  try { advance_partition(data, p, fields, factory, BadTrial{}, method, 1, 0.2, {}, rt); }
  catch (const Error &) { rejected = true; }
  require(rejected && data.steps == expected.steps && data.time == expected.time);
  same(data.state, expected.state);
  for (int fault : {0, 1, 2, 3}) {
    auto bad = data;
    if (rt.rank() == 0) {
      if (fault == 0) bad.previous_state.clear();
      if (fault == 1) bad.state[4] = std::numeric_limits<double>::quiet_NaN();
      if (fault == 2) bad.cell_layout += "extra";
      if (fault == 3) bad.identity["version.auxiliary"] = "changed";
    }
    bool failed = false;
    try { advance_partition(bad, p, fields, factory, *catalog.time_steppers().create("ssp_rk3"), method, 1, 0.2, {}, rt); }
    catch (const Error &) { failed = true; }
    require(failed && bad.steps == data.steps && bad.time == data.time);
  }
  poison_ghosts();
  advance_partition(data, p, fields, factory, *catalog.time_steppers().create("ssp_rk3"), method, 2, 0.2, {}, rt);
  auto final = partition_state(reference, fields, p);
  same(data.state, final.state);
  same(data.previous_state, final.previous_state);

  for (auto name : {"local_time", "rk2", "ssp_rk3"}) {
    flow["case"] = "couette";
    flow["auxiliary"] = "pair";
    flow["auxiliary.extra"] = "tracer";
    flow["integrator"] = name;
    if (catalog.execution_backends().contains("openmp")) flow["backend"] = "openmp";
    auto full = run_case(catalog, flow);
    auto parallel = run_case(catalog, flow, rt);
    same(parallel.state, full.state);
    same(parallel.previous_state, full.previous_state);
    require(parallel.time == full.time && parallel.steps == full.steps);
  }
  flow.erase("auxiliary.extra");
  flow["case"] = "couette";
  flow["auxiliary"] = "tracer";
  flow["auxiliary.dep"] = "dependent";
  same(run_case(catalog, flow, rt).state, run_case(catalog, flow).state);
  flow.erase("auxiliary.dep");
  flow["auxiliary"] = "wall_probe";
  flow["steps"] = "0";
  same(run_case(catalog, flow, rt).state, run_case(catalog, flow).state);
  flow["steps"] = "3";
  flow["auxiliary"] = "stage_tracer";
  same(run_case(catalog, flow, rt).state, run_case(catalog, flow).state);
}
#endif
static void exercise_extensions(ModuleCatalog &catalog, Index rank) {
  auto require = [](bool pass) { if (!pass) throw Error("external extension check failed"); };
  auto mesh = Mesh::cartesian(4, 4);
  NonlinearSolidFem solid(mesh, catalog.constitutive_models().create("external"));
  Vector displacement(solid.size());
  require(magnitude(solid.internal_force(displacement, 0.5)) > 0);
  require(solid.history().at(0).internal_variables.empty());
  auto field = solid.history_field();
  field.value(0, 0) = 2;
  solid.restore_history(field);
  require(solid.history().at(0).internal_variables.at(0) == 2);
  auto path = "probe" + std::to_string(rank) + ".external";
  Checkpoint cp;
  cp.mesh = mesh;
  cp.state = {2, 3};
  save_checkpoint(catalog, path, cp);
  require(std::filesystem::exists(path + ".payload") && load_checkpoint(catalog, path).state == cp.state);
  std::filesystem::remove(path + ".payload");
  auto reject = [&](CaseParameters config, std::string tag) {
    try { run_case(catalog, config); }
    catch (const Error &error) { require(std::string(error.what()).find(tag) != std::string::npos); return; }
    throw Error("accepted incompatible plugin");
  };
  reject({{"case", "uniform"}, {"integrator", "external_rk2"}}, "external.decay");
  reject({{"case", "couette"}, {"turbulence", "external"}}, "external.molecular");
  reject({{"case", "couette"}, {"integrator", "backward_euler"}, {"preconditioner", "pair_check"}},
         "test.pair");
  CaseParameters flow{{"case", "couette"}, {"nx", "4"}, {"ny", "4"}, {"physics", "navier_stokes"},
                      {"discretization", "euler_fvm"}, {"reconstruction", "first_order"}, {"flux", "hllc"},
                      {"auxiliary", "pair"}, {"integrator", "ssp_rk3"}, {"steps", "1"}, {"dt", "0.001"}};
  auto problem = catalog.cases().create("couette", mesh, flow, false);
  auto &blocks = dynamic_cast<const AuxiliarySystem &>(problem->spatial());
  require(blocks.required_ghost_layers() >= 1 && blocks.models().size() == 1);
  auto fields = problem->output(problem->initial_state(), 0);
  const std::string order_fields[] = {"couette", "q", "r"};
  double time = 0;
  advance_fields(blocks, *catalog.time_steppers().create("ssp_rk3"), fields, order_fields, time, 0.001);
  auto expected = run_case(catalog, flow);
  require(time == expected.time && expected.previous_state == problem->initial_state());
  Index offset = 0;
  for (auto &key : order_fields) {
    auto &data = fields.at(key);
    for (Index i = 0; i < data.entities(); ++i)
      for (Index j = 0; j < data.components(); ++j)
        require(data.value(i, j) == expected.state.at(offset++));
  }
  require(offset == blocks.size() && expected.identity.at("version.auxiliary") == "pair-v1");
  auto dependent = flow;
  dependent["auxiliary"] = "tracer";
  dependent["auxiliary.dep"] = "dependent";
  dependent["steps"] = "0";
  auto dependency_result = run_case(catalog, dependent);
  auto &tracer_field = dependency_result.fields.at("tracer");
  auto &dependent_field = dependency_result.fields.at("dependent");
  for (Index c = 0; c < tracer_field.entities(); ++c)
    require(tracer_field.value(c, 0) == dependent_field.value(c, 0));
  auto missing_dependency = dependent;
  missing_dependency.erase("auxiliary");
  reject(missing_dependency, "missing auxiliary dependency: tracer");
  auto wall = flow;
  wall["auxiliary"] = "wall_probe";
  wall.erase("auxiliary.dep");
  wall["steps"] = "0";
  auto wall_result = run_case(catalog, wall);
  auto &distance = wall_result.fields.at("wall_probe");
  for (Index c = 0; c < distance.entities(); ++c)
    require(std::abs(distance.value(c, 0) - std::min(mesh.cells[c].center[1], 1 - mesh.cells[c].center[1])) < 1e-12);
  auto pseudo = flow;
  pseudo["integrator"] = "local_time";
  pseudo.erase("dt");
  auto info = catalog.cases().describe("couette", pseudo);
  require(info.provides & capability(Capability::local_step));
  auto local = run_case(catalog, pseudo);
  require(local.time == 0 && local.previous_dt == 0 && local.steps == 1);
  Vector rate(blocks.size());
  blocks.residual(local.previous_state, 0, rate);
  for (Index c = 0; c < 16; ++c) {
    double step = mesh.cells[c].center[0] < 0.5 ? 0.0002 : 0.0004;
    for (auto j : {4*c, 4*c+1, 4*c+2, 4*c+3, 64+c, 80+c})
      require(std::abs(local.state[j] - local.previous_state[j] - step * rate[j]) < 1e-14);
  }
  pseudo["auxiliary.b"] = "tracer";
  auto combined = run_case(catalog, pseudo);
  for (Index c = 0; c < 16; ++c)
    require(combined.state[64+c] == combined.state[96+c] && combined.state[64+c] == 0.9996);
  pseudo["auxiliary.b"] = "global_only";
  reject(pseudo, "local_step");
  require(!(catalog.cases().describe("couette", pseudo).provides &
            (capability(Capability::distributed) | capability(Capability::local_step))));
  struct InvalidTrial final : TimeStepper {
    void advance(const SpatialOperator &, Vector &state, double &time, double dt) const override {
      state.front() += 1;
      state.back() = -1;
      time += dt;
    }
  };
  auto committed = expected.state;
  bool rejected = false;
  try { advance_case(expected, *problem, InvalidTrial{}, {}, 1, 0.2, 0.001); }
  catch (const Error &e) { rejected = std::string(e.what()) == "negative transported state"; }
  require(rejected && expected.state == committed && expected.steps == 1 && expected.time == time &&
          expected.previous_state == problem->initial_state());
  auto stage = flow;
  stage["case"] = "uniform";
  stage["auxiliary"] = "stage_tracer";
  require(catalog.cases().create("uniform", mesh, stage, false)->required_ghost_layers() == 4);
  auto limited = run_case(catalog, stage);
  require(std::abs(limited.state.front() - 1.0010005) < 1e-12 && limited.state.back() == 1.001);
  stage["integrator"] = "rk2";
  reject(stage, "stage_callback");
  if (catalog.execution_backends().contains("openmp")) {
    auto threaded = flow;
    threaded["backend"] = "openmp";
    require(run_case(catalog, threaded).state == expected.state);
  }
  auto &schema = expected.identity.at("case_schema");
  std::swap(schema.at(schema.find(":q:") + 1), schema.at(schema.find(":r:") + 1));
  flow["restart"] = "schema" + std::to_string(rank) + ".chk";
  save_checkpoint(catalog, flow["restart"], expected);
  reject(flow, "case_schema");
  std::filesystem::remove(flow["restart"]);
  CaseParameters device{{"case", "uniform"}, {"physics", "navier_stokes"}, {"backend", "test_device"},
                        {"reconstruction", "first_order"}, {"integrator", "resident_rk2"},
                        {"dt", "0.1"}, {"steps", "1"}};
  auto result = run_case(catalog, device);
  require(std::abs(result.state.front() - 0.82) < 1e-12);
  require(result.identity.at("version.discretization.specialization") == "decay-v1");
  device["test_rate"] = "1";
  require(std::abs(run_case(catalog, device).state.front() - 0.905) < 1e-12);
  device["auxiliary"] = "pair";
  reject(device, "missing capability: device auxiliary kernel test_device/pair");
  device["auxiliary"] = "tracer";
  auto automatic = device;
  automatic.erase("dt");
  reject(automatic, "stable_step");
  auto coupled = run_case(catalog, device);
  require(coupled.identity.at("version.case.auxiliary.specialization") == "device-tracer-v1");
  require(std::abs(coupled.state.front() - 0.99) < 1e-12 && std::abs(coupled.state.back() - 0.82) < 1e-12);
  device["device_sink"] = "3";
  reject(device, "stage_callback");
  device["device_sink"] = "-1";
  reject(device, "invalid option: device_sink");
  device.erase("device_sink");
  device.erase("auxiliary");
  device["test_rate"] = "-1";
  reject(device, "invalid option: test_rate");
  device["flux"] = "roe";
  reject(device, "unsupported device FVM combination");
#ifdef FLOTELLE_USE_CUDA
  if (!rank) {
    CaseParameters gpu{{"case", "vortex"}, {"nx", "12"}, {"ny", "12"}, {"dt", "0.001"}, {"steps", "3"},
                       {"backend", "cuda"}, {"flux", "rusanov"}, {"reconstruction", "first_order"},
                       {"integrator", "resident_rk2"}};
    auto base = run_case(catalog, gpu);
    gpu["auxiliary"] = "sink";
    auto actual = run_case(catalog, gpu);
    gpu["steps"] = "0";
    auto initial = run_case(catalog, gpu);
    gpu["steps"] = "1";
    save_checkpoint(catalog, "resident.chk", run_case(catalog, gpu));
    gpu["restart"] = "resident.chk";
    gpu["steps"] = "2";
    auto resumed = run_case(catalog, gpu);
    std::filesystem::remove("resident.chk");
    require(resumed.state == actual.state && resumed.previous_state == actual.previous_state &&
            resumed.time == actual.time && resumed.identity == actual.identity);
    require(actual.state.size() == base.state.size() + 144);
    for (Index i = 0; i < base.state.size(); ++i) require(std::abs(actual.state[i] - base.state[i]) < 1e-12);
    for (Index i = base.state.size(); i < actual.state.size(); ++i)
      require(std::abs(actual.state[i] - initial.state[i] * std::pow(1 - 0.002 + 0.000002, 3)) < 1e-12);
  }
#endif
  CaseParameters settings{{"case", "sod"}, {"nx", "8"}, {"ny", "2"}, {"physics", "navier_stokes"},
                          {"transport", "external"}, {"gradient", "external"}, {"steps", "2"}, {"dt", "0.001"}};
  auto molecular = run_case(catalog, settings).state;
  auto backend = catalog.execution_backends().create("external_reverse");
  std::vector<Index> order;
  dynamic_cast<HostExecution &>(*backend).for_each(3, [&](Index index) { order.push_back(index); });
  require(order == std::vector<Index>{2, 1, 0});
  settings["backend"] = "external_reverse";
  require(run_case(catalog, settings).state == molecular);
  settings["turbulence"] = "external";
  auto corrected = run_case(catalog, settings).state;
  require(molecular != corrected);
  settings["gradient"] = "green_gauss";
  require(run_case(catalog, settings).state != corrected);
}
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  flotelle::PluginHost host;
  host.load_library(argv[1]);
  host.load_library(argv[2]);
#ifdef FLOTELLE_USE_MPI
  flotelle::MpiSession session(&argc, &argv);
  flotelle::MpiRuntime runtime;
  if (runtime.size() != 2) return 7;
  exercise_partitions(host.catalog(), runtime);
  auto checkpoint = flotelle::run_case(host.catalog(), {{"case", "external_decay"}, {"steps", "1"},
      {"integrator", "external_rk2"}, {"cfl", "0.1"}}, runtime);
  if (std::abs(checkpoint.state.at(0) - 0.82) > 1e-12) return 8;
#endif
#ifdef FLOTELLE_USE_MPI
  exercise_extensions(host.catalog(), runtime.rank());
#else
  exercise_extensions(host.catalog(), 0);
#endif
  auto system = capability(flotelle::Capability::assembled) | capability(flotelle::Capability::serial);
  if (!flotelle::linear_compatibility_issue(host.catalog(), {system}, "external_richardson", "external_diagonal").empty())
    return 9;
  flotelle::SparseMatrix matrix;
  matrix.n = 2;
  matrix.offsets = {0, 1, 2};
  matrix.columns = {0, 1};
  matrix.entries = {2, 4};
  flotelle::Configuration options;
  auto preconditioner = host.catalog().preconditioners().create("external_diagonal", matrix, options);
  flotelle::Vector input{2, 4}, result(2);
  preconditioner->apply(input, result);
  if (result != flotelle::Vector{1, 1}) return 3;
  auto linear = host.catalog().linear_solvers().create("external_richardson");
  flotelle::Vector solution(2);
  auto solved = linear->solve(matrix, input, solution, *preconditioner);
  if (!solved.converged || solution != flotelle::Vector{1, 1}) return 6;
  auto nonlinear = host.catalog().nonlinear_solvers().create("newton");
  if (!nonlinear) return 4;
  auto mesh = flotelle::Mesh::cartesian(2, 1);
  auto transfer = host.catalog().transfers().create("external_copy", mesh, mesh);
  flotelle::Field<> source("source", flotelle::Location::cell, flotelle::FieldRole::primary, 2, 1);
  flotelle::Field<> target("target", flotelle::Location::cell, flotelle::FieldRole::primary, 2, 1);
  source.value(0, 0) = 3;
  source.value(1, 0) = 4;
  transfer->apply(source, target);
  if (target.value(0, 0) != 3 || target.value(1, 0) != 4) return 5;
  return 0;
}
