// SPDX-License-Identifier: MIT
#include <flotelle/simulation.h>
#include "collective.h"
#include <charconv>
#include <set>

namespace flotelle {
namespace {
template <class Number> Number number(const CaseParameters &config, const std::string &key, Number fallback) {
  auto found = config.find(key);
  if (found == config.end()) return fallback;
  const auto &text = found->second;
  Number result{};
  auto end = text.data() + text.size();
  auto parsed = std::from_chars(text.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result))
    throw Error("invalid numeric option: " + key);
  return result;
}
CaseParameters resolve_options(const ModuleCatalog &catalog, CaseParameters &config) {
  CaseParameters identity;
  std::set<std::string> keys{"case", "nx", "ny", "nz", "dimension", "steps", "cfl", "dt", "mesh",
                             "integrator", "plugin", "output", "checkpoint", "restart"};
  std::set<const ModuleMetadata *> active;
  auto matches = [](const std::string &pattern, const std::string &key) {
    return pattern.ends_with(".*") && key.size() >= pattern.size() &&
           key.starts_with(std::string_view(pattern).substr(0, pattern.size() - 1));
  };
  auto include = [&](auto &self, const ModuleMetadata &module, const std::string &selection) -> void {
    if (!module.restart_version.empty()) identity["version." + selection] = module.restart_version;
    if (!module.state_layout.empty()) identity["layout." + selection] = module.state_layout;
    if (!active.insert(&module).second) return;
    keys.insert(module.config_keys.begin(), module.config_keys.end());
    for (const auto &[key, fallback] : module.config_defaults) {
      keys.insert(key);
      config.try_emplace(key, fallback);
    }
    for (const auto &[key, valid] : module.config_validators) keys.insert(key);
    for (const auto &[key, lookup] : module.dependencies) {
      keys.insert(key);
      if (key.ends_with(".*")) {
        for (const auto &[option, value] : config)
          if (matches(key, option)) self(self, lookup(value), option);
      } else if (auto found = config.find(key); found != config.end()) self(self, lookup(found->second), key);
    }
    if (module.specialization)
      if (auto part = module.specialization(config)) self(self, *part, selection + ".specialization");
    if (module.specializations)
      for (auto &[key, part] : module.specializations(config))
        self(self, *part, selection + "." + key + ".specialization");
  };
  config.try_emplace("case", catalog.default_case());
  include(include, catalog.cases().metadata(config.at("case")), "case");
  config.try_emplace("integrator", catalog.default_stepper);
  include(include, catalog.time_steppers().metadata(config.at("integrator")), "integrator");
  for (const auto &[key, setting] : config) {
    if (!keys.contains(key) && !std::ranges::any_of(keys, [&](const std::string &pattern) {
          return matches(pattern, key);
        })) throw Error("unknown option: " + key);
  }
  for (const auto *module : active)
    for (const auto &[key, valid] : module->config_validators)
      if (auto found = config.find(key); found != config.end() && valid && !valid(found->second))
        throw Error("invalid option: " + key);
  for (const auto &[key, value] : config)
    if (key != "steps" && key != "output" && key != "checkpoint" && key != "restart" && key != "plugin")
      identity["option." + key] = value;
  Index index = 0;
  for (const auto &plugin : catalog.plugin_identities()) identity["plugin." + std::to_string(index++)] = plugin;
  return identity;
}
}

void advance_case(Checkpoint &checkpoint, const SimulationCase &problem, const TimeStepper &stepper,
                  const ModuleMetadata &method, Index steps, double cfl, std::optional<double> dt,
                  const Runtime &runtime) {
  const auto &op = problem.spatial();
  const auto *stable = dynamic_cast<const StableTimeStep *>(&problem);
  if (!stable) stable = dynamic_cast<const StableTimeStep *>(&op);
  const bool local = method.needs & capability(Capability::local_step);
  if (!(cfl > 0 && std::isfinite(cfl)) || (dt && !(*dt > 0 && std::isfinite(*dt))))
    throw Error("dt and CFL must be positive and finite");
  if (local && dt) throw Error("local_step uses CFL, not a physical dt");
  if (local && !dynamic_cast<const LocalTimeStep *>(&op)) throw Error("missing capability: local_step");
  if (!local && !dt && !stable) throw Error("missing stable_step provider: specify dt");
  if (!op.size() || checkpoint.state.size() != op.size() || !std::isfinite(checkpoint.time) ||
      steps > std::numeric_limits<Index>::max() - checkpoint.steps) throw Error("invalid case state or time");
  if ((method.needs & capability(Capability::history)) && checkpoint.steps) {
    if (checkpoint.previous_state.size() != op.size() || !(checkpoint.previous_dt > 0) ||
        !std::isfinite(checkpoint.previous_dt)) throw Error("invalid time history");
    check_finite(checkpoint.previous_state);
  }
  check_finite(checkpoint.state);
  problem.validate(checkpoint.state);
  for (Index step = 0; step < steps; ++step) {
    double increment = local ? 0 : dt ? *dt : stable->stable_step(checkpoint.state, cfl);
    double expected = checkpoint.time + increment;
    if (!std::isfinite(expected) || (!local && !(expected > checkpoint.time))) throw Error("invalid case step");
    Vector trial = checkpoint.state;
    double time = checkpoint.time;
    collective(runtime, [&] {
      stepper.advance(op, {trial, time, checkpoint.previous_state, checkpoint.previous_dt,
                           checkpoint.steps, increment, cfl, runtime});
      if (trial.size() != op.size() || !std::isfinite(time) ||
          std::abs(time - expected) > 1e-12 * std::max(1.0, std::abs(expected)) ||
          (!local && time <= checkpoint.time) || (local && time != checkpoint.time))
        throw Error("time stepper returned inconsistent state or time");
      check_finite(trial);
    });
    problem.validate(trial);
    checkpoint.previous_state = std::move(checkpoint.state);
    checkpoint.state = std::move(trial);
    checkpoint.time = time;
    checkpoint.previous_dt = increment;
    ++checkpoint.steps;
  }
}

Checkpoint run_case(const ModuleCatalog &catalog, CaseParameters config, const Runtime &runtime) {
  auto identity = resolve_options(catalog, config);
  const auto &name = config.at("case");
  const auto &integrator = config.at("integrator");
  const auto method = catalog.time_steppers().describe(integrator, config);
  auto simulation = catalog.cases().describe(name, config);
  const auto execution = capability(runtime.size() > 1 ? Capability::distributed : Capability::serial);
  const auto modes = capability(Capability::serial) | capability(Capability::distributed);
  ModuleMetadata available{execution | (method.provides & ~modes)}, required{0, simulation.needs};
  available.provides_tags = method.provides_tags;
  required.needs_tags = simulation.needs_tags;
  require_compatible(available, required, name);
  if (runtime.size() > 1 || (simulation.provides & modes)) require_compatible(simulation, {0, execution}, name);
  if (runtime.size() > 1 || (method.provides & modes)) require_compatible(method, {0, execution}, integrator);
  auto offered = (simulation.provides & ~modes) | execution | capability(Capability::history);
  std::optional<double> dt;
  if (config.contains("dt")) {
    dt = number(config, "dt", 0.0);
    offered |= capability(Capability::stable_step);
  }
  simulation.provides = offered;
  require_compatible(simulation, method, integrator);
  identity["state_layout"] = simulation.state_layout;
  identity["history"] = std::to_string(method.needs & (capability(Capability::history) | capability(Capability::local_step)));
  Checkpoint checkpoint;
  auto restart = config.find("restart"), mesh = config.find("mesh");
  if (restart != config.end())
    checkpoint = load_checkpoint(catalog, restart->second);
  else if (mesh != config.end())
    checkpoint.mesh = catalog.mesh_formats().create(catalog.mesh_format(mesh->second))->read(mesh->second);
  else
    checkpoint.mesh = Mesh::cartesian(number<Index>(config, "nx", 80), number<Index>(config, "ny", 1),
                                      number<Index>(config, "nz", 1), {}, {1, 1, 1}, number(config, "dimension", 0));
  if (restart != config.end()) {
    const auto &saved = checkpoint.identity;
    if (saved.empty()) throw Error("missing restart identity");
    auto check = [&](const std::string &key) {
      if (!saved.contains(key) || !identity.contains(key) || saved.at(key) != identity.at(key))
        throw Error("restart identity mismatch: " + key);
    };
    check("option.case");
    check("option.integrator");
    // Diagnose changed selections before defaults introduced by those selections.
    for (const auto &[key, value] : identity)
      if (key.starts_with("option.") && saved.contains(key)) check(key);
    for (const auto &[key, value] : identity) if (key.starts_with("option.")) check(key);
    for (const auto &[key, value] : identity) check(key);
    for (const auto &[key, value] : saved) if (key != "case_schema") check(key);
    if (checkpoint.previous_state.size() != (checkpoint.steps ? checkpoint.state.size() : 0) ||
        !std::isfinite(checkpoint.previous_dt) ||
        ((method.needs & capability(Capability::local_step)) || !checkpoint.steps ?
         checkpoint.previous_dt != 0 : checkpoint.previous_dt <= 0)) throw Error("invalid restart history");
    check_finite(checkpoint.previous_state);
  }
  auto stepper = catalog.time_steppers().create_configured(integrator, config);
  auto parameters = config;
  for (const auto &[key, value] : config)
    if (key.starts_with("param.") && !parameters.emplace(key.substr(6), value).second)
      throw Error("ambiguous option: " + key);
  auto problem = catalog.cases().create_configured(name, config, checkpoint.mesh, parameters, restart != config.end());
  if (auto schema = problem->restart_schema(); !schema.empty()) identity["case_schema"] = std::move(schema);
  if (restart != config.end() && checkpoint.identity != identity)
    throw Error("restart identity mismatch: case_schema");
  checkpoint.identity = std::move(identity);
  if (bool(simulation.provides & capability(Capability::device)) !=
      bool(dynamic_cast<const DeviceSpatialOperator *>(&problem->spatial())))
    throw Error("spatial operator device capability mismatch");
  if (restart == config.end()) checkpoint.state = problem->initial_state();
  auto steps = number<Index>(config, "steps", 50);
  auto cfl = number(config, "cfl", 0.2);
#ifdef FLOTELLE_USE_MPI
  if (runtime.size() > 1 && dynamic_cast<const CellStateLayout *>(problem.get())) {
    advance_distributed_cells(checkpoint, *problem, [&](Mesh &local) {
      return catalog.cases().create_configured(name, config, local, parameters, true);
    }, *stepper, method, steps, cfl, dt, runtime);
  } else
#endif
    advance_case(checkpoint, *problem, *stepper, method, steps, cfl, dt, runtime);
  checkpoint.fields = problem->output(checkpoint.state, checkpoint.time);
  return checkpoint;
}

void advance_fields(const SpatialOperator &op, const TimeStepper &stepper, FieldRegistry &registry,
                    std::span<const std::string> names, double &time, double step, Index level) {
  if (names.empty() || !(step > 0) || !std::isfinite(step) || !std::isfinite(time))
    throw Error("invalid field time step");
  std::set<std::string> seen;
  Vector state;
  for (const auto &name : names) {
    if (!seen.insert(name).second)
      throw Error("duplicate time-step field");
    const auto &field = registry.at(name);
    if (level >= field.time_levels())
      throw Error("field time level out of range");
    for (Index entity = 0; entity < field.entities(); ++entity)
      for (Index component = 0; component < field.components(); ++component)
        state.push_back(field.value(entity, component, level));
  }
  if (state.size() != op.size())
    throw Error("field/operator size mismatch");
  double next_time = time;
  stepper.advance(op, state, next_time, step);
  check_finite(state);
  if (state.size() != op.size() || !std::isfinite(next_time) ||
      std::abs(next_time - (time + step)) > 1e-10 * std::max(1.0, std::abs(time + step)))
    throw Error("time stepper returned inconsistent time");
  Index offset = 0;
  for (const auto &name : names) {
    auto &field = registry.at(name);
    for (Index entity = 0; entity < field.entities(); ++entity)
      for (Index component = 0; component < field.components(); ++component)
        field.value(entity, component, level) = state[offset++];
    field.touch();
  }
  time = next_time;
}
} // namespace flotelle
