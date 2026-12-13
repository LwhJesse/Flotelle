// SPDX-License-Identifier: MIT
#include <cmath>
#include <numeric>
#include <flotelle/fem.h>
#include <flotelle/linalg.h>

namespace flotelle {

SimplexDiffusionFem::SimplexDiffusionFem(const Mesh &mesh, double diffusivity, Source source)
    : mesh_(mesh), load_(mesh.points.size(), 0), mass_(mesh.points.size(), 0) {
  mesh.validate();
  if (!(diffusivity > 0) || !std::isfinite(diffusivity))
    throw Error("FEM diffusivity must be positive");
  std::vector<std::map<Index, double>> rows(mesh.points.size());
  for (Index id = 0; id < mesh.cells.size(); ++id) {
    const auto &cell = mesh.cells[id];
    SimplexElement element(mesh, id, cell.quadratic() ? 2 : 1);
    Vector diagonal(element.size());
    element.integrate(element.order() == 2 ? 5 : 2, [&](const IntegrationPoint &q) {
      auto shapes = element.shapes(q.reference);
      double value = source ? source(q.position) : 0;
      for (Index i = 0; i < shapes.size(); ++i) {
        Index row = cell.vertices.at(i);
        load_[row] += q.weight * value * shapes[i].value;
        diagonal[i] += q.weight * shapes[i].value * shapes[i].value;
        for (Index j = 0; j < shapes.size(); ++j)
          rows[row][cell.vertices.at(j)] +=
              q.weight * diffusivity * dot(shapes[i].derivative, shapes[j].derivative);
      }
    });
    // Scale consistent mass diagonals to preserve volume with positive nodal masses.
    double scale = cell.volume / std::accumulate(diagonal.begin(), diagonal.end(), 0.0);
    for (Index i = 0; i < diagonal.size(); ++i)
      mass_[cell.vertices[i]] += scale * diagonal[i];
  }
  stiffness_.n = mesh.points.size();
  stiffness_.offsets.push_back(0);
  for (const auto &row : rows) {
    for (const auto &[column, value] : row) {
      stiffness_.columns.push_back(column);
      stiffness_.entries.push_back(value);
    }
    stiffness_.offsets.push_back(stiffness_.entries.size());
  }
  stiffness_.validate();
}
void SimplexDiffusionFem::residual(std::span<const double> state, double, std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("FEM state size mismatch");
  stiffness_.apply(state, out);
  for (Index i = 0; i < size(); ++i)
    out[i] = (load_[i] - out[i]) / mass_[i];
}
std::pair<SparseMatrix, Vector>
SimplexDiffusionFem::dirichlet_system(const std::map<std::string, std::function<double(Vec3)>> &boundary) const {
  std::vector<std::optional<double>> fixed(size());
  for (const auto &face : mesh_.faces) {
    if (face.neighbor)
      continue;
    auto it = boundary.find(face.boundary);
    if (it == boundary.end())
      continue;
    if (!it->second)
      throw Error("empty FEM boundary function");
    for (Index vertex : face_nodes(mesh_, face, face.owner)) {
      double value = it->second(mesh_.points[vertex].current);
      if (!std::isfinite(value))
        throw Error("nonfinite FEM boundary value");
      if (fixed[vertex] && std::abs(*fixed[vertex] - value) > 1e-10)
        throw Error("conflicting FEM Dirichlet values");
      fixed[vertex] = value;
    }
  }
  SparseMatrix matrix = stiffness_;
  Vector rhs = load_;
  for (Index i = 0; i < size(); ++i) {
    bool has_diagonal = false;
    for (Index p = matrix.offsets[i]; p < matrix.offsets[i + 1]; ++p) {
      Index j = matrix.columns[p];
      if (j == i)
        has_diagonal = true;
      if (fixed[i]) {
        matrix.entries[p] = j == i ? 1 : 0;
      } else if (fixed[j]) {
        rhs[i] -= matrix.entries[p] * *fixed[j];
        matrix.entries[p] = 0;
      }
    }
    if (fixed[i]) {
      if (!has_diagonal)
        throw Error("missing FEM diagonal");
      rhs[i] = *fixed[i];
    }
  }
  matrix.validate();
  return {std::move(matrix), std::move(rhs)};
}

SolidFem::SolidFem(const Mesh &mesh, const BodyForce &body, const std::map<std::string, Traction> &tractions,
                   int degree, double density)
    : mesh_(mesh), quadrature_(mesh, GaussQuadrature{}, degree) {
  mesh.validate();
  if (!std::isfinite(density) || density <= 0 || degree < 2)
    throw Error("invalid solid density or integration degree");
  Index dimension = static_cast<Index>(mesh.dimension);
  load_.resize(dimension * mesh.points.size());
  mass_.resize(mesh.points.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    const auto &element = mesh.cells[cell];
    for (const auto &point : quadrature_.points(cell)) {
      auto shapes = evaluate_shape_functions(element.type, point.reference);
      Vec3 force = body ? body(point.position) : Vec3{};
      for (Index test = 0; test < shapes.size(); ++test) {
        Index vertex = element.vertices[test];
        double measure = point.weight * shapes[test].value;
        mass_[vertex] += density * measure;
        for (Index axis = 0; axis < dimension; ++axis)
          load_[dimension * vertex + axis] += measure * force[axis];
      }
    }
  }
  std::set<std::string> loaded;
  for (const auto &face : mesh.faces) {
    auto found = tractions.find(face.boundary);
    if (face.neighbor || found == tractions.end())
      continue;
    if (!found->second || face.vertices.empty())
      throw Error("invalid elasticity traction");
    loaded.insert(face.boundary);
    Vec3 force = (face.area / static_cast<double>(face.vertices.size())) * found->second(face);
    for (Index vertex : face.vertices)
      for (Index axis = 0; axis < dimension; ++axis)
        load_[dimension * vertex + axis] += force[axis];
  }
  if (loaded.size() != tractions.size())
    throw Error("unknown elasticity traction boundary");
  for (double mass : mass_)
    if (!(mass > 0) || !std::isfinite(mass))
      throw Error("invalid vertex mass");
  for (double force : load_)
    if (!std::isfinite(force))
      throw Error("nonfinite elasticity load");
}

ElasticityFem::ElasticityFem(const Mesh &mesh, std::shared_ptr<const ConstitutiveModel> material, double density, BodyForce body,
                             const std::map<std::string, Traction> &tractions, int degree)
    : SolidFem(mesh, body, tractions, degree, density), material_(material) {
  if (!material || !material->linear_elastic() || material->history_layout().second)
    throw Error("linear FEM requires a history-free linear elastic model");
  Index dimension = static_cast<Index>(mesh.dimension);
  stiffness_.n = load_.size();
  std::vector<std::map<Index, double>> rows(stiffness_.n);
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    const auto &element = mesh.cells[cell];
    for (const auto &point : quadrature_.points(cell)) {
      auto gradients = physical_shape_gradients(mesh, cell, point.reference);
      for (Index trial = 0; trial < gradients.size(); ++trial)
        for (Index component = 0; component < dimension; ++component) {
          Kinematics motion;
          motion.displacement_gradient[component] = gradients[trial];
          ConstitutiveState state;
          auto response = material_->response(motion, 0, state);
          Index column = dimension * element.vertices[trial] + component;
          for (Index test = 0; test < gradients.size(); ++test)
            for (Index axis = 0; axis < dimension; ++axis)
              rows[dimension * element.vertices[test] + axis][column] +=
                  point.weight * dot(response[axis], gradients[test]);
        }
    }
  }
  stiffness_.offsets.push_back(0);
  for (const auto &row : rows) {
    for (const auto &[column, value] : row) {
      if (!std::isfinite(value))
        throw Error("nonfinite stiffness coefficient");
      if (value != 0) {
        stiffness_.columns.push_back(column);
        stiffness_.entries.push_back(value);
      }
    }
    stiffness_.offsets.push_back(stiffness_.entries.size());
  }
  stiffness_.validate();
}

// Split Cartesian faces retain the coarse cell's original Q1 corner list.
static void hanging_nodes(const Mesh &mesh, DofMap &map) {
  for (const auto &cell : mesh.cells) {
    if ((cell.type != CellType::quadrilateral && cell.type != CellType::hexahedron) ||
        cell.faces.size() <= 2 * map.components)
      continue;
    Vec3 low = mesh.points[cell.vertices.front()].reference, high = low;
    for (Index i : cell.vertices)
      for (Index d = 0; d < map.components; ++d) {
        low[d] = std::min(low[d], mesh.points[i].reference[d]);
        high[d] = std::max(high[d], mesh.points[i].reference[d]);
      }
    for (Index id : cell.faces)
      for (Index i : mesh.faces[id].vertices) {
        if (std::ranges::find(cell.vertices, i) != cell.vertices.end())
          continue;
        auto x = mesh.points[i].reference;
        for (Index c = 0; c < map.components; ++c) {
          std::map<Index, double> weights;
          for (Index j : cell.vertices) {
            double weight = 1;
            for (Index d = 0; d < map.components; ++d) {
              double t = (x[d] - low[d]) / (high[d] - low[d]);
              double corner = mesh.points[j].reference[d];
              if ((corner != low[d] && corner != high[d]) || !(t >= 0 && t <= 1))
                throw Error("nonconforming solid requires Cartesian reference cells");
              weight *= corner == low[d] ? 1 - t : t;
            }
            if (weight != 0)
              weights[map.natural_index(j, c)] = weight;
          }
          auto [it, added] = map.interpolation.emplace(map.natural_index(i, c), weights);
          if (!added && it->second != weights)
            throw Error("inconsistent hanging node");
        }
      }
  }
}

DofMap SolidFem::constraints(const std::map<std::string, Displacement> &boundaries) const {
  DofMap dofs;
  dofs.location = Location::vertex;
  dofs.entities = mesh_.points.size();
  dofs.components = static_cast<Index>(mesh_.dimension);
  dofs.fixed_values.resize(dofs.size());
  hanging_nodes(mesh_, dofs);
  std::set<std::string> visited;
  for (const auto &face : mesh_.faces) {
    auto found = boundaries.find(face.boundary);
    if (face.neighbor || found == boundaries.end())
      continue;
    if (!found->second)
      throw Error("empty displacement condition");
    visited.insert(face.boundary);
    for (Index vertex : face.vertices)
      for (Index axis = 0; axis < dofs.components; ++axis) {
        auto value = found->second(mesh_.points[vertex].current, axis);
        if (!value)
          continue;
        auto &fixed = dofs.fixed_values[dofs.natural_index(vertex, axis)];
        if (fixed && std::abs(*fixed - *value) > 1e-12)
          throw Error("conflicting displacement conditions");
        fixed = value;
      }
  }
  if (visited.size() != boundaries.size())
    throw Error("unknown displacement boundary");
  dofs.validate();
  return dofs;
}
void SolidFem::validate_layout(const DofMap &dofs) const {
  if (dofs.location != Location::vertex || dofs.entities != mesh_.points.size() ||
      dofs.components != static_cast<Index>(mesh_.dimension) || dofs.per_component != 1)
    throw Error("elasticity DOF layout mismatch");
}
std::pair<SparseMatrix, Vector> ElasticityFem::static_system(const DofMap &dofs) const {
  validate_layout(dofs);
  return constrain_system(stiffness_, load_, dofs);
}
Field<double> ElasticityFem::stress(std::span<const double> displacement) const {
  if (displacement.size() != stiffness_.n)
    throw Error("elasticity displacement size mismatch");
  Index dimension = static_cast<Index>(mesh_.dimension);
  auto result = quadrature_.field("stress", dimension == 3 ? 6 : 3, 1,
                                  DataLayout::aos, FieldRole::derived);
  for (Index cell = 0; cell < mesh_.cells.size(); ++cell) {
    auto points = quadrature_.points(cell);
    for (Index local = 0; local < points.size(); ++local) {
      auto gradients = physical_shape_gradients(mesh_, cell, points[local].reference);
      Kinematics kinematics;
      for (Index basis = 0; basis < gradients.size(); ++basis)
        for (Index axis = 0; axis < dimension; ++axis) {
          double value = displacement[dimension * mesh_.cells[cell].vertices[basis] + axis];
          auto &row = kinematics.displacement_gradient[axis];
          row = row + value * gradients[basis];
        }
      ConstitutiveState history;
      auto strain = material_->response(kinematics, 0, history);
      Vector packed = {strain[0][0], strain[1][1]};
      if (dimension == 3)
        packed.push_back(strain[2][2]);
      packed.push_back(strain[0][1]);
      if (dimension == 3) {
        packed.push_back(strain[1][2]);
        packed.push_back(strain[2][0]);
      }
      std::ranges::copy(packed, result.entity(quadrature_.index(cell, local)).begin());
    }
  }
  return result;
}
void ElasticityFem::residual(std::span<const double> state, double, std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("elasticity state size mismatch");
  auto acceleration = out.last(stiffness_.n);
  stiffness_.apply(state.first(stiffness_.n), acceleration);
  for (Index row = 0; row < stiffness_.n; ++row) {
    out[row] = state[stiffness_.n + row];
    acceleration[row] = (load_[row] - acceleration[row]) / mass_[row / static_cast<Index>(mesh_.dimension)];
  }
}
double ElasticityFem::energy(std::span<const double> state) const {
  if (state.size() != size())
    throw Error("elasticity energy state size mismatch");
  Vector internal(stiffness_.n);
  auto displacement = state.first(stiffness_.n);
  stiffness_.apply(displacement, internal);
  double total = 0.5 * inner(displacement, internal) - inner(displacement, load_);
  for (Index row = 0; row < stiffness_.n; ++row) {
    double speed = state[stiffness_.n + row];
    total += 0.5 * mass_[row / static_cast<Index>(mesh_.dimension)] * speed * speed;
  }
  return total;
}

static void check_initial(const std::vector<DofExpansion> &rows, std::span<const double> x,
                          std::span<const double> v) {
  for (Index i = 0; i < rows.size(); ++i) {
    double u = rows[i].offset, speed = 0;
    for (auto [r, w] : rows[i].free) {
      u += w * x[r];
      speed += w * v[r];
    }
    double tolerance = rows[i].free.size() > 1 ? 1e-12 : 0;
    if (!(std::abs(x[i] - u) <= tolerance && std::abs(v[i] - speed) <= tolerance))
      throw Error("initial solid state violates constraints");
  }
}

Vector ElasticityFem::midpoint_step(const DofMap &dofs, std::span<const double> state,
                                    std::span<const double> additional_load, double dt) const {
  validate_layout(dofs);
  dofs.validate();
  Index count = stiffness_.n;
  if (state.size() != size() || additional_load.size() != count || !(dt > 0 && std::isfinite(dt)))
    throw Error("invalid solid midpoint step");
  auto displacement = state.first(count), velocity = state.last(count);
  check_initial(dofs.expansion(), displacement, velocity);
  auto constraints = dofs;
  SparseMatrix matrix = stiffness_;
  Vector rhs(count);
  stiffness_.apply(displacement, rhs);
  double half = 0.5 * dt;
  for (Index row = 0; row < count; ++row) {
    if (!std::isfinite(state[row]) || !std::isfinite(velocity[row]) || !std::isfinite(additional_load[row]))
      throw Error("nonfinite solid midpoint data");
    if (!dofs.fixed_values.empty() && dofs.fixed_values[row])
      constraints.fixed_values[row] = 0;
    double mass = mass_[row / dofs.components];
    rhs[row] = mass * velocity[row] + half * (load_[row] + additional_load[row] - rhs[row]);
    for (Index entry = matrix.offsets[row]; entry < matrix.offsets[row + 1]; ++entry) {
      matrix.entries[entry] *= half * half;
      if (matrix.columns[entry] == row)
        matrix.entries[entry] += mass;
    }
  }
  auto [system, load] = constrain_system(matrix, rhs, constraints);
  Vector solution(count);
  if (!cg(system, load, solution, Jacobi(system), 1e-13, 1000).converged)
    throw Error("solid midpoint solve did not converge");
  auto midpoint = expand_dof_solution(solution, constraints);
  Vector next(size());
  for (Index row = 0; row < count; ++row) {
    next[row] = displacement[row] + dt * midpoint[row];
    next[count + row] = 2 * midpoint[row] - velocity[row];
    if (!std::isfinite(next[row]) || !std::isfinite(next[count + row]))
      throw Error("nonfinite solid midpoint solution");
  }
  return next;
}

NonlinearSolidFem::NonlinearSolidFem(const Mesh &mesh, Model material, BodyForce body,
                                     const std::map<std::string, Traction> &tractions, int degree, double density)
    : SolidFem(mesh, body, tractions, degree, density), material_(std::move(material)), history_(quadrature_.size()) {
  if (!material_) throw Error("null constitutive model");
  gradients_.reserve(quadrature_.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell)
    for (const auto &point : quadrature_.points(cell))
      gradients_.push_back(physical_shape_gradients(mesh, cell, point.reference));
}

Vector NonlinearSolidFem::assemble(std::span<const double> displacement, double dt, Field<double> *stress,
                                   MaterialHistory *next) const {
  if (displacement.size() != size() || !(dt > 0 && std::isfinite(dt)))
    throw Error("invalid nonlinear solid displacement size or time step");
  Index dimension = static_cast<Index>(mesh_.dimension);
  Vector force(size());
  for (Index cell = 0; cell < mesh_.cells.size(); ++cell) {
    const auto &vertices = mesh_.cells[cell].vertices;
    auto points = quadrature_.points(cell);
    for (Index local = 0; local < points.size(); ++local) {
      Index point = quadrature_.index(cell, local);
      const auto &gradients = gradients_[point];
      Kinematics motion;
      for (Index basis = 0; basis < vertices.size(); ++basis)
        for (Index axis = 0; axis < dimension; ++axis) {
          auto &row = motion.displacement_gradient[axis];
          row = row + displacement[dimension * vertices[basis] + axis] * gradients[basis];
        }
      auto candidate = history_.at(point);
      auto response = material_->response(motion, dt, candidate);
      const auto &values = candidate.internal_variables;
      if (values.size() != material_->history_layout().second)
        throw Error("constitutive history size mismatch");
      check_finite(values);
      material_->validate_history(values);
      if (next)
        next->begin_trial(point) = std::move(candidate);
      if (stress)
        for (Index row = 0; row < 3; ++row)
          for (Index column = 0; column < 3; ++column)
            stress->value(point, 3 * row + column) = response[row][column];
      for (Index basis = 0; basis < vertices.size(); ++basis)
        for (Index axis = 0; axis < dimension; ++axis)
          force[dimension * vertices[basis] + axis] += points[local].weight * dot(response[axis], gradients[basis]);
    }
  }
  for (double value : force)
    if (!std::isfinite(value))
      throw Error("nonfinite nonlinear solid force");
  return force;
}

Vector NonlinearSolidFem::internal_force(std::span<const double> displacement, double dt) const {
  return assemble(displacement, dt, nullptr, nullptr);
}

Field<double> NonlinearSolidFem::trial_stress(std::span<const double> displacement, double dt) const {
  auto result = quadrature_.field(material_->stress_name(),
                                  9, 1, DataLayout::aos, FieldRole::derived);
  assemble(displacement, dt, &result, nullptr);
  return result;
}

Field<double> NonlinearSolidFem::history_field() const {
  auto [name, width] = material_->history_layout();
  if (!width || name.empty()) throw Error("material has no history layout");
  auto field = quadrature_.field(name, width + 4);
  Index point = 0;
  for (Index cell = 0; cell < quadrature_.cells(); ++cell)
    for (const auto &sample : quadrature_.points(cell)) {
      auto values = field.entity(point);
      const auto &variables = history_.at(point).internal_variables;
      std::copy(variables.begin(), variables.end(), values.begin());
      std::copy(sample.position.begin(), sample.position.end(), values.subspan(width).begin());
      values[width + 3] = sample.weight;
      ++point;
    }
  return field;
}

void NonlinearSolidFem::restore_history(const Field<double> &field) {
  auto [name, width] = material_->history_layout();
  if (!width || name.empty()) throw Error("material has no history layout");
  if (field.name() != name || field.location() != Location::quadrature || field.components() != width + 4 ||
      field.entities() != quadrature_.size() || field.time_levels() != 1)
    throw Error("incompatible solid history field");
  MaterialHistory next(quadrature_.size());
  Index point = 0;
  for (Index cell = 0; cell < quadrature_.cells(); ++cell)
    for (const auto &sample : quadrature_.points(cell)) {
      for (Index axis = 0; axis < 3; ++axis)
        if (field.value(point, width + axis) != sample.position[axis])
          throw Error("solid history point mismatch");
      if (field.value(point, width + 3) != sample.weight)
        throw Error("solid history weight mismatch");
      auto &variables = next.begin_trial(point).internal_variables;
      variables.resize(width);
      for (Index component = 0; component < width; ++component) {
        variables[component] = field.value(point, component);
        if (!std::isfinite(variables[component]))
          throw Error("nonfinite solid history");
      }
      material_->validate_history(variables);
      ++point;
    }
  next.commit();
  history_ = std::move(next);
}

namespace {
class SolidEquilibrium final : public NonlinearProblem {
public:
  SolidEquilibrium(const NonlinearSolidFem &solid, const DofMap &dofs, double dt, double factor,
                   std::span<const double> previous = {})
      : solid_(solid), dt_(dt), factor_(factor), previous_(previous), components_(dofs.components),
        expansion_(dofs.expansion()) {
    if (!(dt > 0 && std::isfinite(dt)) || !std::isfinite(factor))
      throw Error("invalid solid time step or load factor");
    std::vector<Index> reduced(solid.size());
    for (Index i = 0; i < solid.size(); ++i)
      if (expansion_[i].free.contains(i)) {
        reduced[i] = roots_.size();
        roots_.push_back(i);
      }
    if (!previous.empty())
      check_initial(expansion_, previous.first(solid.size()), previous.last(solid.size()));
    for (auto &row : expansion_) {
      std::map<Index, double> terms;
      for (auto [r, w] : row.free)
        terms[reduced[r]] = w;
      row.free = std::move(terms);
      if (!previous.empty())
        row.offset = 0;
    }
  }
  Index size() const override { return roots_.size(); }
  Vector restrict_state(std::span<const double> state) const {
    Vector free(size());
    for (Index row = 0; row < size(); ++row)
      free[row] = state[roots_[row]];
    return free;
  }
  Vector expand(std::span<const double> free) const {
    Vector expanded(expansion_.size());
    for (Index i = 0; i < expanded.size(); ++i) {
      expanded[i] = expansion_[i].offset;
      for (auto [r, w] : expansion_[i].free)
        expanded[i] += w * free[r];
    }
    return expanded;
  }
  Vector updated_displacement(std::span<const double> velocity) const {
    Vector displacement(solid_.size());
    for (Index row = 0; row < displacement.size(); ++row) {
      displacement[row] = previous_[row] + dt_ * velocity[row];
      if (!std::isfinite(displacement[row]))
        throw Error("nonfinite nonlinear solid displacement");
    }
    return displacement;
  }
  void residual(std::span<const double> free, std::span<double> result) const override {
    auto trial = expand(free);
    Vector force;
    if (previous_.empty())
      force = solid_.internal_force(trial, dt_);
    else {
      force = solid_.internal_force(updated_displacement(trial), dt_);
      auto velocity = previous_.last(solid_.size());
      for (Index row = 0; row < force.size(); ++row)
        force[row] += solid_.lumped_mass()[row / components_] * (trial[row] - velocity[row]) / dt_;
    }
    std::fill(result.begin(), result.end(), 0);
    for (Index row = 0; row < expansion_.size(); ++row)
      for (auto [r, w] : expansion_[row].free)
        result[r] += w * (force[row] - factor_ * solid_.load()[row]);
    if (!std::isfinite(magnitude(result)))
      throw Error("nonfinite solid equilibrium residual");
  }

private:
  const NonlinearSolidFem &solid_;
  double dt_, factor_;
  std::span<const double> previous_;
  Index components_;
  std::vector<Index> roots_;
  std::vector<DofExpansion> expansion_;
};
}

void NonlinearSolidFem::commit_history(std::span<const double> displacement, double dt) {
  MaterialHistory next(quadrature_.size());
  assemble(displacement, dt, nullptr, &next);
  next.commit();
  history_ = std::move(next);
}

NonlinearInfo NonlinearSolidFem::solve(const DofMap &dofs, std::span<double> displacement, double dt,
                                       double load_factor, NonlinearOptions options) {
  validate_layout(dofs);
  if (displacement.size() != size() || !std::isfinite(options.tolerance) || !std::isfinite(options.damping))
    throw Error("invalid nonlinear solid solve arguments");
  SolidEquilibrium problem(*this, dofs, dt, load_factor);
  auto free = problem.restrict_state(displacement);
  auto info = options.solver ? options.solver->solve(problem, free, options) : newton(problem, free, options);
  if (info.converged) {
    auto solution = problem.expand(free);
    commit_history(solution, dt);
    std::copy(solution.begin(), solution.end(), displacement.begin());
  }
  return info;
}

NonlinearInfo NonlinearSolidFem::backward_euler_step(const DofMap &dofs, std::span<double> state, double dt,
                                                     double load_factor, NonlinearOptions options) {
  validate_layout(dofs);
  if (state.size() != dynamic_size() || !std::isfinite(options.tolerance) || !std::isfinite(options.damping))
    throw Error("invalid nonlinear solid dynamic step arguments");
  SolidEquilibrium problem(*this, dofs, dt, load_factor, state);
  auto free = problem.restrict_state(state.last(size()));
  auto info = options.solver ? options.solver->solve(problem, free, options) : newton(problem, free, options);
  if (info.converged) {
    auto velocity = problem.expand(free);
    auto displacement = problem.updated_displacement(velocity);
    commit_history(displacement, dt);
    std::copy(displacement.begin(), displacement.end(), state.begin());
    std::copy(velocity.begin(), velocity.end(), state.last(size()).begin());
  }
  return info;
}
} // namespace flotelle
