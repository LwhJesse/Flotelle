// SPDX-License-Identifier: MIT
#include <flotelle/adjoint.h>
#include <flotelle/checkpoint.h>
#include <flotelle/parallel.h>

namespace flotelle {
PrimalDerivative::PrimalDerivative(const Map &map, Vector x, const Mesh &mesh, Index rows, double step)
    : geometry_(mesh.geometry_token()), topology_(mesh.topology_token()), rows_(rows), columns_(x.size()) {
  if (x.empty() || !(step > 0 && std::isfinite(step)))
    throw Error("invalid derivative input");
  auto base = map(x);
  if (!rows_)
    rows_ = base.size();
  if (!rows_ || rows_ > base.size())
    throw Error("invalid derivative output");
  for (Index j = 0; j < x.size(); ++j) {
    double value = x[j], h = step * std::max(1., std::abs(value));
    auto sample = [&](double offset) {
      x[j] = value + offset;
      auto y = map(x);
      if (y.size() != base.size())
        throw Error("primal output changed shape");
      return y;
    };
    auto p = sample(h), m = sample(-h), a = sample(h / 2), b = sample(-h / 2);
    x[j] = value;
    for (Index i = 0; i < rows_; ++i) {
      double forward = (4 * (a[i] - base[i]) - (p[i] - base[i])) / h;
      double backward = (4 * (base[i] - b[i]) - (base[i] - m[i])) / h;
      if (!std::isfinite(forward) || !std::isfinite(backward) ||
          std::abs(forward - backward) > 1e-5 * (1 + std::max(std::abs(forward), std::abs(backward))))
        throw Error("undefined derivative or unresolved switch at input " + std::to_string(j));
      double derivative = .5 * forward + .5 * backward;
      if (derivative != 0)
        columns_[j].emplace_back(i, derivative);
    }
  }
  // A limiter can have matching coordinate slopes but no total derivative.
  Vector direction(x.size());
  for (Index j = 0; j < x.size(); ++j) {
    direction[j] = std::sin(1.7 * double(j + 1)) * std::max(1., std::abs(x[j]));
    x[j] += step * direction[j];
  }
  auto expected = jvp(direction), p = map(x);
  for (Index j = 0; j < x.size(); ++j)
    x[j] -= 2 * step * direction[j];
  auto m = map(x);
  if (p.size() != base.size() || m.size() != base.size())
    throw Error("primal output changed shape");
  for (Index i = 0; i < rows_; ++i)
    if (!(std::abs((p[i] - m[i]) / (2 * step) - expected[i]) <= 1e-5 * (1 + std::abs(expected[i]))))
      throw Error("inconsistent combined derivative");
  geometry_.check();
  topology_.check();
}
Vector PrimalDerivative::jvp(std::span<const double> v) const {
  geometry_.check();
  topology_.check();
  if (v.size() != columns_.size())
    throw Error("invalid tangent");
  Vector result(rows_);
  for (Index j = 0; j < v.size(); ++j)
    for (auto [i, d] : columns_[j])
      result[i] += v[j] * d;
  return result;
}
Vector PrimalDerivative::vjp(std::span<const double> w) const {
  geometry_.check();
  topology_.check();
  if (w.size() != rows_)
    throw Error("invalid adjoint");
  Vector result(columns_.size());
  for (Index j = 0; j < columns_.size(); ++j)
    for (auto [i, d] : columns_[j])
      result[j] += w[i] * d;
  return result;
}
PrimalDerivative differentiate(const SpatialOperator &op, Vector state, double time, const Mesh &mesh,
                               Index rows) {
  return PrimalDerivative(
      [&](auto x) {
        Vector out(op.size());
        op.residual(x, time, out);
        return out;
      },
      std::move(state), mesh, rows);
}
#ifdef FLOTELLE_USE_MPI
DistributedDerivative::DistributedDerivative(const MpiRuntime &rt, const SpatialOperator &op, Vector state,
                                             double t, const Mesh &mesh, Index n)
    : runtime(rt), local_size(op.size()), owned(n), local([&] {
        if (rt.maximum(!n || n > op.size() || state.size() != op.size()) != 0)
          throw Error("invalid distributed derivative size");
        rt.exchange(state);
        std::optional<PrimalDerivative> jac;
        try {
          jac.emplace(differentiate(op, std::move(state), t, mesh, n));
        } catch (...) {
        }
        if (rt.maximum(!jac) != 0)
          throw Error("distributed derivative failed on a partition");
        return std::move(*jac);
      }()) {}
Vector DistributedDerivative::jvp(Vector v) const {
  if (runtime.maximum(v.size() != owned) != 0)
    throw Error("invalid owned tangent");
  v.resize(local_size);
  runtime.exchange(v);
  return local.jvp(v);
}
Vector DistributedDerivative::vjp(std::span<const double> w) const {
  if (runtime.maximum(w.size() != owned) != 0)
    throw Error("invalid owned adjoint");
  auto out = local.vjp(w);
  runtime.accumulate_ghosts(out);
  out.resize(owned);
  return out;
}
#endif
Vector moving_inputs(const Mesh &mesh, Vector u) {
  for (auto &p : mesh.points)
    for (auto &v : {p.current, p.velocity})
      u.insert(u.end(), v.begin(), v.begin() + mesh.dimension);
  return u;
}
Vector moving_rate(const Mesh &mesh, const Euler &gas, const FvmOptions &opts,
                   const FvmBoundarySpecification &bc, std::span<const double> x, double time,
                   double interval) {
  Index n = gas.variables(mesh.dimension) * mesh.cells.size();
  if (x.size() != n + 2 * Index(mesh.dimension) * mesh.points.size() || opts.custom_reconstruction)
    throw Error("moving derivative requires compatible inputs and a rebuildable trace");
  Mesh trial = mesh;
  Index i = n;
  for (auto &p : trial.points)
    for (auto v : {&p.current, &p.velocity})
      for (Index k = 0; k < Index(mesh.dimension); ++k)
        (*v)[k] = x[i++];
  trial.rebuild_geometry();
  Vector y(n);
  std::vector<Vec3> flux(trial.faces.size());
  EulerFvm(trial, gas, opts, bc.conditions, bc.operators)
      .conservative_rate(x.first(n), time, y, flux, interval);
  return y;
}
TimeGradient reverse_time(const Checkpoint &start, const TimeStepper &stepper, const Evolution &make,
                          Vector params, std::span<const double> steps, const StepCost &cost) {
  const Index n = start.state.size();
  if (!n || steps.empty() || stepper.has_side_effects() ||
      (start.steps && (start.previous_state.size() != n || !(start.previous_dt > 0))))
    throw Error("invalid replay history or stateful stepper");
  // Augment each state with its lag. Parameters persist across all steps.
  Vector initial = start.state;
  initial.resize(2 * n);
  if (start.steps)
    std::copy(start.previous_state.begin(), start.previous_state.end(), initial.data() + n);
  initial.insert(initial.end(), params.begin(), params.end());
  auto advance = [&](std::span<const double> x, Index i, double t) {
    double dt = steps[i];
    if (!(dt > 0 && std::isfinite(dt)))
      throw Error("invalid replay interval");
    auto p = x.subspan(2 * n);
    auto op = make(start.mesh, p);
    if (!op || op->size() != n)
      throw Error("invalid replay operator");
    Vector next(x.data(), x.data() + n), lag(x.data() + n, x.data() + 2 * n);
    stepper.advance(*op, {next, t, lag, i ? steps[i - 1] : start.previous_dt, start.steps + i, dt, 0});
    if (next.size() != n)
      throw Error("replay changed state width");
    double value = cost(next, p, t, dt);
    next.insert(next.end(), x.begin(), x.begin() + static_cast<std::ptrdiff_t>(n));
    next.insert(next.end(), p.begin(), p.end());
    next.push_back(value);
    return next;
  };
  Vector weights(initial.size());
  TimeGradient out;
  // Replay from one immutable checkpoint, discarding each local Jacobian immediately.
  for (Index end = steps.size(); end > 0; --end) {
    Vector x = initial;
    double t = start.time;
    for (Index i = 0; i + 1 < end; ++i) {
      x = advance(x, i, t);
      x.pop_back();
      t += steps[i];
    }
    auto map = [&](auto z) { return advance(z, end - 1, t); };
    out.objective += map(x).back();
    weights.push_back(1);
    weights = PrimalDerivative(map, x, start.mesh).vjp(weights);
  }
  out.state.assign(weights.data(), weights.data() + n);
  out.previous.assign(weights.data() + n, weights.data() + 2 * n);
  out.parameters.assign(weights.data() + 2 * n, weights.data() + weights.size());
  return out;
}
Vector directional_residual(const ResidualFunction<Dual> &residual, std::span<const double> state,
                            std::span<const double> parameters, std::span<const double> direction,
                            std::span<const double> parameter_direction) {
  if (state.empty() || state.size() != direction.size() ||
      (!parameter_direction.empty() && parameters.size() != parameter_direction.size()))
    throw Error("AD direction size mismatch");
  auto seed = [](std::span<const double> values, std::span<const double> tangent) {
    std::vector<Dual> variables(values.begin(), values.end());
    for (Index index = 0; index < tangent.size(); ++index)
      variables[index].derivative = {tangent[index]};
    return variables;
  };
  auto outputs = residual(seed(state, direction), seed(parameters, parameter_direction));
  if (outputs.size() != state.size())
    throw Error("AD residual size mismatch");
  Vector result;
  for (const auto &output : outputs)
    result.push_back(derivative_at(output, 0));
  return result;
}

ResidualTape::ResidualTape(const ResidualFunction<ReverseScalar> &residual, std::span<const double> state,
                           std::span<const double> parameters) {
  for (auto values : {state, parameters})
    for (double value : values)
      inputs_.push_back(tape_.variable(value));
  std::span<const ReverseScalar> inputs(inputs_);
  outputs_ = residual(inputs.first(state.size()), inputs.subspan(state.size()));
  if (state.empty() || outputs_.size() != state.size())
    throw Error("AD residual size mismatch");
  for (auto output : outputs_)
    if (!std::isfinite(output.value()) || (output.active() && output.tape() != &tape_))
      throw Error("invalid recorded residual");
}

Vector ResidualTape::values() const {
  Vector result;
  for (auto output : outputs_)
    result.push_back(output.value());
  return result;
}

void ResidualTape::apply(std::span<const double> weights, std::span<double> result) const {
  if (result.size() != size())
    throw Error("AD transpose size mismatch");
  auto product = tape_.pullback(outputs_, weights, std::span(inputs_).first(size()));
  std::copy(product.begin(), product.end(), result.begin());
}

Vector ResidualTape::parameter_action(std::span<const double> weights) const {
  return tape_.pullback(outputs_, weights, std::span(inputs_).subspan(size()));
}

AdjointResult ResidualTape::solve(const Objective &objective, double tolerance, Index max_iterations,
                                  const Preconditioner &preconditioner) const {
  if (!std::isfinite(tolerance) || tolerance <= 0 || max_iterations == 0)
    throw Error("invalid adjoint solver options");
  ReverseTape cost_tape;
  std::vector<ReverseScalar> variables;
  for (auto input : inputs_)
    variables.push_back(cost_tape.variable(input.value()));
  std::span<const ReverseScalar> inputs(variables);
  auto cost = objective(inputs.first(size()), inputs.subspan(size()));
  if (!std::isfinite(cost.value()))
    throw Error("nonfinite objective");
  const double seed = 1;
  auto partials = cost_tape.pullback({&cost, 1}, {&seed, 1}, variables);
  AdjointResult result;
  result.multipliers.resize(size());
  result.solve = gmres(*this, std::span(partials).first(size()), result.multipliers, preconditioner,
                       tolerance, max_iterations, std::min<Index>(30, size()));
  if (result.solve.converged) {
    result.gradient = parameter_action(result.multipliers);
    for (Index index = 0; index < result.gradient.size(); ++index)
      result.gradient[index] = partials[size() + index] - result.gradient[index];
  }
  return result;
}

static double primal(double scalar) { return scalar; }
static double primal(const Dual &scalar) { return scalar.value; }
static double primal(ReverseScalar scalar) { return scalar.value(); }

static SparseMatrix frozen_system(const EulerResidual &residual, std::span<const double> state,
                                  const Euler &model, double step, bool transpose) {
  const auto &mesh = residual.mesh;
  mesh.validate();
  double gamma = model.gas.gamma;
  const Index count = model.variables(mesh.dimension);
  if (state.size() != mesh.cells.size() * count || !std::isfinite(gamma) || !std::isfinite(step) || step <= 0)
    throw Error("invalid Euler preconditioner arguments");
  auto values = [&](Index cell) { return state.subspan(cell * count, count); };
  std::vector<std::map<Index, double>> rows(state.size());
  for (Index cell = 0; cell < mesh.cells.size(); ++cell) {
    auto inside = values(cell);
    if (!model.admissible(inside, mesh.dimension))
      throw Error("nonphysical Euler preconditioner state");
    for (Index component = 0; component < count; ++component)
      rows[cell * count + component][cell * count + component] = 1;
    for (Index index : mesh.cells[cell].faces) {
      const auto &face = mesh.faces[index];
      auto normal = face.owner == cell ? face.normal : -1.0 * face.normal;
      auto neighbor = face.owner == cell ? face.neighbor : std::optional<Index>(face.owner);
      auto outside = inside;
      bool extrapolate = false;
      if (!neighbor) {
        auto found = residual.boundaries.find(face.boundary);
        auto kind = found == residual.boundaries.end() ? BoundaryKind::extrapolate : found->second.kind;
        if (kind == BoundaryKind::periodic) {
          if (!face.periodic_partner)
            throw Error("missing periodic preconditioner partner");
          neighbor = mesh.faces.at(*face.periodic_partner).owner;
        } else if (kind == BoundaryKind::dirichlet || kind == BoundaryKind::inlet)
          outside = found->second.state;
        else if (kind == BoundaryKind::extrapolate || kind == BoundaryKind::neumann || kind == BoundaryKind::outlet)
          extrapolate = true;
        else if (kind == BoundaryKind::robin)
          throw Error("unsupported Euler preconditioner boundary");
      }
      if (neighbor)
        outside = values(*neighbor);
      if (!model.admissible(outside, mesh.dimension))
        throw Error("invalid exterior preconditioner state");
      double motion = (face.owner == cell ? 1 : -1) * mesh_flux(mesh, face) / face.area;
      double speed = std::max(model.wave_speed(inside, normal, mesh.dimension),
                              model.wave_speed(outside, normal, mesh.dimension)) + std::abs(motion);
      auto add_block = [&](Index source, double factor, double shift) {
        std::vector<Vector> jacobian(count, Vector(count));
        if (model.ideal())
          jacobian = euler_flux_jacobian(values(source), gamma, normal, mesh.dimension);
        else {
          auto u = values(source);
          Vector v(u.begin(), u.end()), plus(count), minus(count);
          for (Index j = 0; j < count; ++j) {
            double h = 6e-6 * std::max(1.0, std::abs(u[j]));
            v[j] = u[j] + h;
            model.flux(v, normal, mesh.dimension, plus);
            v[j] = u[j] - h;
            model.flux(v, normal, mesh.dimension, minus);
            v[j] = u[j];
            for (Index i = 0; i < count; ++i)
              jacobian[i][j] = (plus[i] - minus[i]) / (2 * h);
          }
        }
        for (Index equation = 0; equation < count; ++equation)
          for (Index variable = 0; variable < count; ++variable) {
            Index row = cell * count + equation, column = source * count + variable;
            if (transpose)
              std::swap(row, column);
            rows[row][column] += step * face.area / mesh.cells[cell].volume * factor *
                                 (jacobian[equation][variable] + (equation == variable ? shift : 0));
          }
      };
      if (extrapolate)
        add_block(cell, 1, 0);
      else {
        add_block(cell, 0.5, speed + motion);
        if (neighbor)
          add_block(*neighbor, 0.5, -speed - motion);
      }
    }
  }
  SparseMatrix matrix;
  matrix.n = rows.size();
  matrix.offsets.push_back(0);
  for (const auto &row : rows) {
    for (auto [column, entry] : row) {
      matrix.columns.push_back(column);
      matrix.entries.push_back(entry);
    }
    matrix.offsets.push_back(matrix.entries.size());
  }
  return matrix;
}

static SparseMatrix frozen_stage(Linearization stage) {
  auto op = dynamic_cast<const EulerFvm *>(stage.spatial);
  if (!op)
    throw Error("frozen_wave requires an Euler FVM linearization");
  return frozen_system({op->mesh(), op->boundaries()}, stage.state, op->physics(), stage.factor,
                       stage.transpose);
}
EulerPreconditioner::EulerPreconditioner(Linearization stage)
    : size_(stage.state.size()), factor_(frozen_stage(stage)) {}

EulerPreconditioner::EulerPreconditioner(const EulerResidual &residual, std::span<const double> state,
                                         double gamma, double step, bool transpose)
    : size_(state.size()), factor_(frozen_system(
                               residual, state,
                               [&] {
                                 IdealGas gas;
                                 gas.gamma = gamma;
                                 return Euler(gas);
                               }(),
                               step, transpose)) {}

void EulerPreconditioner::apply(std::span<const double> rhs, std::span<double> solution) const {
  if (rhs.size() != size_ || solution.size() != size_)
    throw Error("Euler preconditioner size mismatch");
  factor_.apply(rhs, solution);
}

template <class Scalar>
std::vector<Scalar> EulerResidual::operator()(std::span<const Scalar> state,
                                              std::span<const Scalar> parameters) const {
  using std::sqrt;
  const Index count = static_cast<Index>(mesh.dimension + 2);
  if (parameters.size() != 1 || !(primal(parameters.front()) > 1) ||
      state.size() != mesh.cells.size() * count)
    throw Error("Euler AD expects a cell state and gamma");
  const Scalar gamma = parameters.front();
  std::vector<Scalar> result(state.size());
  auto cell_state = [&](Index cell) { return state.subspan(cell * count, count); };
  for (const Face &face : mesh.faces) {
    const auto left = cell_state(face.owner);
    auto right = left;
    std::vector<Scalar> ghost;
    if (face.neighbor)
      right = cell_state(*face.neighbor);
    else if (auto found = boundaries.find(face.boundary); found != boundaries.end()) {
      const auto &condition = found->second;
      switch (condition.kind) {
      case BoundaryKind::periodic:
        if (!face.periodic_partner)
          throw Error("unpaired AD periodic face");
        right = cell_state(mesh.faces.at(*face.periodic_partner).owner);
        break;
      case BoundaryKind::inlet:
      case BoundaryKind::dirichlet:
        if (condition.state.size() != count)
          throw Error("invalid AD boundary state");
        ghost.assign(condition.state.begin(), condition.state.end());
        right = ghost;
        break;
      case BoundaryKind::slip_wall:
      case BoundaryKind::symmetry: {
        ghost.assign(left.begin(), left.end());
        double speed = dot(condition.wall_velocity, face.normal);
        Scalar impulse = left[0] * speed;
        for (Index axis = 0; axis < count - 2; ++axis)
          impulse = impulse - left[axis + 1] * face.normal[axis];
        for (Index axis = 0; axis < count - 2; ++axis)
          ghost[axis + 1] = left[axis + 1] + 2 * impulse * face.normal[axis];
        ghost.back() = left.back() + 2 * impulse * speed;
        right = ghost;
        break;
      }
      case BoundaryKind::extrapolate:
      case BoundaryKind::neumann:
      case BoundaryKind::outlet:
        break;
      default:
        throw Error("unsupported Euler AD boundary");
      }
    }
    auto wave_speed = [&](std::span<const Scalar> values) {
      if (!(primal(values[0]) > 0))
        throw Error("invalid AD density");
      Scalar normal_velocity{}, momentum_squared{};
      for (Index axis = 0; axis < count - 2; ++axis) {
        auto momentum = values[axis + 1];
        normal_velocity = normal_velocity + momentum * face.normal[axis] / values[0];
        momentum_squared = momentum_squared + momentum * momentum;
      }
      Scalar pressure = (gamma - 1) * (values.back() - 0.5 * momentum_squared / values[0]);
      if (!(primal(pressure) > 0))
        throw Error("invalid AD pressure");
      return (primal(normal_velocity) < 0 ? 0 - normal_velocity : normal_velocity) +
             sqrt(gamma * pressure / values[0]);
    };
    auto left_speed = wave_speed(left), right_speed = wave_speed(right);
    double motion = mesh_flux(mesh, face) / face.area;
    Scalar speed = (primal(left_speed) < primal(right_speed) ? right_speed : left_speed) + std::abs(motion);
    auto left_flux = euler_flux_generic<Scalar>(left, gamma, face.normal, mesh.dimension);
    auto right_flux = euler_flux_generic<Scalar>(right, gamma, face.normal, mesh.dimension);
    for (Index component = 0; component < count; ++component) {
      Scalar flux = rusanov_component(left_flux[component] - motion * left[component],
                                      right_flux[component] - motion * right[component], speed,
                                      left[component], right[component]);
      auto &owner = result[face.owner * count + component];
      owner = owner - face.area * (flux + motion * left[component]);
      if (face.neighbor) {
        auto &neighbor = result[*face.neighbor * count + component];
        neighbor = neighbor + face.area * (flux + motion * right[component]);
      }
    }
  }
  for (Index index = 0; index < state.size(); ++index)
    result[index] = result[index] / mesh.cells[index / count].volume;
  return result;
}
template std::vector<double> EulerResidual::operator()(std::span<const double>,
                                                       std::span<const double>) const;
template std::vector<Dual> EulerResidual::operator()(std::span<const Dual>, std::span<const Dual>) const;
template std::vector<ReverseScalar> EulerResidual::operator()(std::span<const ReverseScalar>,
                                                              std::span<const ReverseScalar>) const;
} // namespace flotelle
