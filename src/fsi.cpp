// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/fsi.h>
#include <flotelle/geometry.h>
#include <flotelle/mesh_motion.h>
#include <limits>
#include <set>

namespace flotelle {
CouplingResult advance_deforming_fsi(Mesh &fluid, const Euler &gas, Vector &fluid_state,
                                     const ElasticityFem &solid, const DofMap &supports, Vector &solid_state,
                                     double &time, double dt, const PlanarFsiOptions &options) {
  const Mesh &structure = solid.mesh();
  const Index dimension = static_cast<Index>(fluid.dimension), components = gas.variables(fluid.dimension);
  if (&fluid == &structure || &fluid_state == &solid_state || structure.dimension != fluid.dimension ||
      fluid_state.size() != fluid.cells.size() * components || solid_state.size() != solid.size() ||
      !(dt > 0 && std::isfinite(time + dt) && time + dt > time) || options.max_iterations == 0 ||
      !(options.relaxation > 0 && options.relaxation <= 1 && options.tolerance > 0 && std::isfinite(options.tolerance)))
    throw Error("invalid deforming FSI data");
  fluid.validate();
  supports.validate();
  InterfaceMap transfer(structure, options.solid_boundary, fluid, options.fluid_boundary, true);
  if (options.exterior.contains(options.fluid_boundary))
    throw Error("ambiguous moving interface");
  std::map<Vec3, Vec3> displacement;
  const Index count = solid.size() / 2;
  auto vector_at = [&](std::span<const double> values, Index node) {
    Vec3 result{};
    for (Index axis = 0; axis < dimension; ++axis)
      result[axis] = values[node * dimension + axis];
    return result;
  };
  std::vector<Vec3> velocity(fluid.points.size());
  for (auto &[node, row] : transfer.rows()) {
    auto &p = fluid.points[node];
    auto u = transfer.motion(node, [&](Index j) { return vector_at(solid_state, j); });
    if (norm(p.current - p.reference - u) > 1e-9)
      throw Error("inconsistent interface displacement");
    velocity[node] =
        transfer.motion(node, [&](Index j) { return vector_at(std::span(solid_state).subspan(count), j); });
  }
  Vector rate(fluid_state.size());
  std::vector<Vec3> momentum(fluid.faces.size());
  CouplingResult result;
  for (Index iteration = 0; iteration < options.max_iterations; ++iteration) {
    Mesh moved = fluid;
    for (auto &point : moved.points)
      point.reference = point.current;
    for (auto &[node, row] : transfer.rows())
      displacement[moved.points[node].reference] = dt * velocity[node];
    LaplacianMeshMotion motion([&](Vec3 position, double) {
      auto found = displacement.find(position);
      return found == displacement.end() ? Vec3{} : found->second;
    });
    motion.move(moved, dt);
    Mesh trial = fluid;
    for (Index node = 0; node < moved.points.size(); ++node) {
      moved.points[node].reference = fluid.points[node].reference;
      trial.points[node].velocity = moved.points[node].velocity;
      trial.points[node].current = 0.5 * (fluid.points[node].current + moved.points[node].current);
    }
    trial.rebuild_geometry();
    std::map<std::string, BoundaryCondition> walls;
    for (Index index = 0; index < trial.faces.size(); ++index) {
      auto &face = trial.faces[index];
      const auto &updated = moved.faces[index];
      if (dot(updated.normal, fluid.faces[index].normal) <= 0 ||
          dot(updated.center - moved.cells[updated.owner].center, updated.normal) <= 0)
        throw Error("folded FSI mesh");
      if (face.neighbor)
        continue;
      if (auto it = options.exterior.find(face.boundary); it != options.exterior.end()) {
        walls[face.boundary] = it->second;
        continue;
      }
      if (face.periodic_partner)
        throw Error("unspecified periodic exterior");
      face.boundary = std::to_string(index);
      auto &wall = walls[face.boundary];
      wall.kind = BoundaryKind::slip_wall;
      wall.wall_velocity = (mesh_flux(trial, face, dt) / face.area) * face.normal;
      if (fluid.faces[index].boundary != options.fluid_boundary && std::abs(dot(wall.wall_velocity, face.normal)) > 1e-10)
        throw Error("constrain FSI edges against motion through fixed walls");
    }
    EulerFvm(trial, gas, {}, walls).conservative_rate(fluid_state, time, rate, momentum, dt);
    Vector force(count);
    for (Index index = 0; index < fluid.faces.size(); ++index) {
      const auto &face = fluid.faces[index];
      if (face.neighbor || face.boundary != options.fluid_boundary)
        continue;
      const auto &mid = trial.faces[index];
      auto weights = face_area_weights(trial, mid, dt);
      double pressure = dot(momentum[index], mid.normal);
      auto nodes = face_nodes(trial, mid, mid.owner);
      for (Index j = 0; j < weights.size(); ++j)
        transfer.load(nodes.at(j), pressure * weights[j], force, dimension);
    }
    auto next_solid = solid.midpoint_step(supports, solid_state, force, dt);
    result = {iteration + 1, 0, false};
    for (auto &[node, row] : transfer.rows()) {
      Vec3 midpoint = transfer.motion(
          node, [&](Index j) { return (vector_at(next_solid, j) - vector_at(solid_state, j)) / dt; });
      auto difference = midpoint - velocity[node];
      result.residual = std::max(result.residual, norm(difference));
      velocity[node] = velocity[node] + options.relaxation * difference;
    }
    if (result.residual > options.tolerance)
      continue;
    Vector updated(rate.size());
    for (Index cell = 0; cell < fluid.cells.size(); ++cell) {
      for (Index component = 0; component < components; ++component) {
        Index row = cell * components + component;
        updated[row] = (fluid.cells[cell].volume * fluid_state[row] + dt * rate[row]) / moved.cells[cell].volume;
      }
      if (!gas.admissible(std::span(updated).subspan(cell * components, components), fluid.dimension))
        throw Error("nonphysical deforming FSI update");
    }
    fluid = std::move(moved);
    fluid_state = std::move(updated);
    solid_state = std::move(next_solid);
    time += dt;
    result.converged = true;
    break;
  }
  return result;
}

CouplingResult advance_planar_fsi(Mesh &fluid, const Euler &gas, Vector &fluid_state,
                                  const ElasticityFem &solid, const DofMap &supports, Vector &solid_state,
                                  double &time, double dt, const PlanarFsiOptions &options) {
  const Mesh &structure = solid.mesh();
  Index dimension = static_cast<Index>(fluid.dimension), variables = gas.variables(fluid.dimension);
  if (&fluid == &structure || &fluid_state == &solid_state || fluid.dimension != structure.dimension ||
      fluid_state.size() != variables * fluid.cells.size() || solid_state.size() != solid.size() ||
      supports.entities != structure.points.size() || supports.components != dimension ||
      supports.location != Location::vertex || supports.per_component != 1 ||
      !(dt > 0 && std::isfinite(time + dt) && time + dt > time) || !std::isfinite(options.tolerance) ||
      options.fluid_boundary.empty() || options.solid_boundary.empty())
    throw Error("invalid planar FSI data");
  fluid.validate();
  supports.validate();
  Mesh reference = fluid;
  for (auto &point : reference.points)
    point.current = point.reference;
  reference.rebuild_geometry();
  FsiCoupler coupling(reference, options.fluid_boundary, structure, options.solid_boundary);
  (void)ConservativeCartesianTransfer(reference, reference);
  auto interface = std::ranges::find_if(reference.faces, [&](const Face &face) {
    return !face.neighbor && face.boundary == options.fluid_boundary;
  });
  Vec3 normal = interface->normal;
  Index axis = 0;
  while (axis < dimension && std::abs(normal[axis]) < 0.5)
    ++axis;
  if (axis == dimension)
    throw Error("invalid planar FSI normal");
  double plane = interface->center[axis], opposite = plane;
  for (const auto &point : reference.points)
    if (normal[axis] * (point.reference[axis] - opposite) < 0)
      opposite = point.reference[axis];
  double length = plane - opposite;
  if (length == 0)
    throw Error("empty planar FSI chamber");
  std::map<std::string, BoundaryCondition> walls;
  Index first_face = static_cast<Index>(interface - reference.faces.begin());
  for (const auto &face : reference.faces) {
    if (face.neighbor)
      continue;
    bool moving = face.boundary == options.fluid_boundary;
    if (face.periodic_partner || (moving && norm(face.normal - normal) > 1e-10) ||
        (std::abs(face.normal[axis]) > 1e-10 &&
         std::abs(face.center[axis] - (moving ? plane : opposite)) > 1e-10))
      throw Error("planar FSI requires a closed Cartesian chamber with one moving end");
    walls[face.boundary].kind = BoundaryKind::slip_wall;
  }
  DofMap tied = supports;
  tied.masters.resize(tied.size());
  std::optional<Index> root;
  for (const auto &face : structure.faces) {
    if (face.neighbor || face.boundary != options.solid_boundary)
      continue;
    if (norm(face.normal + normal) > 1e-10)
      throw Error("planar FSI requires opposing interface normals");
    for (Index vertex : face.vertices) {
      Index row = tied.natural_index(vertex, axis);
      if (!root)
        root = row;
      if (!supports.masters.empty() && supports.masters[row])
        throw Error("planar FSI owns the interface normal constraints");
      if (row != *root)
        tied.masters[row] = *root;
    }
  }
  Index count = solid.size() / 2;
  double initial = solid_state[*root];
  for (const auto &point : fluid.points) {
    double fraction = (point.reference[axis] - opposite) / length;
    auto expected = point.reference;
    expected[axis] += fraction * initial;
    if (fraction < 0 || fraction > 1 || norm(expected - point.current) > 1e-10)
      throw Error("inconsistent fluid and solid interface positions");
  }
  Field<double> speed("fluid_speed", Location::face, FieldRole::primary, fluid.faces.size(), 1);
  Field<double> pressure("fluid_pressure", Location::face, FieldRole::auxiliary, fluid.faces.size(), 1);
  Field<double> response("solid_speed", Location::face, FieldRole::primary, structure.faces.size(), 1);
  Field<double> traction("solid_traction", Location::face, FieldRole::auxiliary, structure.faces.size(), 1);
  std::fill(speed.values().begin(), speed.values().end(), solid_state[count + *root]);
  Mesh moving = fluid;
  Vector rate(fluid_state.size()), next_solid;
  std::vector<Vec3> flux(fluid.faces.size());
  auto solve_fluid = [&](const Field<double> &velocity, Field<double> &load) {
    double trial = velocity.value(first_face, 0);
    for (auto &point : moving.points) {
      point.velocity = {};
      point.velocity[axis] = trial * (point.reference[axis] - opposite) / length;
    }
    walls.at(options.fluid_boundary).wall_velocity[axis] = trial;
    EulerFvm discretization(moving, gas, {}, walls);
    discretization.conservative_rate(fluid_state, time, rate, flux);
    for (Index index = 0; index < moving.faces.size(); ++index)
      if (moving.faces[index].boundary == options.fluid_boundary)
        load.value(index, 0) = flux[index][axis];
  };
  auto solve_solid = [&](const Field<double> &load, Field<double> &velocity) {
    Vector extra(count);
    for (Index index = 0; index < structure.faces.size(); ++index) {
      const auto &face = structure.faces[index];
      if (face.neighbor || face.boundary != options.solid_boundary)
        continue;
      double share = load.value(index, 0) * face.area / static_cast<double>(face.vertices.size());
      for (Index vertex : face.vertices)
        extra[dimension * vertex + axis] += share;
    }
    next_solid = solid.midpoint_step(tied, solid_state, extra, dt);
    double midpoint = 0.5 * (solid_state[count + *root] + next_solid[count + *root]);
    std::fill(velocity.values().begin(), velocity.values().end(), midpoint);
  };
  auto result = coupling.iterate(speed, pressure, response, traction, solve_fluid, solve_solid,
                                 options.relaxation, options.tolerance, options.max_iterations);
  if (!result.converged)
    return result;
  double final_position = next_solid[*root];
  if (!(1 + final_position / length > 0))
    throw Error("collapsed planar FSI chamber");
  for (auto &point : moving.points) {
    double fraction = (point.reference[axis] - opposite) / length;
    point.current[axis] = point.reference[axis] + fraction * final_position;
    point.velocity[axis] = fraction * (final_position - initial) / dt;
  }
  moving.rebuild_geometry();
  Vector next_fluid(fluid_state.size());
  for (Index cell = 0; cell < fluid.cells.size(); ++cell) {
    for (Index component = 0; component < variables; ++component) {
      Index row = variables * cell + component;
      next_fluid[row] = (fluid.cells[cell].volume * fluid_state[row] + dt * rate[row]) / moving.cells[cell].volume;
    }
    if (!gas.admissible(std::span(next_fluid).subspan(cell * variables, variables), fluid.dimension))
      throw Error("nonphysical planar FSI update");
  }
  fluid = std::move(moving);
  fluid_state = std::move(next_fluid);
  solid_state = std::move(next_solid);
  time += dt;
  return result;
}
} // namespace flotelle
