// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/interfaces.h>
#include <flotelle/reference_elements.h>
#include <flotelle/transport.h>
#include <limits>

namespace flotelle {
static double boundary_value(const ScalarBoundary &bc, Vec3 face, double time) {
  return bc.spatial_value ? bc.spatial_value(face, time) : bc.value;
}
static double robin_value(const ScalarBoundary &bc, double cell, double h, double target) {
  double denominator = bc.robin_alpha + bc.robin_beta / h;
  if (std::abs(denominator) < 1e-14)
    throw Error("singular Robin boundary");
  return (target + bc.robin_beta * cell / h) / denominator;
}
static Vec3 solve_least_squares(std::array<std::array<double, 4>, 3> a, int d) {
  for (int k = 0; k < d; ++k) {
    int pivot = k;
    for (int i = k + 1; i < d; ++i)
      if (std::abs(a[static_cast<Index>(i)][static_cast<Index>(k)]) >
          std::abs(a[static_cast<Index>(pivot)][static_cast<Index>(k)]))
        pivot = i;
    if (std::abs(a[static_cast<Index>(pivot)][static_cast<Index>(k)]) < 1e-24)
      return {};
    std::swap(a[static_cast<Index>(pivot)], a[static_cast<Index>(k)]);
    double diagonal = a[static_cast<Index>(k)][static_cast<Index>(k)];
    for (int j = k; j <= d; ++j)
      a[static_cast<Index>(k)][static_cast<Index>(j)] /= diagonal;
    for (int i = 0; i < d; ++i)
      if (i != k) {
        double factor = a[static_cast<Index>(i)][static_cast<Index>(k)];
        for (int j = k; j <= d; ++j)
          a[static_cast<Index>(i)][static_cast<Index>(j)] -=
              factor * a[static_cast<Index>(k)][static_cast<Index>(j)];
      }
  }
  Vec3 gradient{};
  for (int i = 0; i < d; ++i)
    gradient[static_cast<Index>(i)] = a[static_cast<Index>(i)][static_cast<Index>(d)];
  return gradient;
}
ScalarTransport::ScalarTransport(const Mesh &mesh, Velocity velocity, double diffusion, Source source,
                                 std::map<std::string, ScalarBoundary> boundary)
    : mesh_(mesh), velocity_(std::move(velocity)), diffusivity_(diffusion), source_(std::move(source)),
      boundary_(std::move(boundary)) {
  mesh_.validate();
  mesh_.require_ghost_layers(required_ghost_layers());
  if (diffusivity_ < 0)
    throw Error("negative diffusivity");
  if (!velocity_)
    velocity_ = [](Vec3, double) { return Vec3{}; };
  if (!source_)
    source_ = [](Vec3, double) { return 0.0; };
}
void ScalarTransport::residual(std::span<const double> state, double time, std::span<double> out) const {
  if (state.size() != size() || out.size() != size())
    throw Error("scalar transport size mismatch");
  std::fill(out.begin(), out.end(), 0);
  Vector volume_rate(mesh_.cells.size(), 0);
  std::vector<Vec3> gradients(mesh_.cells.size());
  if (diffusivity_ > 0)
    for (Index c = 0; c < mesh_.cells.size(); ++c) {
      std::array<std::array<double, 4>, 3> a{};
      for (Index fi : mesh_.cells[c].faces) {
        const Face &face = mesh_.faces[fi];
        Vec3 delta{};
        double difference = 0;
        if (face.neighbor) {
          Index other = face.owner == c ? *face.neighbor : face.owner;
          delta = mesh_.cells[other].center - mesh_.cells[c].center;
          difference = state[other] - state[c];
        } else {
          const auto it = boundary_.find(face.boundary);
          ScalarBoundary bc = it == boundary_.end() ? ScalarBoundary{} : it->second;
          if (bc.kind == ScalarBoundary::Kind::periodic)
            continue;
          Vec3 outward = face.owner == c ? face.normal : -1.0 * face.normal;
          double h = dot(face.center - mesh_.cells[c].center, outward);
          if (h <= 0)
            throw Error("invalid boundary face distance");
          double target = boundary_value(bc, face.center, time);
          if (bc.kind == ScalarBoundary::Kind::neumann) {
            delta = h * outward;
            difference = target * h;
          } else {
            double value =
                bc.kind == ScalarBoundary::Kind::robin ? robin_value(bc, state[c], h, target) : target;
            delta = face.center - mesh_.cells[c].center;
            difference = value - state[c];
          }
        }
        double weight = 1 / std::max(1e-30, dot(delta, delta));
        for (int i = 0; i < mesh_.dimension; ++i) {
          Index ii = static_cast<Index>(i);
          a[ii][static_cast<Index>(mesh_.dimension)] += weight * delta[ii] * difference;
          for (int j = 0; j < mesh_.dimension; ++j)
            a[ii][static_cast<Index>(j)] += weight * delta[ii] * delta[static_cast<Index>(j)];
        }
      }
      gradients[c] = solve_least_squares(a, mesh_.dimension);
    }
  for (const auto &f : mesh_.faces) {
    Index o = f.owner;
    double left = state[o], right = left;
    Vec3 delta{};
    bool has_neighbor = f.neighbor.has_value();
    ScalarBoundary bc;
    if (has_neighbor) {
      right = state[*f.neighbor];
      delta = mesh_.cells[*f.neighbor].center - mesh_.cells[o].center;
    } else {
      auto it = boundary_.find(f.boundary);
      if (it != boundary_.end())
        bc = it->second;
      delta = 2.0 * (f.center - mesh_.cells[o].center);
      double prescribed = boundary_value(bc, f.center, time);
      if (bc.kind == ScalarBoundary::Kind::dirichlet)
        right = 2 * prescribed - left;
      else if (bc.kind == ScalarBoundary::Kind::robin) {
        double h = dot(f.center - mesh_.cells[o].center, f.normal);
        if (h <= 0)
          throw Error("invalid Robin face distance");
        right = 2 * robin_value(bc, left, h, prescribed) - left;
      } else if (bc.kind == ScalarBoundary::Kind::periodic) {
        if (!f.periodic_partner)
          throw Error("unmapped periodic face");
        right = state[mesh_.faces[*f.periodic_partner].owner];
      } else
        right = left + prescribed * norm(delta);
    }
    double mesh_rate = mesh_flux(mesh_, f);
    double normal_speed = dot(velocity_(f.center, time), f.normal) - mesh_rate / f.area;
    volume_rate[o] += mesh_rate;
    if (has_neighbor)
      volume_rate[*f.neighbor] -= mesh_rate;
    double advective = normal_speed * (normal_speed >= 0 ? left : right);
    Vec3 average = gradients[o];
    if (has_neighbor)
      average = 0.5 * (average + gradients[*f.neighbor]);
    double gradient = dot(average, f.normal) + (right - left - dot(average, delta)) * dot(delta, f.normal) /
                                                   std::max(1e-30, dot(delta, delta));
    if (!has_neighbor && bc.kind == ScalarBoundary::Kind::neumann)
      gradient = boundary_value(bc, f.center, time);
    double flux = (advective - diffusivity_ * gradient) * f.area;
    out[o] -= flux / mesh_.cells[o].volume;
    if (has_neighbor)
      out[*f.neighbor] += flux / mesh_.cells[*f.neighbor].volume;
  }
  for (Index c = 0; c < mesh_.cells.size(); ++c)
    out[c] += source_(mesh_.cells[c].center, time) - state[c] * volume_rate[c] / mesh_.cells[c].volume;
}

static Index cartesian_axis(Vec3 normal, Index dimension) {
  for (Index axis = 0; axis < dimension; ++axis) {
    Vec3 aligned{};
    aligned[axis] = std::copysign(1.0, normal[axis]);
    if (norm(normal - aligned) < 1e-12)
      return axis;
  }
  throw Error("scalar DG requires axis-aligned faces");
}

// Local mass factors are reusable for projection and every subsequent stage.
static void factor_mass(Vector &m, Index n) {
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j <= i; ++j) {
      double &v = m[i * n + j];
      for (Index k = 0; k < j; ++k)
        v -= m[i * n + k] * m[j * n + k];
      if (i == j && !(v > 0))
        throw Error("singular element mass");
      v = i == j ? std::sqrt(v) : v / m[j * n + j];
    }
}
static void mass_solve(const Vector &m, std::span<double> u) {
  Index n = u.size();
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < i; ++j)
      u[i] -= m[i * n + j] * u[j];
    u[i] /= m[i * n + i];
  }
  for (Index i = n; i-- > 0;) {
    for (Index j = i + 1; j < n; ++j)
      u[i] -= m[j * n + i] * u[j];
    u[i] /= m[i * n + i];
  }
}
Field<> SimplexLayout::transfer(const SimplexLayout &source, const Field<> &values) const {
  if (mesh_ != source.mesh_ || values.location() != Location::element_node ||
      values.entities() != source.size())
    throw Error("incompatible p-transfer");
  auto result =
      field(values.name(), values.role(), values.components(), values.time_levels(), values.layout());
  for (Index c = 0; c < elements_.size(); ++c) {
    const auto &from = source.element(c), &to = element(c);
    Index n = to.size(), m = from.size();
    std::vector<Vector> columns(m, Vector(n));
    if (n >= m) {
      for (Index i = 0; i < n; ++i) {
        auto shapes = from.shapes(to.nodes()[i]);
        for (Index j = 0; j < m; ++j)
          columns[j][i] = shapes[j].value;
      }
    } else {
      // Physical L2 restriction preserves the cell integral even on curved geometry.
      Vector mass(n * n);
      to.integrate(from.order() + to.order() + 3, [&](const IntegrationPoint &q) {
        auto a = to.shapes(q.reference), b = from.shapes(q.reference);
        for (Index i = 0; i < n; ++i) {
          for (Index j = 0; j < n; ++j)
            mass[i * n + j] += q.weight * a[i].value * a[j].value;
          for (Index j = 0; j < m; ++j)
            columns[j][i] += q.weight * a[i].value * b[j].value;
        }
      });
      factor_mass(mass, n);
      for (auto &col : columns)
        mass_solve(mass, col);
    }
    for (Index level = 0; level < values.time_levels(); ++level)
      for (Index d = 0; d < values.components(); ++d)
        for (Index i = 0; i < n; ++i)
          for (Index j = 0; j < m; ++j)
            result.value(index(c, i), d, level) += columns[j][i] * values.value(source.index(c, j), d, level);
  }
  return result;
}
void ScalarAdvectionDg::check_mesh() const {
  revision_.check();
  for (const auto &point : mesh_.points)
    if (point.velocity != Vec3{})
      throw Error("scalar DG requires a stationary mesh");
}
std::vector<ShapeFunction> ScalarAdvectionDg::basis(Index c, Vec3 local, Vec3 x) const {
  if (layout_)
    return layout_->element(c).shapes(local);
  std::vector<ShapeFunction> shapes(modes_);
  shapes[0].value = 1;
  for (Index d = 0; d < modes_ - 1; ++d) {
    shapes[d + 1].derivative[d] = 2 / widths_[c][d];
    shapes[d + 1].value = shapes[d + 1].derivative[d] * (x[d] - mesh_.cells[c].center[d]);
  }
  return shapes;
}
ScalarAdvectionDg::ScalarAdvectionDg(const Mesh &mesh, Vec3 velocity,
                                     std::map<std::string, ScalarBoundary> boundaries, double diffusion,
                                     int order)
    : ScalarAdvectionDg(
          mesh, order, [=](Vec3) { return Coefficients{velocity, diffusion}; }, std::move(boundaries)) {}

ScalarAdvectionDg::ScalarAdvectionDg(const Mesh &mesh, int order, CoefficientField coefficients,
                                     std::map<std::string, ScalarBoundary> boundaries)
    : ScalarAdvectionDg(mesh, std::vector<int>(mesh.cells.size(), order), std::move(coefficients),
                        std::move(boundaries)) {}
ScalarAdvectionDg::ScalarAdvectionDg(const Mesh &mesh, std::span<const int> orders,
                                     CoefficientField coefficients,
                                     std::map<std::string, ScalarBoundary> boundaries)
    : mesh_(mesh), revision_(mesh.geometry_token()), modes_(static_cast<Index>(mesh.dimension + 1)) {
  mesh.validate();
  check_mesh();
  if (orders.size() != mesh.cells.size() || !coefficients || mesh.cells.empty() ||
      mesh.available_ghost_layers)
    throw Error("expected complete scalar DG mesh and coefficients");
  const Index dim = modes_ - 1;
  // Preserve the compact Cartesian modal P1 representation for existing cases.
  const bool nodal = !std::ranges::all_of(orders, [](int p) { return p == 1; }) ||
                     !std::ranges::all_of(mesh.cells, [&](const Cell &cell) {
                       return cell.type == (dim == 2 ? CellType::quadrilateral : CellType::hexahedron);
                     });
  if (nodal) {
    layout_.emplace(mesh, orders);
    modes_ = std::ranges::all_of(orders, [&](int p) { return p == orders.front(); }) &&
                     std::ranges::all_of(mesh.cells,
                                         [&](const Cell &c) { return c.type == mesh.cells.front().type; })
                 ? layout_->element(0).size()
                 : 0;
  } else {

    widths_.resize(mesh.cells.size());
    for (Index c = 0; c < mesh.cells.size(); ++c) {
      auto &cell = mesh.cells[c];
      if (cell.type != (dim == 2 ? CellType::quadrilateral : CellType::hexahedron) ||
          cell.faces.size() != 2 * dim)
        throw Error("invalid Cartesian DG cell");
      std::array<bool, 6> seen{};
      for (Index fi : cell.faces) {
        auto &f = mesh.faces[fi];
        Vec3 outward = f.owner == c ? f.normal : -1. * f.normal;
        Index d = cartesian_axis(outward, dim), side = 2 * d + (outward[d] > 0 ? 1 : 0);
        double h = cell.volume / f.area;
        if (seen[side] || (f.owner != c && f.neighbor != c) ||
            norm(f.center - cell.center - (.5 * h) * outward) > 1e-9 * h)
          throw Error("scalar DG requires Cartesian cells");
        seen[side] = true;
        widths_[c][d] = h;
      }
    }
  }
  auto sample = [&](Vec3 x) {
    auto a = coefficients(x);
    if (!std::isfinite(norm(a.velocity)) || (dim == 2 && a.velocity[2] != 0) ||
        !std::isfinite(a.diffusivity) || a.diffusivity < 0)
      throw Error("invalid DG coefficients");
    return a;
  };
  mean_weights_.resize(layout_ ? layout_->size() : mesh.cells.size() * modes_);
  std::vector<std::map<Index, double>> rows(size());
  Vector rates(mesh.cells.size());
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    Index n = modes(c);
    auto &mass = factors_.emplace_back(n * n);
    visit_quadrature(mesh, c, GaussQuadrature{510}, nodal ? 2 * orders[c] + 3 : 3,
                     [&](const IntegrationPoint &q) {
                       auto shapes = basis(c, q.reference, q.position);
                       auto [v, k] = sample(q.position);
                       for (Index i = 0; i < n; ++i) {
                         if (nodal)
                           mean_weights_[offset(c) + i] += q.weight * shapes[i].value / mesh.cells[c].volume;
                         for (Index j = 0; j < n; ++j) {
                           mass[i * n + j] += q.weight * shapes[i].value * shapes[j].value;
                           rows[offset(c) + i][offset(c) + j] +=
                               q.weight * (dot(v, shapes[i].derivative) * shapes[j].value -
                                           k * dot(shapes[i].derivative, shapes[j].derivative));
                         }
                       }
                     });
    if (!nodal)
      mean_weights_[offset(c)] = 1;
    factor_mass(mass, n);
  }
  for (Index fi = 0; fi < mesh.faces.size(); ++fi) {
    auto &f = mesh.faces[fi];
    Index l = f.owner;
    auto other = f.neighbor;
    Face match = f;
    ScalarBoundary bc;
    if (!other && boundaries.contains(f.boundary))
      bc = boundaries.at(f.boundary);
    if (!other && bc.kind == ScalarBoundary::Kind::periodic) {
      if (!f.periodic_partner || *f.periodic_partner >= mesh.faces.size())
        throw Error("unmapped scalar DG periodic face");
      match = mesh.faces[*f.periodic_partner];
      if (match.neighbor || match.periodic_partner != fi || !boundaries.contains(match.boundary) ||
          boundaries.at(match.boundary).kind != bc.kind || norm(match.normal + f.normal) > 1e-10)
        throw Error("inconsistent scalar DG periodic pair");
      if (fi > *f.periodic_partner)
        continue;
      other = match.owner;
      // Use the owner's corner order on both traces, even for a reversed periodic loop.
      for (Index i = 0; i < f.vertices.size(); ++i) {
        auto x = mesh.points[f.vertices[i]].current + (match.center - f.center);
        auto &ids = mesh.faces[*f.periodic_partner].vertices;
        auto it =
            std::ranges::find_if(ids, [&](Index id) { return norm(mesh.points[id].current - x) < 1e-10; });
        if (it == ids.end())
          throw Error("inconsistent translated DG corners");
        match.vertices.at(i) = *it;
      }
    }
    Index r = other.value_or(l);
    if (other)
      neighbors_.emplace_back(l, r);
    if (bc.kind == ScalarBoundary::Kind::robin &&
        (!std::isfinite(bc.robin_alpha + bc.robin_beta) || bc.robin_alpha < 0 || bc.robin_beta < 0 ||
         bc.robin_alpha + bc.robin_beta == 0))
      throw Error("invalid scalar DG Robin coefficients");
    std::vector<SurfacePoint> left, right;
    if (nodal) {
      int degree = 2 * std::max(orders[l], orders[r]) + 3;
      left = layout_->element(l).face_points(f, degree);
      if (other)
        right = layout_->element(r).face_points(match, degree);
    } else {
      Index axis = cartesian_axis(f.normal, dim), count = Index{1} << (dim - 1);
      for (Index p = 0; p < count; ++p) {
        Vec3 delta{};
        Index bits = p;
        for (Index d = 0; d < dim; ++d)
          if (d != axis) {
            if (std::abs(widths_[l][d] - widths_[r][d]) > 1e-9 * widths_[l][d])
              throw Error("scalar DG requires matching face extents");
            delta[d] = (bits & 1 ? 1. : -1.) * widths_[l][d] / std::sqrt(12.);
            bits >>= 1;
          }
        left.push_back({{}, f.center + delta, f.normal, f.area / static_cast<double>(count)});
        if (other)
          right.push_back({{}, match.center + delta, -1. * f.normal, left.back().weight});
      }
    }
    for (Index p = 0; p < left.size(); ++p) {
      auto [local, x, normal, w] = left[p];
      auto a = basis(l, local, x);
      auto [velocity, k] = sample(x);
      double speed = dot(velocity, normal);
      std::vector<ShapeFunction> b;
      if (other) {
        auto q = right.at(p);
        if (norm(q.position - x - (match.center - f.center)) > 1e-10 || norm(q.normal + normal) > 1e-10 ||
            std::abs(q.weight - w) > 1e-10 * w)
          throw Error("mismatched DG trace");
        b = basis(r, q.reference, q.position);
        auto opposite = sample(q.position);
        if (std::abs(dot(opposite.velocity, normal) - speed) > 1e-10 ||
            std::abs(opposite.diffusivity - k) > 1e-10)
          throw Error("nonperiodic DG coefficients");
      } else if (speed < 0 && bc.kind != ScalarBoundary::Kind::dirichlet)
        throw Error("scalar DG requires Dirichlet data on inflow: " + f.boundary);
      double inverse_h = f.area / std::min(mesh.cells[l].volume, mesh.cells[r].volume);
      int order = std::max(orders[l], orders[r]);
      double penalty = (order + 1) * (order + 1) * inverse_h;
      bool natural = !other && (bc.kind == ScalarBoundary::Kind::neumann ||
                                (bc.kind == ScalarBoundary::Kind::robin && bc.robin_beta > 0));
      double alpha = bc.kind == ScalarBoundary::Kind::robin ? bc.robin_alpha : 0;
      double beta = bc.kind == ScalarBoundary::Kind::robin ? bc.robin_beta : 1;
      double factor = other ? .5 : 1.;
      Vector load(a.size());
      auto side = [&](Index c, const auto &test, double sign) {
        double h = f.area / mesh.cells[c].volume;
        rates[c] += .5 * w / mesh.cells[c].volume * (std::abs(speed) + 6 * k * (nodal ? penalty : h * 4));
        for (Index i = 0; i < test.size(); ++i) {
          double phi = sign * test[i].value, dn = dot(test[i].derivative, normal);
          auto couple = [&](Index d, const auto &trial, double direction) {
            for (Index j = 0; j < trial.size(); ++j) {
              auto [u, grad] = trial[j];
              double term = direction * speed > 0 ? -speed * phi * u : 0;
              if (natural)
                term -= k * alpha / beta * phi * u;
              else
                term +=
                    k * (factor * phi * dot(grad, normal) + (factor * dn - penalty * phi) * direction * u);
              if (term != 0)
                rows[offset(c) + i][offset(d) + j] += w * term;
            }
          };
          couple(l, a, 1);
          if (other)
            couple(r, b, -1);
          else {
            double rhs = natural
                             ? phi / beta
                             : (penalty * phi - dn) / (bc.kind == ScalarBoundary::Kind::robin ? alpha : 1.);
            load[i] = w * (k * rhs - std::min(speed, 0.) * phi);
          }
        }
      };
      side(l, a, 1);
      if (other)
        side(r, b, -1);
      else if (speed < 0 || k > 0)
        loads_.push_back({l, bc, x, std::move(load)});
    }
  }
  for (Index c = 0; c < rates.size(); ++c)
    maximum_rate_ = std::max(maximum_rate_, rates[c] * orders[c] * orders[c]);
  weak_.n = size();
  weak_.offsets.push_back(0);
  for (auto &row : rows) {
    for (auto [j, v] : row) {
      weak_.columns.push_back(j);
      weak_.entries.push_back(v);
    }
    weak_.offsets.push_back(weak_.entries.size());
  }
  weak_.validate();
}
void ScalarAdvectionDg::solve_mass(std::span<double> u) const {
  for (Index c = 0; c < factors_.size(); ++c)
    mass_solve(factors_[c], u.subspan(offset(c), modes(c)));
}
Vector ScalarAdvectionDg::project(const std::function<double(Vec3)> &initial) const {
  check_mesh();
  if (!initial)
    throw Error("missing scalar DG initial condition");
  Vector state(size());
  for (Index c = 0; c < mesh_.cells.size(); ++c)
    visit_quadrature(mesh_, c, GaussQuadrature{510}, !layout_ ? 5 : 2 * layout_->element(c).order() + 3,
                     [&](const IntegrationPoint &q) {
                       auto shapes = basis(c, q.reference, q.position);
                       double value = q.weight * initial(q.position);
                       for (Index i = 0; i < shapes.size(); ++i)
                         state[offset(c) + i] += value * shapes[i].value;
                     });
  solve_mass(state);
  return state;
}
Vector ScalarAdvectionDg::means(std::span<const double> state) const {
  check_mesh();
  if (state.size() != size())
    throw Error("scalar DG state size mismatch");
  Vector result(mesh_.cells.size());
  for (Index c = 0; c < result.size(); ++c)
    result[c] =
        inner(state.subspan(offset(c), modes(c)), std::span(mean_weights_).subspan(offset(c), modes(c)));
  return result;
}
double ScalarAdvectionDg::stable_step(std::span<const double> state, double cfl) const {
  check_mesh();
  if (state.size() != size() || !(cfl > 0) || !std::isfinite(cfl) || !(maximum_rate_ > 0))
    throw Error("invalid scalar DG time step inputs");
  return cfl / (3 * maximum_rate_);
}
void ScalarAdvectionDg::residual(std::span<const double> state, double time, std::span<double> out) const {
  check_mesh();
  if (out.size() != size())
    throw Error("scalar DG output size mismatch");
  Vector rate(size());
  weak_.apply(state, rate);
  for (const auto &load : loads_) {
    double v = boundary_value(load.boundary, load.position, time);
    if (!std::isfinite(v))
      throw Error("nonfinite DG boundary value");
    for (Index i = 0; i < load.weights.size(); ++i)
      rate[offset(load.cell) + i] += v * load.weights[i];
  }
  solve_mass(rate);
  std::ranges::copy(rate, out.begin());
}
void ScalarAdvectionDg::limit(std::span<double> state) const {
  auto mean = means(state), lower = mean, upper = mean;
  for (auto [a, b] : neighbors_) {
    lower[a] = std::min(lower[a], mean[b]);
    upper[a] = std::max(upper[a], mean[b]);
    lower[b] = std::min(lower[b], mean[a]);
    upper[b] = std::max(upper[b], mean[a]);
  }
  for (Index c = 0; c < mean.size(); ++c) {
    double bound = std::min(upper[c] - mean[c], mean[c] - lower[c]), excursion = 0;
    auto u = state.subspan(offset(c), modes(c));
    if (!layout_) {
      for (double slope : u.subspan(1))
        excursion += std::abs(slope);
      if (excursion > bound)
        for (double &slope : u.subspan(1))
          slope *= bound / excursion;
    } else {
      for (double v : u)
        excursion = std::max(excursion, std::abs(v - mean[c]));
      if (excursion > bound)
        for (double &v : u)
          v = mean[c] + (v - mean[c]) * bound / excursion;
    }
  }
}

void ScalarAdvectionDg::limited_ssp_rk3(Vector &state, double &time, double step) const {
  if (!(step > 0) || !std::isfinite(step))
    throw Error("invalid limited DG step");
  Vector stage = state, rate(size());
  limit(stage);
  const Vector initial = stage;
  auto advance = [&](double fraction, double stage_time) {
    residual(stage, stage_time, rate);
    for (Index entry = 0; entry < size(); ++entry)
      stage[entry] = (1 - fraction) * initial[entry] + fraction * (stage[entry] + step * rate[entry]);
    limit(stage);
  };
  advance(1, time);
  advance(0.25, time + step);
  advance(2.0 / 3, time + 0.5 * step);
  state.swap(stage);
  time += step;
}
namespace {
Vector interpolate(const NodalLayout &layout, Index c, const std::vector<ShapeFunction> &basis,
                   std::span<const double> u, Index width) {
  Vector v(width);
  auto start = layout.index(c);
  for (Index i = 0; i < basis.size(); ++i)
    for (Index j = 0; j < width; ++j)
      v[j] += basis[i].value * u[(start + i) * width + j];
  return v;
}
void invert_mass(const NodalLayout &layout, Index cell, Vector &rhs, Index m) {
  auto &e = layout.element(cell);
  auto n = e.size();
  Vector matrix(n * n), v(n);
  e.integrate(2 * e.order() + 4, [&](const IntegrationPoint &q) {
    auto a = e.shapes(q.reference);
    for (Index i = 0; i < n; ++i)
      for (Index j = 0; j < n; ++j)
        matrix[i * n + j] += q.weight * a[i].value * a[j].value;
  });
  factor_mass(matrix, n);
  auto start = layout.index(cell);
  for (Index k = 0; k < m; ++k) {
    for (Index j = 0; j < n; ++j)
      v[j] = rhs[(start + j) * m + k];
    mass_solve(matrix, v);
    for (Index j = 0; j < n; ++j)
      rhs[(start + j) * m + k] = v[j];
  }
}
Vec3 grid_velocity(const Mesh &mesh, Index c, Vec3 r) {
  auto &cell = mesh.cells[c];
  auto shapes =
      cell.quadratic() ? quadratic_simplex_shapes(cell.type, r) : evaluate_shape_functions(cell.type, r);
  Vec3 w{};
  for (Index i = 0; i < shapes.size(); ++i)
    w = w + shapes[i].value * mesh.points[cell.vertices[i]].velocity;
  return w;
}
} // namespace
void advance_ale_dg(Checkpoint &cp, const Physics &physics, const NumericalFlux &flux,
                    std::span<const Vec3> target, double dt, DgExterior exterior) {
  auto &mesh = cp.mesh;
  mesh.validate();
  if (mesh.available_ghost_layers)
    throw Error("ALE DG requires a complete mesh");
  Mesh moving = mesh;
  moving.rebuild_geometry();
  for (Index c = 0; c < mesh.cells.size(); ++c)
    if (mesh.cells[c].center != moving.cells[c].center || mesh.cells[c].volume != moving.cells[c].volume)
      throw Error("stale ALE cell geometry");
  for (Index i = 0; i < mesh.faces.size(); ++i) {
    auto &a = mesh.faces[i], &b = moving.faces[i];
    if (a.periodic_partner || a.center != b.center || a.normal != b.normal || a.area != b.area)
      throw Error("periodic or stale ALE face geometry");
  }
  auto layout = NodalLayout::restore(mesh, cp.fields);
  auto d = mesh.dimension;
  auto m = physics.variables(d);
  auto valid = [](double x) { return std::isfinite(x); };
  if (!m || !(dt > 0 && valid(cp.time + dt)) || target.size() != mesh.points.size() ||
      cp.state.size() != layout.size() * m || !std::ranges::all_of(cp.state, valid))
    throw Error("invalid ALE state");
  auto old = cp.fields.all().find("previous_coordinates");
  if (cp.steps) {
    if (old == cp.fields.all().end() || cp.previous_state.size() != cp.state.size() ||
        !std::ranges::all_of(cp.previous_state, valid) || !(cp.previous_dt > 0 && valid(cp.previous_dt)))
      throw Error("missing ALE history");
    auto &x = *old->second;
    if (x.location() != Location::vertex || x.entities() != target.size() || x.components() != 3)
      throw Error("invalid ALE coordinates");
    for (Index i = 0; i < target.size(); ++i)
      for (Index k = 0; k < 3; ++k) {
        auto &p = mesh.points[i];
        if (!(std::abs(p.current[k] - x.value(i, k) - cp.previous_dt * p.velocity[k]) <
              1e-11 * (1 + std::abs(p.current[k]))))
          throw Error("inconsistent ALE history");
      }
  } else if (old != cp.fields.all().end() || !cp.previous_state.empty() || cp.previous_dt != 0)
    throw Error("unexpected ALE history");
  auto history = std::make_unique<Field<>>("previous_coordinates", Location::vertex, FieldRole::auxiliary,
                                           target.size(), 3);
  for (Index i = 0; i < target.size(); ++i) {
    auto x = mesh.points[i].current;
    if (!valid(norm(target[i])) || (d == 2 && target[i][2] != x[2]))
      throw Error("invalid trajectory");
    moving.points[i].velocity = (target[i] - x) / dt;
    for (Index k = 0; k < 3; ++k)
      history->value(i, k) = x[k];
  }
  auto move = [&](double t) {
    for (Index i = 0; i < target.size(); ++i)
      moving.points[i].current = (1 - t) * mesh.points[i].current + t * target[i];
    moving.rebuild_geometry();
    moving.validate();
  };
  Vector rhs(cp.state.size());
  for (Index c = 0; c < mesh.cells.size(); ++c) {
    auto &e = layout.element(c);
    e.integrate(2 * e.order() + 4, [&](auto q) {
      auto a = e.shapes(q.reference);
      auto u = interpolate(layout, c, a, cp.state, m);
      for (Index i = 0; i < a.size(); ++i)
        for (Index k = 0; k < m; ++k)
          rhs[layout.index(c, i) * m + k] += q.weight * a[i].value * u[k];
    });
  }
  // Integrate d(Mu)/dt with the same space-time metric in volume and face terms.
  for (auto [t, wt] : GaussQuadrature::line(3)) {
    move(t);
    auto grid = NodalLayout::restore(moving, cp.fields);
    for (Index c = 0; c < moving.cells.size(); ++c) {
      auto &e = grid.element(c);
      e.integrate(2 * e.order() + 4, [&](auto q) {
        auto a = e.shapes(q.reference);
        auto u = interpolate(grid, c, a, cp.state, m);
        if (!physics.admissible(u, d))
          throw Error("inadmissible DG state");
        auto w = grid_velocity(moving, c, q.reference);
        Vector source(m), f(m);
        physics.source(u, q.position, cp.time + t * dt, d, source);
        std::vector<Vec3> physical(m);
        for (Index j = 0; j < static_cast<Index>(d); ++j) {
          Vec3 n{};
          n[j] = 1;
          physics.flux(u, n, d, f);
          for (Index k = 0; k < m; ++k)
            physical[k][j] = f[k] - w[j] * u[k];
        }
        for (Index i = 0; i < a.size(); ++i)
          for (Index k = 0; k < m; ++k)
            rhs[grid.index(c, i) * m + k] +=
                dt * wt * q.weight * (a[i].value * source[k] + dot(a[i].derivative, physical[k]));
      });
    }
    for (auto &face : moving.faces) {
      Index l = face.owner, r = face.neighbor.value_or(l);
      int degree = 2 * std::max(grid.element(l).order(), grid.element(r).order()) + 4;
      auto left = grid.element(l).face_points(face, degree);
      auto right = grid.element(r).face_points(face, degree);
      for (Index j = 0; j < left.size(); ++j) {
        auto q = left[j];
        auto a = grid.element(l).shapes(q.reference), b = grid.element(r).shapes(right.at(j).reference);
        auto u = interpolate(grid, l, a, cp.state, m);
        auto v = face.neighbor ? interpolate(grid, r, b, cp.state, m)
                 : exterior    ? exterior(face, q.position, q.normal, cp.time + t * dt, u)
                               : u;
        auto w = grid_velocity(moving, l, q.reference);
        if (v.size() != m || norm(q.position - right[j].position) > 1e-10 ||
            norm(w - grid_velocity(moving, r, right[j].reference)) > 1e-10)
          throw Error("invalid ALE trace");
        auto f = flux.evaluate(physics, u, v, q.normal, d, dot(w, q.normal));
        if (f.size() != m)
          throw Error("invalid ALE flux");
        auto scatter = [&](Index c, const auto &test, double sign) {
          for (Index i = 0; i < test.size(); ++i)
            for (Index k = 0; k < m; ++k)
              rhs[grid.index(c, i) * m + k] += sign * dt * wt * q.weight * test[i].value * f[k];
        };
        scatter(l, a, -1);
        if (face.neighbor)
          scatter(r, b, 1);
      }
    }
  }
  move(1);
  auto end = NodalLayout::restore(moving, cp.fields);
  for (Index c = 0; c < moving.cells.size(); ++c)
    invert_mass(end, c, rhs, m);
  for (Index i = 0; i < rhs.size(); i += m)
    if (!physics.admissible(std::span(rhs).subspan(i, m), d))
      throw Error("invalid DG update");
  if (cp.steps)
    *old->second = std::move(*history);
  else
    cp.fields.add(std::move(history));
  cp.mesh = std::move(moving);
  cp.previous_state = std::move(cp.state);
  cp.state = std::move(rhs);
  cp.previous_dt = dt;
  cp.time += dt;
  ++cp.steps;
}
// Projection between coincident domains. Search and factorization are scoped
// to the transaction. A constant correction restores the exact global moment
// when target quadrature cuts a source discontinuity.
void migrate_nodal(Checkpoint &cp, Mesh target, std::span<const int> orders) {
  auto &source = cp.mesh;
  source.validate();
  target.validate();
  auto from = NodalLayout::restore(source, cp.fields);
  NodalLayout to(target, orders);
  if (cp.amr || source.dimension != target.dimension || source.available_ghost_layers ||
      target.available_ghost_layers || !from.size() || !to.size() || cp.state.empty() ||
      cp.state.size() % from.size() ||
      (!cp.previous_state.empty() && cp.previous_state.size() != cp.state.size()))
    throw Error("incompatible nodal migration");
  auto locate = [&](Vec3 x) {
    for (Index c = 0; c < source.cells.size(); ++c) {
      Vec3 r{.25, .25, source.dimension == 3 ? .25 : 0};
      for (int it = 0; it < 16; ++it) {
        Vec3 dx = x - map_cell_coordinate(source, c, r, CoordinateFrame::current);
        if (norm(dx) < 1e-11) {
          auto weights = evaluate_shape_functions(source.cells[c].type, r);
          if (std::ranges::all_of(weights, [](auto a) { return a.value >= -1e-10; }))
            return std::pair{c, r};
          break;
        }
        auto inv = inverse(cell_jacobian(source, c, r, CoordinateFrame::current));
        for (Index k = 0; k < static_cast<Index>(source.dimension); ++k)
          r[k] += dot(inv[k], dx);
        if (norm(r) > 4)
          break;
      }
    }
    throw Error("uncovered remesh point");
  };
  struct Sample {
    Index donor;
    double weight;
    std::vector<ShapeFunction> a, b;
  };
  std::vector<std::vector<Sample>> samples(target.cells.size());
  Vector weights(from.size());
  double volume = 0, new_volume = 0;
  int degree = 0;
  for (Index c = 0; c < source.cells.size(); ++c) {
    auto &e = from.element(c);
    degree = std::max(degree, e.order());
    e.integrate(2 * e.order() + 4, [&](auto q) {
      auto a = e.shapes(q.reference);
      volume += q.weight;
      for (Index i = 0; i < a.size(); ++i)
        weights[from.index(c, i)] += q.weight * a[i].value;
    });
  }
  for (Index c = 0; c < target.cells.size(); ++c) {
    auto &e = to.element(c);
    e.integrate(2 * std::max(degree, e.order()) + 4, [&](auto q) {
      auto [donor, r] = locate(q.position);
      samples[c].push_back({donor, q.weight, e.shapes(q.reference), from.element(donor).shapes(r)});
      new_volume += q.weight;
    });
  }
  if (std::abs(volume - new_volume) > 1e-10 * volume)
    throw Error("inconsistent remesh volume");
  auto project = [&](std::span<const double> x, Index m) {
    Vector y(to.size() * m), balance(m);
    for (Index i = 0; i < x.size(); ++i)
      balance[i % m] += x[i] * weights[i / m];
    for (Index c = 0; c < samples.size(); ++c) {
      for (auto &q : samples[c]) {
        auto u = interpolate(from, q.donor, q.b, x, m);
        for (Index k = 0; k < m; ++k) {
          balance[k] -= q.weight * u[k];
          for (Index i = 0; i < q.a.size(); ++i)
            y[to.index(c, i) * m + k] += q.weight * q.a[i].value * u[k];
        }
      }
      invert_mass(to, c, y, m);
    }
    for (Index i = 0; i < y.size(); ++i) {
      y[i] += balance[i % m] / new_volume;
      if (!std::isfinite(y[i]))
        throw Error("invalid projected field");
    }
    return y;
  };
  FieldRegistry fields;
  fields.add(std::make_unique<Field<>>(to.order_field()));
  for (auto &[name, f] : cp.fields.all()) {
    if (name == "solution_order")
      continue;
    if (f->location() != Location::element_node || f->entities() != from.size())
      throw Error("unsupported migration field: " + name);
    Index m = f->components();
    auto result = to.field(name, f->role(), m, f->time_levels(), f->layout());
    for (Index l = 0; l < f->time_levels(); ++l) {
      Vector x(m * from.size());
      for (Index i = 0; i < x.size(); ++i)
        x[i] = f->value(i / m, i % m, l);
      auto y = project(x, m);
      for (Index i = 0; i < y.size(); ++i)
        result.value(i / m, i % m, l) = y[i];
    }
    fields.add(std::make_unique<Field<>>(std::move(result)));
  }
  auto m = cp.state.size() / from.size();
  auto state = project(cp.state, m);
  auto previous = cp.previous_state.empty() ? Vector{} : project(cp.previous_state, m);
  cp.state = std::move(state);
  cp.previous_state = std::move(previous);
  cp.fields = std::move(fields);
  cp.mesh = std::move(target);
}
} // namespace flotelle
