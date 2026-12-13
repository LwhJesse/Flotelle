// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/fvm.h>
#include <limits>

namespace flotelle {
EulerFvm::EulerFvm(const Mesh &mesh, const Euler &physics, FvmOptions options,
                   std::map<std::string, BoundaryCondition> boundaries,
                   std::map<std::string, std::shared_ptr<const BoundaryOperator>> boundary_operators)
    : mesh_(mesh), physics_(physics), options_(std::move(options)), boundaries_(std::move(boundaries)),
      boundary_operators_(std::move(boundary_operators)) {
  mesh_.validate();
  if (std::ranges::any_of(mesh_.cells, &Cell::quadratic)) throw Error("FVM requires linear geometry");
  if (!physics_.ideal()) {
    if (options_.viscous && !physics_.eos().thermal_derivatives())
      throw Error("viscous EOS lacks thermal derivatives");
    for (const auto &[patch, bc] : boundaries_)
      if ((bc.kind == BoundaryKind::characteristic || bc.kind == BoundaryKind::far_field) &&
          !physics_.eos().isentropic_inversion())
        throw Error("EOS lacks isentropic inversion on " + patch);
    if ((!options_.custom_flux && options_.flux != FluxKind::rusanov && options_.flux != FluxKind::hllc))
      throw Error("unsupported Euler EOS combination");
  }
  if (options_.viscous && !(viscosity_ = dynamic_cast<const ViscousPhysics *>(&physics_)))
    throw Error("viscous FVM requires viscous physics");
  if (!options_.custom_gradient) options_.custom_gradient = make_gradient(options_.gradient);
  if (!options_.custom_flux) options_.custom_flux = make_numerical_flux(options_.flux);
  if (!options_.gradient_limiter) options_.gradient_limiter = std::make_shared<GradientLimiter>(options_.limiter);
  if (!options_.custom_reconstruction)
    options_.custom_reconstruction = make_reconstruction(options_.reconstruction, {mesh, [this](const Face &face) {
      auto found = boundaries_.find(face.boundary);
      return found != boundaries_.end() && found->second.kind == BoundaryKind::periodic &&
             !boundary_operators_.contains(face.boundary);
    }});
  mesh_.require_ghost_layers(required_ghost_layers());
}
Vector EulerFvm::boundary_state(const Face &face, std::span<const double> inside,
                                std::span<const double> state, double time) const {
  if (auto custom = boundary_operators_.find(face.boundary); custom != boundary_operators_.end()) {
    if (!custom->second)
      throw Error("null boundary operator");
    Vector exterior(inside.size());
    custom->second->state(face, inside, time, exterior);
    if (!physics_.admissible(exterior, mesh_.dimension))
      throw Error("nonphysical custom boundary state");
    return exterior;
  }
  auto it = boundaries_.find(face.boundary);
  BoundaryCondition bc = it == boundaries_.end() ? BoundaryCondition{} : it->second;
  int d = mesh_.dimension;
  Index nv = variables();
  Vector out(inside.begin(), inside.end());
  if (bc.kind == BoundaryKind::periodic) {
    if (!face.periodic_partner)
      throw Error("periodic face is not mapped");
    const auto &partner = mesh_.faces.at(*face.periodic_partner);
    Index c = partner.owner;
    return Vector(state.begin() + static_cast<std::ptrdiff_t>(c * nv),
                  state.begin() + static_cast<std::ptrdiff_t>((c + 1) * nv));
  }
  if (bc.kind == BoundaryKind::robin)
    throw Error("Robin boundary requires a custom boundary operator");
  if (bc.kind == BoundaryKind::far_field || bc.kind == BoundaryKind::characteristic) {
    if (bc.state.size() != nv)
      throw Error("boundary state size mismatch");
    return characteristic_state(inside, bc.state, face.normal);
  }
  if (bc.kind == BoundaryKind::dirichlet || bc.kind == BoundaryKind::inlet) {
    if (bc.state.size() != nv)
      throw Error("boundary state size mismatch");
    return bc.state;
  }
  if (bc.kind == BoundaryKind::slip_wall || bc.kind == BoundaryKind::symmetry) {
    double mn = 0;
    for (int i = 0; i < d; ++i)
      mn += inside[static_cast<Index>(i + 1)] * face.normal[static_cast<Index>(i)];
    double speed = dot(bc.wall_velocity, face.normal);
    double impulse = 2 * (inside[0] * speed - mn);
    for (int i = 0; i < d; ++i)
      out[static_cast<Index>(i + 1)] += impulse * face.normal[static_cast<Index>(i)];
    out.back() += speed * impulse;
  }
  if (bc.kind == BoundaryKind::no_slip_wall || bc.kind == BoundaryKind::adiabatic_wall ||
      bc.kind == BoundaryKind::isothermal_wall) {
    for (int i = 0; i < d; ++i)
      out[static_cast<Index>(i + 1)] =
          2 * inside[0] * bc.wall_velocity[static_cast<Index>(i)] - inside[static_cast<Index>(i + 1)];
    double kinetic = 0, old_kinetic = 0;
    for (int i = 0; i < d; ++i) {
      Index k = static_cast<Index>(i + 1);
      kinetic += out[k] * out[k];
      old_kinetic += inside[k] * inside[k];
    }
    out[static_cast<Index>(d + 1)] =
        inside[static_cast<Index>(d + 1)] - 0.5 * old_kinetic / inside[0] + 0.5 * kinetic / out[0];
    if (bc.kind == BoundaryKind::isothermal_wall) {
      if (bc.temperature <= 0)
        throw Error("invalid wall temperature");
      double t = std::max(1e-8, 2 * bc.temperature - physics_.temperature(inside, d));
      out[static_cast<Index>(d + 1)] = out[0] * physics_.eos().energy_at_temperature(out[0], t) +
                                       0.5 * kinetic / out[0];
    }
  }
  if (bc.kind == BoundaryKind::pressure_outlet) {
    if (bc.pressure <= 0)
      throw Error("invalid outlet pressure");
    double kinetic = 0;
    for (int i = 0; i < d; ++i)
      kinetic += out[static_cast<Index>(i + 1)] * out[static_cast<Index>(i + 1)];
    out.back() = out[0] * physics_.eos().internal_energy(out[0], bc.pressure) + 0.5 * kinetic / out[0];
  }
  // Extrapolate, Neumann and outlet boundaries take the interior state.
  return out;
}
Vector EulerFvm::characteristic_state(std::span<const double> inside, std::span<const double> stream,
                                      Vec3 normal) const {
  int d = mesh_.dimension;
  auto normal_speed = [&](std::span<const double> u) {
    double value = 0;
    for (int i = 0; i < d; ++i)
      value += u[static_cast<Index>(i + 1)] * normal[static_cast<Index>(i)] / u[0];
    return value;
  };
  double speed_inside = normal_speed(inside), speed_stream = normal_speed(stream);
  double sound_inside = physics_.sound_speed(inside, d), sound_stream = physics_.sound_speed(stream, d);
  // The normal points out of the domain: supersonic flow leaves or enters undisturbed.
  if (speed_inside - sound_inside > 0)
    return Vector(inside.begin(), inside.end());
  if (speed_inside + sound_inside < 0)
    return Vector(stream.begin(), stream.end());
  if (!physics_.ideal()) {
    double pressure_inside = physics_.pressure(inside, d);
    double pressure_stream = physics_.pressure(stream, d);
    // Integrate d rho/dp = 1/c^2 and du/dp = +/-1/(rho c) on each isentrope.
    auto curve = [&](double rho, double p, double target) {
      auto slope = [&](double r, double pressure) {
        const auto &eos = physics_.eos();
        double c = eos.sound_speed(r, eos.internal_energy(r, pressure));
        if (!(r > 0 && c > 0 && std::isfinite(c)))
          throw Error("invalid isentropic branch");
        return Vec3{1 / (c * c), 1 / (r * c), 0};
      };
      Vec3 y{rho, 0, 0};
      double h = (target - p) / 32;
      for (int i = 0; i < 32; ++i) {
        auto a = slope(y[0], p);
        auto b = slope(y[0] + h * a[0] / 2, p + h / 2);
        auto c = slope(y[0] + h * b[0] / 2, p + h / 2);
        auto e = slope(y[0] + h * c[0], p + h);
        y = y + (h / 6) * (a + 2.0 * (b + c) + e);
        p += h;
      }
      y[2] = slope(y[0], target)[1];
      return y;
    };
    double pressure = (pressure_inside + pressure_stream) / 2;
    Vec3 a{}, b{};
    for (int iteration = 0;; ++iteration) {
      a = curve(inside[0], pressure_inside, pressure);
      b = curve(stream[0], pressure_stream, pressure);
      double jump = speed_inside - speed_stream - a[1] - b[1];
      if (std::abs(jump) < 1e-13 * (sound_inside + sound_stream))
        break;
      if (iteration == 30)
        throw Error("no regular characteristic pressure root");
      pressure = std::max(pressure / 2, pressure + jump / (a[2] + b[2]));
    }
    double velocity = speed_inside - a[1];
    bool leaving = velocity >= 0;
    auto donor = leaving ? inside : stream;
    double density = leaving ? a[0] : b[0];
    Vec3 boundary_velocity{};
    double donor_normal = leaving ? speed_inside : speed_stream;
    for (int i = 0; i < d; ++i)
      boundary_velocity[static_cast<Index>(i)] = donor[static_cast<Index>(i + 1)] / donor[0] +
                                                 (velocity - donor_normal) * normal[static_cast<Index>(i)];
    if (!(density > 0 && pressure > 0 && std::isfinite(density) && std::isfinite(pressure)))
      throw Error("nonphysical characteristic boundary state");
    return physics_.conservative(density, boundary_velocity, pressure, d);
  }
  double gamma = physics_.gas.gamma;
  // Subsonic flow: the outgoing Riemann invariant and entropy come from the side the
  // information originates in, the incoming invariant from the other side.
  bool leaving = speed_inside >= 0;
  double sign = leaving ? 1 : -1;
  double velocity = 0.5 * (speed_inside + speed_stream) + sign * (sound_inside - sound_stream) / (gamma - 1);
  double sound =
      0.5 * (sound_inside + sound_stream) + 0.25 * sign * (gamma - 1) * (speed_inside - speed_stream);
  if (!(sound > 0))
    throw Error("nonphysical characteristic boundary state");
  auto &entropy = leaving ? inside : stream;
  double entropy_sound = leaving ? sound_inside : sound_stream;
  double pressure = physics_.pressure(entropy, d) * std::pow(sound / entropy_sound, 2 * gamma / (gamma - 1));
  double carried = leaving ? speed_inside : speed_stream;
  Vec3 boundary_velocity{};
  for (int i = 0; i < d; ++i)
    boundary_velocity[static_cast<Index>(i)] = entropy[static_cast<Index>(i + 1)] / entropy[0] +
                                               (velocity - carried) * normal[static_cast<Index>(i)];
  return physics_.conservative(gamma * pressure / (sound * sound), boundary_velocity, pressure, d);
}
static Vec3 solve_gradient(std::array<std::array<double, 4>, 3> a, int d) {
  for (int k = 0; k < d; ++k) {
    int pivot = k;
    for (int i = k + 1; i < d; ++i)
      if (std::abs(a[static_cast<Index>(i)][static_cast<Index>(k)]) >
          std::abs(a[static_cast<Index>(pivot)][static_cast<Index>(k)]))
        pivot = i;
    if (std::abs(a[static_cast<Index>(pivot)][static_cast<Index>(k)]) < 1e-24)
      return {};
    std::swap(a[static_cast<Index>(k)], a[static_cast<Index>(pivot)]);
    double diag = a[static_cast<Index>(k)][static_cast<Index>(k)];
    for (int j = k; j <= d; ++j)
      a[static_cast<Index>(k)][static_cast<Index>(j)] /= diag;
    for (int i = 0; i < d; ++i)
      if (i != k) {
        double f = a[static_cast<Index>(i)][static_cast<Index>(k)];
        for (int j = k; j <= d; ++j)
          a[static_cast<Index>(i)][static_cast<Index>(j)] -=
              f * a[static_cast<Index>(k)][static_cast<Index>(j)];
      }
  }
  Vec3 g{};
  for (int i = 0; i < d; ++i)
    g[static_cast<Index>(i)] = a[static_cast<Index>(i)][static_cast<Index>(d)];
  return g;
}
namespace {
struct CellGradient final : GradientReconstruction {
  GradientKind kind;
  explicit CellGradient(GradientKind method) : kind(method) {}
  void compute(const Mesh &mesh_, std::span<const double> state, Index nv, const Exterior &exterior,
               std::span<Vec3> result) const override {
    if (state.size() != mesh_.cells.size() * nv || state.size() != result.size())
      throw Error("gradient size mismatch");
    int d = mesh_.dimension;
    for (Index c = 0; c < mesh_.cells.size(); ++c)
      for (Index q = 0; q < nv; ++q) {
        auto uc = state[c * nv + q];
        if (kind == GradientKind::green_gauss) {
          Vec3 sum{};
          for (Index fi : mesh_.cells[c].faces) {
            const auto &f = mesh_.faces[fi];
            double uf = uc;
            if (f.neighbor)
              uf = 0.5 * (uc + state[(f.owner == c ? *f.neighbor : f.owner) * nv + q]);
            else {
              auto ghost = exterior(f, state.subspan(c * nv, nv));
              uf = 0.5 * (uc + ghost[q]);
            }
            double sign = f.owner == c ? 1 : -1;
            sum = sum + sign * f.area * uf * f.normal;
          }
          result[c * nv + q] = sum / mesh_.cells[c].volume;
        } else {
          std::array<std::array<double, 4>, 3> a{};
          for (Index fi : mesh_.cells[c].faces) {
            const auto &f = mesh_.faces[fi];
            Vec3 delta{};
            double du = 0;
            if (f.neighbor) {
              Index other = f.owner == c ? *f.neighbor : f.owner;
              delta = mesh_.cells[other].center - mesh_.cells[c].center;
              du = state[other * nv + q] - uc;
            } else {
              delta = 2.0 * (f.center - mesh_.cells[c].center);
              auto ghost = exterior(f, state.subspan(c * nv, nv));
              du = ghost[q] - uc;
            }
            double w = 1 / std::max(1e-24, dot(delta, delta));
            for (int i = 0; i < d; ++i) {
              a[static_cast<Index>(i)][static_cast<Index>(d)] += w * delta[static_cast<Index>(i)] * du;
              for (int j = 0; j < d; ++j)
                a[static_cast<Index>(i)][static_cast<Index>(j)] +=
                    w * delta[static_cast<Index>(i)] * delta[static_cast<Index>(j)];
            }
          }
          result[c * nv + q] = solve_gradient(a, d);
        }
      }
  }
};
}
std::unique_ptr<GradientReconstruction> make_gradient(GradientKind method) {
  return std::make_unique<CellGradient>(method);
}
std::vector<Vec3> EulerFvm::gradients(std::span<const double> state, double time) const {
  std::vector<Vec3> result(state.size());
  options_.custom_gradient->compute(mesh_, state, variables(), [&](const Face &face, auto inside) {
    return boundary_state(face, inside, state, time);
  }, result);
  return result;
}
void GradientLimiter::apply(const Mesh &mesh_, std::span<const double> state, Index nv, std::span<Vec3> grads) const {
  if (state.size() != mesh_.cells.size() * nv || grads.size() != state.size()) throw Error("limiter size mismatch");
  if (kind_ == LimiterKind::none)
    return;
  for (Index c = 0; c < mesh_.cells.size(); ++c)
    for (Index q = 0; q < nv; ++q) {
      double center = state[c * nv + q], low = center, high = center;
      for (Index other : mesh_.neighbors[c]) {
        double u = state[other * nv + q];
        low = std::min(low, u);
        high = std::max(high, u);
      }
      double phi = 1;
      if (kind_ == LimiterKind::minmod) {
        for (Index other : mesh_.neighbors[c]) {
          Vec3 delta_position = mesh_.cells[other].center - mesh_.cells[c].center;
          double predicted = dot(grads[c * nv + q], delta_position);
          if (std::abs(predicted) > 1e-30)
            phi = std::min(phi, std::max(0.0, (state[other * nv + q] - center) / predicted));
        }
        grads[c * nv + q] = std::clamp(phi, 0.0, 1.0) * grads[c * nv + q];
        continue;
      }
      for (Index fi : mesh_.cells[c].faces) {
        Vec3 dr = mesh_.faces[fi].center - mesh_.cells[c].center;
        double delta = dot(grads[c * nv + q], dr);
        if (std::abs(delta) < 1e-30)
          continue;
        double bound = delta > 0 ? high - center : low - center;
        double ratio = std::max(0.0, bound / delta);
        if (kind_ == LimiterKind::venkatakrishnan) {
          double eps = 1e-8 * mesh_.cells[c].volume;
          phi = std::min(phi, (ratio * ratio + 2 * ratio + eps) / (ratio * ratio + ratio + 2 + eps));
        } else
          phi = std::min(phi, ratio);
      }
      grads[c * nv + q] = std::clamp(phi, 0.0, 1.0) * grads[c * nv + q];
    }
}
Vector EulerFvm::viscous_flux(const Face &face, std::span<const double> l, std::span<const double> r,
                              Vec3 distance, std::span<const Vec3> left_gradients,
                              std::span<const Vec3> right_gradients, std::span<const double> state,
                              const TransportFeedback &feedback) const {
  int d = mesh_.dimension;
  Index nv = variables();
  Vector out(nv, 0);
  double distance_squared = dot(distance, distance);
  if (distance_squared <= 0)
    throw Error("zero viscous face spacing");
  Vec3 vel{};
  std::array<Vec3, 3> velocity_gradient{};
  for (int i = 0; i < d; ++i) {
    Index k = static_cast<Index>(i + 1);
    vel[static_cast<Index>(i)] = 0.5 * (l[k] / l[0] + r[k] / r[0]);
    Vec3 average = 0.5 * (left_gradients[static_cast<Index>(i)] + right_gradients[static_cast<Index>(i)]);
    double jump = r[k] / r[0] - l[k] / l[0];
    velocity_gradient[static_cast<Index>(i)] =
        average + ((jump - dot(average, distance)) / distance_squared) * distance;
  }
  if (!face.neighbor) {
    auto boundary = boundaries_.find(face.boundary);
    if (boundary != boundaries_.end() && (boundary->second.kind == BoundaryKind::no_slip_wall ||
                                          boundary->second.kind == BoundaryKind::adiabatic_wall ||
                                          boundary->second.kind == BoundaryKind::isothermal_wall)) {
      Index owner = face.owner;
      double near_distance = dot(face.center - mesh_.cells[owner].center, face.normal);
      Index second = mesh_.cells.size();
      double best_alignment = std::numeric_limits<double>::infinity();
      double far_distance = 0;
      for (Index candidate : mesh_.neighbors[owner]) {
        Vec3 from_face = mesh_.cells[candidate].center - face.center;
        double projected = -dot(from_face, face.normal);
        if (projected <= near_distance * 1.01)
          continue;
        Vec3 tangential = from_face + projected * face.normal;
        double alignment = dot(tangential, tangential) / (projected * projected);
        if (alignment < best_alignment) {
          best_alignment = alignment;
          second = candidate;
          far_distance = projected;
        }
      }
      if (second != mesh_.cells.size() && near_distance > 0) {
        double wall_distance = far_distance - near_distance;
        for (int i = 0; i < d; ++i) {
          Index component = static_cast<Index>(i);
          double u0 = l[component + 1] / l[0];
          double u1 = state[second * nv + component + 1] / state[second * nv];
          double wall = boundary->second.wall_velocity[component];
          double normal_gradient = -(far_distance * (u0 - wall) / (near_distance * wall_distance) -
                                     near_distance * (u1 - wall) / (far_distance * wall_distance));
          auto &gradient = velocity_gradient[component];
          gradient = gradient + (normal_gradient - dot(gradient, face.normal)) * face.normal;
        }
      }
    }
  }
  double t1 = physics_.temperature(l, d), t2 = physics_.temperature(r, d), t = 0.5 * (t1 + t2);
  auto cp = [&](auto u) {
    const auto &eos = physics_.eos();
    return eos.thermal(u[0], eos.internal_energy(u[0], physics_.pressure(u, d))).cp;
  };
  Vec3 temperature_average =
      0.5 * (left_gradients[static_cast<Index>(d)] + right_gradients[static_cast<Index>(d)]);
  Vec3 temperature_gradient =
      temperature_average + ((t2 - t1 - dot(temperature_average, distance)) / distance_squared) * distance;
  TransportFace trace{face, l, r, t, (cp(l) + cp(r)) / 2,
                      {velocity_gradient.data(), Index(d)}, temperature_gradient};
  auto base = viscosity_->coefficients(trace);
  auto [mu, k] = feedback ? feedback(trace, base) : base;
  if (!(mu >= 0 && k >= 0 && std::isfinite(mu) && std::isfinite(k)))
    throw Error("invalid effective transport coefficients");
  double div = 0;
  for (int i = 0; i < d; ++i)
    div += velocity_gradient[static_cast<Index>(i)][static_cast<Index>(i)];
  Vec3 traction{};
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      double tau = mu * (velocity_gradient[static_cast<Index>(i)][static_cast<Index>(j)] +
                         velocity_gradient[static_cast<Index>(j)][static_cast<Index>(i)] -
                         (i == j ? 2.0 * div / 3.0 : 0));
      traction[static_cast<Index>(i)] += tau * face.normal[static_cast<Index>(j)];
    }
    out[static_cast<Index>(i + 1)] = traction[static_cast<Index>(i)];
  }
  out[static_cast<Index>(d + 1)] = dot(traction, vel) + k * dot(temperature_gradient, face.normal);
  return out;
}
void EulerFvm::residual(std::span<const double> state, double time, std::span<double> out) const {
  evaluate(state, time, out, {}, false);
}
void EulerFvm::conservative_rate(std::span<const double> state, double time, std::span<double> integrated_rate,
                                 std::span<Vec3> momentum_flux, double interval) const {
  if (!(interval >= 0 && std::isfinite(interval))) throw Error("invalid ALE interval");
  if (momentum_flux.size() != mesh_.faces.size())
    throw Error("FVM momentum flux size mismatch");
  evaluate(state, time, integrated_rate, momentum_flux, true, interval);
}
void EulerFvm::evaluate(std::span<const double> state, double time, std::span<double> out,
                        std::span<Vec3> momentum_flux, bool integrated, double interval,
                        const TransportFeedback &feedback) const {
  if (state.size() != size() || out.size() != size())
    throw Error("FVM state size mismatch");
  Index nv = variables();
  int d = mesh_.dimension;
  std::fill(out.begin(), out.end(), 0);
  Vector volume_rate(mesh_.cells.size(), 0);
  std::vector<Vec3> grad;
  std::vector<Vec3> viscous_grad;
  const auto &trace = *options_.custom_reconstruction;
  if (trace.needs_limited_gradients() || options_.viscous) {
    grad = gradients(state, time);
    if (options_.viscous)
      viscous_grad = viscous_gradients(state, grad);
    if (trace.needs_limited_gradients())
      options_.gradient_limiter->apply(mesh_, state, nv, grad);
  }
  Vector blending;
  if (options_.shock_sensor) {
    blending.resize(mesh_.cells.size());
    for (Index cell = 0; cell < blending.size(); ++cell) {
      double weight = options_.shock_sensor->indicator(mesh_, state, nv, cell);
      if (!(weight >= 0 && weight <= 1)) throw Error("shock sensor weight outside [0,1]");
      blending[cell] = weight;
    }
  }
  auto face_state = [&](Index cell, const Face &face) {
    auto average = state.subspan(cell * nv, nv);
    auto value = trace.reconstruct(mesh_, state, nv, cell, face, time, grad);
    if (value.size() != nv)
      throw Error("custom reconstruction size mismatch");
    if (!blending.empty())
      for (Index component = 0; component < nv; ++component)
        value[component] = std::lerp(value[component], average[component], blending[cell]);
    if (options_.positivity_preserver)
      options_.positivity_preserver->enforce(average, value);
    if (!physics_.admissible(value, d)) {
      if (!trace.fallback_on_nonphysical() || !physics_.admissible(average, d))
        throw Error("nonphysical reconstructed state");
      value.assign(average.begin(), average.end());
    }
    return value;
  };
  auto compute_face = [&](Index face_index, std::span<double> values) {
    const auto &f = mesh_.faces[face_index];
    Index o = f.owner;
    std::span<const double> uc = {state.data() + o * nv, nv};
    Vector l = face_state(o, f);
    Vector r;
    std::span<const double> viscous_right;
    Vec3 distance{};
    auto adjacent = f.neighbor;
    const Face *opposite = &f;
    if (!adjacent && !boundary_operators_.contains(f.boundary)) {
      auto boundary = boundaries_.find(f.boundary);
      if (boundary != boundaries_.end() && boundary->second.kind == BoundaryKind::periodic) {
        if (!f.periodic_partner)
          throw Error("periodic face is not mapped");
        opposite = &mesh_.faces.at(*f.periodic_partner);
        adjacent = opposite->owner;
      }
    }
    if (adjacent) {
      r = face_state(*adjacent, *opposite);
      distance = mesh_.cells[*adjacent].center - mesh_.cells[o].center + (f.center - opposite->center);
      viscous_right = state.subspan(*adjacent * nv, nv);
    } else {
      auto interior = trace.use_reconstructed_boundary_state()
                          ? std::span<const double>(l) : uc;
      r = boundary_state(f, interior, state, time);
      distance = 2.0 * (f.center - mesh_.cells[o].center);
      viscous_right = r;
    }
    values[nv] = mesh_flux(mesh_, f, interval);
    double w = values[nv] / f.area;
    Vector flux = options_.custom_flux->evaluate(physics_, l, r, f.normal, d, w);
    if (flux.size() != nv)
      throw Error("custom numerical flux size mismatch");
    if (options_.viscous) {
      std::span<const Vec3> left_gradient = {viscous_grad.data() + o * static_cast<Index>(d + 1),
                                             static_cast<Index>(d + 1)};
      std::span<const Vec3> right_gradient =
          adjacent ? std::span<const Vec3>{viscous_grad.data() + *adjacent * static_cast<Index>(d + 1),
                                           static_cast<Index>(d + 1)}
                   : left_gradient;
      Vector visc = viscous_flux(f, uc, viscous_right, distance, left_gradient, right_gradient, state, feedback);
      for (Index q = 0; q < nv; ++q)
        flux[q] -= visc[q];
    }
    if (integrated)
      momentum_flux[face_index] = {flux[1], flux[2], d == 3 ? flux[3] : 0};
    for (Index component = 0; component < nv; ++component)
      values[component] = flux[component] * f.area;
  };
  auto accumulate = [&](Index face_index, std::span<const double> values) {
    const auto &f = mesh_.faces[face_index];
    Index o = f.owner;
    volume_rate[o] += values[nv];
    if (f.neighbor)
      volume_rate[*f.neighbor] -= values[nv];
    for (Index q = 0; q < nv; ++q) {
      double transfer = values[q];
      out[o * nv + q] -= transfer;
      if (f.neighbor)
        out[*f.neighbor * nv + q] += transfer;
    }
  };
  Vector transfers;
  if (options_.backend) {
    transfers.resize(mesh_.faces.size() * (nv + 1));
    auto face_data = [&](Index index) { return std::span(transfers).subspan(index * (nv + 1), nv + 1); };
    options_.backend->for_each(mesh_.faces.size(), [&](Index index) { compute_face(index, face_data(index)); });

  } else {
    Vector values(nv + 1);
    for (Index index = 0; index < mesh_.faces.size(); ++index) {
      compute_face(index, values);
      accumulate(index, values);
    }
  }
  auto finish = [&](Index c) {
    if (options_.backend) {
      for (Index index : mesh_.cells[c].faces) {
        const double sign = mesh_.faces[index].owner == c ? 1 : -1;
        auto values = transfers.data() + index * (nv + 1);
        volume_rate[c] += sign * values[nv];
        for (Index q = 0; q < nv; ++q)
          out[c * nv + q] -= sign * values[q];
      }
    }
    Vector source(nv);
    physics_.source({state.data() + c * nv, nv}, mesh_.cells[c].center, time, d, source);
    double volume = mesh_.cells[c].volume;
    for (Index q = 0; q < nv; ++q) {
      double &rate = out[c * nv + q];
      if (integrated)
        rate += volume * source[q];
      else
        rate = (rate - state[c * nv + q] * volume_rate[c]) / volume + source[q];
    }
  };
  if (options_.backend)
    options_.backend->for_each(mesh_.cells.size(), finish);
  else
    for (Index cell = 0; cell < mesh_.cells.size(); ++cell)
      finish(cell);
}
std::vector<Vec3> EulerFvm::viscous_gradients(std::span<const double> state,
                                              const std::vector<Vec3> &gradients) const {
  Index nv = variables();
  int d = mesh_.dimension;
  std::vector<Vec3> result(mesh_.cells.size() * static_cast<Index>(d + 1));
  for (Index c = 0; c < mesh_.cells.size(); ++c) {
    double density = state[c * nv];
    Vec3 grad_density = gradients[c * nv], grad_pressure = gradients[c * nv + static_cast<Index>(d + 1)];
    double speed_squared = 0;
    for (int i = 0; i < d; ++i) {
      Index q = static_cast<Index>(i + 1);
      double velocity = state[c * nv + q] / density;
      speed_squared += velocity * velocity;
      grad_pressure = grad_pressure - velocity * gradients[c * nv + q];
      result[c * static_cast<Index>(d + 1) + static_cast<Index>(i)] =
          (gradients[c * nv + q] - velocity * grad_density) / density;
    }
    if (!physics_.ideal()) {
      double e = state[(c + 1) * nv - 1] / density - 0.5 * speed_squared;
      auto properties = physics_.eos().thermal(density, e);
      auto grad_e = (grad_pressure + (0.5 * speed_squared - e) * grad_density) / density;
      result[c * Index(d + 1) + Index(d)] =
          properties.temperature_density * grad_density + properties.temperature_energy * grad_e;
      continue;
    }
    grad_pressure = (physics_.gas.gamma - 1) * (grad_pressure + 0.5 * speed_squared * grad_density);
    double pressure = physics_.pressure({state.data() + c * nv, nv}, d);
    result[c * static_cast<Index>(d + 1) + static_cast<Index>(d)] =
        (grad_pressure - (pressure / density) * grad_density) / (density * physics_.gas.gas_constant);
  }
  return result;
}
std::pair<Vec3, Vec3> EulerFvm::load_with_transport(std::span<const double> state, double time,
    const std::string &boundary, Vec3 origin, const TransportFeedback &feedback) const {
  if (!options_.viscous)
    throw Error("viscous load requires a viscous discretization");
  if (state.size() != size())
    throw Error("viscous load state size mismatch");
  Index nv = variables();
  int d = mesh_.dimension;
  auto gradients = viscous_gradients(state, this->gradients(state, time));
  Vec3 force{}, moment{};
  for (const auto &f : mesh_.faces) {
    if (f.neighbor || f.boundary != boundary)
      continue;
    Index o = f.owner;
    std::span<const double> inside = {state.data() + o * nv, nv};
    Vector exterior = boundary_state(f, inside, state, time);
    std::span<const Vec3> side = {gradients.data() + o * static_cast<Index>(d + 1),
                                  static_cast<Index>(d + 1)};
    Vector viscous =
        viscous_flux(f, inside, exterior, 2.0 * (f.center - mesh_.cells[o].center), side, side, state, feedback);
    // The residual adds the viscous flux to the fluid, so the wall feels its opposite.
    Vec3 traction{};
    for (int i = 0; i < d; ++i)
      traction[static_cast<Index>(i)] = -viscous[static_cast<Index>(i + 1)] * f.area;
    force = force + traction;
    moment = moment + cross(f.center - origin, traction);
  }
  return {force, moment};
}
Vector EulerFvm::local_steps(std::span<const double> state, double cfl) const {
  if (cfl <= 0 || state.size() != size())
    throw Error("invalid local CFL state");
  Index nv = variables();
  Vector dt(mesh_.cells.size());
  for (Index c = 0; c < mesh_.cells.size(); ++c) {
    double sum = 0;
    std::span<const double> u = {state.data() + c * nv, nv};
    for (Index fi : mesh_.cells[c].faces) {
      const auto &f = mesh_.faces[fi];
      sum += f.area * physics_.wave_speed(u, f.normal, mesh_.dimension);
    }
    dt[c] = cfl * mesh_.cells[c].volume / sum;
  }
  return dt;
}
void EulerFvm::local_update(std::span<double> state, std::span<const double> residual, double cfl) const {
  if (state.size() != size() || residual.size() != size())
    throw Error("local update size mismatch");
  auto dt = local_steps(state, cfl);
  Index nv = variables();
  for (Index c = 0; c < dt.size(); ++c)
    for (Index q = 0; q < nv; ++q)
      state[c * nv + q] += dt[c] * residual[c * nv + q];
}
double EulerFvm::stable_step(std::span<const double> state, double cfl) const {
  auto dt = local_steps(state, cfl);
  return *std::min_element(dt.begin(), dt.end());
}
SteadyInfo solve_steady(const EulerFvm &op, Vector &state, double cfl, double tolerance,
                        Index max_iterations) {
  if (tolerance <= 0 || max_iterations == 0 || state.size() != op.size())
    throw Error("invalid steady solve options");
  Vector residual(state.size());
  op.residual(state, 0, residual);
  double initial = std::max(1.0, magnitude(residual));
  for (Index step = 0; step < max_iterations; ++step) {
    double error = magnitude(residual);
    if (error <= tolerance * initial)
      return {step, error, true};
    auto dt = op.local_steps(state, cfl);
    Index nv = op.variables();
    for (Index c = 0; c < dt.size(); ++c)
      for (Index q = 0; q < nv; ++q)
        state[c * nv + q] += dt[c] * residual[c * nv + q];
    op.residual(state, 0, residual);
  }
  return {max_iterations, magnitude(residual), false};
}
} // namespace flotelle
