// SPDX-License-Identifier: MIT
#include <algorithm>
#include <flotelle/face_flux.h>
#include <flotelle/physics.h>
#include <limits>

namespace flotelle {
std::unique_ptr<NumericalFlux> make_numerical_flux(FluxKind kind) {
  struct Flux final : EulerNumericalFlux {
    FluxKind method;
    explicit Flux(FluxKind selected) : method(selected) {}
    Vector evaluate(const Euler &physics, std::span<const double> left, std::span<const double> right,
                    Vec3 normal, int dimension, double mesh_speed) const override {
      return numerical_flux(physics, method, left, right, normal, dimension, mesh_speed);
    }
  };
  return std::make_unique<Flux>(kind);
}
static double specific_energy(std::span<const double> state) {
  auto momentum = state.subspan(1, state.size() - 2);
  return (state.back() - 0.5 * inner(momentum, momentum) / state.front()) / state.front();
}
double Euler::pressure(std::span<const double> u, int d) const {
  if (!ideal())
    return eos().pressure(u[0], specific_energy(u));
  double kinetic = 0;
  for (int i = 0; i < d; ++i)
    kinetic += u[static_cast<Index>(i + 1)] * u[static_cast<Index>(i + 1)];
  return (gas.gamma - 1) * (u[static_cast<Index>(d + 1)] - 0.5 * kinetic / u[0]);
}
double Euler::temperature(std::span<const double> u, int d) const {
  if (!ideal())
    return eos().temperature(u[0], specific_energy(u));
  return pressure(u, d) / (u[0] * gas.gas_constant);
}
double Euler::sound_speed(std::span<const double> u, int d) const {
  if (!ideal())
    return eos().sound_speed(u[0], specific_energy(u));
  return std::sqrt(gas.gamma * pressure(u, d) / u[0]);
}
Vector Euler::conservative(double rho, Vec3 velocity, double p, int d) const {
  if (rho <= 0 || p <= 0)
    throw Error("nonphysical primitive state");
  Vector u(static_cast<Index>(d + 2));
  u[0] = rho;
  double v2 = 0;
  for (int i = 0; i < d; ++i) {
    u[static_cast<Index>(i + 1)] = rho * velocity[static_cast<Index>(i)];
    v2 += velocity[static_cast<Index>(i)] * velocity[static_cast<Index>(i)];
  }
  u.back() = (ideal() ? p / (gas.gamma - 1) : rho * eos().internal_energy(rho, p)) + 0.5 * rho * v2;
  if (!ideal() && !admissible(u, d))
    throw Error("nonphysical equation of state");
  return u;
}
void Euler::flux(std::span<const double> u, Vec3 n, int d, std::span<double> out) const {
  if (out.size() != u.size())
    throw Error("Euler flux output size mismatch");
  if (!ideal()) {
    double normal = 0, pressure_value = pressure(u, d);
    for (Index axis = 0; axis < static_cast<Index>(d); ++axis)
      normal += u[axis + 1] * n[axis] / u[0];
    for (Index component = 0; component < u.size(); ++component)
      out[component] = u[component] * normal;
    for (Index axis = 0; axis < static_cast<Index>(d); ++axis)
      out[axis + 1] += pressure_value * n[axis];
    out.back() += pressure_value * normal;
    return;
  }
  auto result = euler_flux_generic<double>(u, gas.gamma, n, d);
  std::copy(result.begin(), result.end(), out.begin());
}
double Euler::wave_speed(std::span<const double> u, Vec3 n, int d) const {
  double un = 0;
  for (int i = 0; i < d; ++i)
    un += u[static_cast<Index>(i + 1)] * n[static_cast<Index>(i)] / u[0];
  return std::abs(un) + sound_speed(u, d);
}
bool Euler::admissible(std::span<const double> u, int d) const {
  if (u.size() != variables(d) || !std::isfinite(u[0]) || u[0] <= 0)
    return false;
  for (double x : u)
    if (!std::isfinite(x))
      return false;
  try {
    double value = pressure(u, d);
    if (!(value > 0 && std::isfinite(value)))
      return false;
    if (ideal())
      return true;
    double speed = sound_speed(u, d), thermal = temperature(u, d);
    return speed > 0 && std::isfinite(speed) && thermal > 0 && std::isfinite(thermal);
  } catch (const Error &) {
    return false;
  }
}
static double velocity_normal(std::span<const double> u, Vec3 n, int d) {
  double v = 0;
  for (int i = 0; i < d; ++i)
    v += u[static_cast<Index>(i + 1)] * n[static_cast<Index>(i)] / u[0];
  return v;
}
static Vector hllc(const Euler &p, std::span<const double> l, std::span<const double> r, Vec3 n, int d,
                   double w, Vector fl, Vector fr) {
  double rl = l[0], rr = r[0], pl = p.pressure(l, d), pr = p.pressure(r, d);
  double ul = velocity_normal(l, n, d) - w, ur = velocity_normal(r, n, d) - w;
  double al = p.sound_speed(l, d), ar = p.sound_speed(r, d);
  double sl = std::min(ul - al, ur - ar), sr = std::max(ul + al, ur + ar);
  if (sl >= 0)
    return fl;
  if (sr <= 0)
    return fr;
  double den = rl * (sl - ul) - rr * (sr - ur);
  if (std::abs(den) < 1e-30)
    throw Error("HLLC degenerate wave speeds");
  double sm = (pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur)) / den;
  auto star = [&](std::span<const double> u, double rho, double pressure, double un, double speed) {
    Vector us(u.size());
    double factor = rho * (speed - un) / (speed - sm);
    us[0] = factor;
    for (int i = 0; i < d; ++i)
      us[static_cast<Index>(i + 1)] =
          factor * (u[static_cast<Index>(i + 1)] / rho + (sm - un) * n[static_cast<Index>(i)]);
    us[static_cast<Index>(d + 1)] =
        factor * (u[static_cast<Index>(d + 1)] / rho + (sm - un) * (sm + pressure / (rho * (speed - un))));
    return us;
  };
  if (sm >= 0) {
    auto us = star(l, rl, pl, ul, sl);
    for (Index i = 0; i < fl.size(); ++i)
      fl[i] += sl * (us[i] - l[i]);
    return fl;
  }
  auto us = star(r, rr, pr, ur, sr);
  for (Index i = 0; i < fr.size(); ++i)
    fr[i] += sr * (us[i] - r[i]);
  return fr;
}
static Vector roe(const Euler &p, std::span<const double> l, std::span<const double> r, Vec3 n, int d,
                  double w, Vector fl, Vector fr) {
  double rl = l[0], rr = r[0], pl = p.pressure(l, d), pr = p.pressure(r, d);
  double sq_l = std::sqrt(rl), sq_r = std::sqrt(rr), den = sq_l + sq_r, rho = sq_l * sq_r;
  Vec3 vel{}, dv{}, dut{};
  double v2 = 0, un = 0, dun = 0;
  for (int i = 0; i < d; ++i) {
    Index k = static_cast<Index>(i + 1);
    vel[static_cast<Index>(i)] = (l[k] / sq_l + r[k] / sq_r) / den;
    dv[static_cast<Index>(i)] = r[k] / rr - l[k] / rl;
    v2 += vel[static_cast<Index>(i)] * vel[static_cast<Index>(i)];
  }
  un = dot(vel, n) - w;
  dun = dot(dv, n);
  dut = dv - dun * n;
  double hl = (l[static_cast<Index>(d + 1)] + pl) / rl, hr = (r[static_cast<Index>(d + 1)] + pr) / rr;
  double h = (sq_l * hl + sq_r * hr) / den;
  double a2 = (p.gas.gamma - 1) * (h - 0.5 * v2);
  if (a2 <= 0)
    throw Error("nonphysical Roe average");
  double a = std::sqrt(a2);
  double dp = pr - pl, dr = rr - rl;
  double am = (dp - rho * a * dun) / (2 * a2), ap = (dp + rho * a * dun) / (2 * a2), a0 = dr - dp / a2;
  double lm = std::abs(un - a), lp = std::abs(un + a), l0 = std::abs(un);
  // Harten entropy fix around sonic points.
  auto fix = [a](double lambda) {
    double delta = 0.1 * a;
    return lambda < delta ? 0.5 * (lambda * lambda / delta + delta) : lambda;
  };
  lm = fix(lm);
  lp = fix(lp);
  l0 = fix(l0);
  Vector out(l.size());
  out[0] = 0.5 * (fl[0] + fr[0] - lm * am - l0 * a0 - lp * ap);
  for (int i = 0; i < d; ++i) {
    Index k = static_cast<Index>(i + 1);
    double diss = lm * am * (vel[static_cast<Index>(i)] - a * n[static_cast<Index>(i)]) +
                  l0 * (a0 * vel[static_cast<Index>(i)] + rho * dut[static_cast<Index>(i)]) +
                  lp * ap * (vel[static_cast<Index>(i)] + a * n[static_cast<Index>(i)]);
    out[k] = 0.5 * (fl[k] + fr[k] - diss);
  }
  double diss = lm * am * (h - a * un) + l0 * (a0 * 0.5 * v2 + rho * dot(vel, dut)) + lp * ap * (h + a * un);
  out[static_cast<Index>(d + 1)] =
      0.5 * (fl[static_cast<Index>(d + 1)] + fr[static_cast<Index>(d + 1)] - diss);
  return out;
}
static Vector ausm(const Euler &p, std::span<const double> l, std::span<const double> r, Vec3 n, int d,
                   double w) {
  double al = p.sound_speed(l, d), ar = p.sound_speed(r, d), a = 0.5 * (al + ar);
  double ul = velocity_normal(l, n, d) - w, ur = velocity_normal(r, n, d) - w, ml = ul / a, mr = ur / a;
  auto mplus = [](double m) {
    if (std::abs(m) >= 1)
      return 0.5 * (m + std::abs(m));
    double q = m + 1;
    return 0.25 * q * q + 0.125 * (m * m - 1) * (m * m - 1);
  };
  auto mminus = [](double m) {
    if (std::abs(m) >= 1)
      return 0.5 * (m - std::abs(m));
    double q = m - 1;
    return -0.25 * q * q - 0.125 * (m * m - 1) * (m * m - 1);
  };
  auto pplus = [](double m) {
    if (std::abs(m) >= 1)
      return 0.5 * (1 + std::copysign(1.0, m));
    double q = m + 1;
    return 0.25 * q * q * (2 - m) + 0.1875 * m * (m * m - 1) * (m * m - 1);
  };
  auto pminus = [](double m) {
    if (std::abs(m) >= 1)
      return 0.5 * (1 - std::copysign(1.0, m));
    double q = m - 1;
    return 0.25 * q * q * (2 + m) - 0.1875 * m * (m * m - 1) * (m * m - 1);
  };
  double mbar2 = 0.5 * (ml * ml + mr * mr), m0 = std::sqrt(std::min(1.0, std::max(mbar2, 1e-4))),
         fa = m0 * (2 - m0);
  double rho_bar = 0.5 * (l[0] + r[0]);
  double pressure_diffusion =
      -0.25 / fa * std::max(0.0, 1 - mbar2) * (p.pressure(r, d) - p.pressure(l, d)) / (rho_bar * a * a);
  double mass = a * (mplus(ml) * l[0] + mminus(mr) * r[0] + pressure_diffusion * rho_bar);
  double velocity_diffusion = -0.75 * pplus(ml) * pminus(mr) * (l[0] + r[0]) * fa * a * (ur - ul);
  double pressure = pplus(ml) * p.pressure(l, d) + pminus(mr) * p.pressure(r, d) + velocity_diffusion;
  auto up = mass >= 0 ? l : r;
  double rho = up[0];
  Vector f(up.size());
  f[0] = mass;
  for (int i = 0; i < d; ++i)
    f[static_cast<Index>(i + 1)] =
        mass * up[static_cast<Index>(i + 1)] / rho + pressure * n[static_cast<Index>(i)];
  f[static_cast<Index>(d + 1)] =
      mass * (up[static_cast<Index>(d + 1)] + p.pressure(up, d)) / rho + pressure * w;
  return f;
}
Vector numerical_flux(const Euler &p, FluxKind kind, std::span<const double> l, std::span<const double> r,
                      Vec3 n, int d, double w) {
  if (!p.ideal() && kind != FluxKind::rusanov && kind != FluxKind::hllc)
    throw Error("custom EOS requires Rusanov or HLLC");
  if (!p.admissible(l, d) || !p.admissible(r, d))
    throw Error("nonphysical flux state");
  Vector fl(l.size()), fr(r.size());
  p.flux(l, n, d, fl);
  p.flux(r, n, d, fr);
  for (Index i = 0; i < l.size(); ++i) {
    fl[i] -= w * l[i];
    fr[i] -= w * r[i];
  }
  if (kind == FluxKind::hllc)
    return hllc(p, l, r, n, d, w, fl, fr);
  if (kind == FluxKind::roe)
    return roe(p, l, r, n, d, w, fl, fr);
  if (kind == FluxKind::ausm_plus_up) {
    double pl = p.pressure(l, d), pr = p.pressure(r, d);
    if (std::max(pl, pr) > 2 * std::min(pl, pr))
      return hllc(p, l, r, n, d, w, fl, fr);
    return ausm(p, l, r, n, d, w);
  }
  double speed = std::max(p.wave_speed(l, n, d), p.wave_speed(r, n, d)) + std::abs(w);
  Vector f(l.size());
  for (Index i = 0; i < f.size(); ++i)
    f[i] = rusanov_component(fl[i], fr[i], speed, l[i], r[i]);
  return f;
}
} // namespace flotelle
