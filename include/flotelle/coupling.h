// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/field.h>
#include <flotelle/interfaces.h>
#include <limits>

namespace flotelle {
struct Zone {
  std::string name;
  Mesh mesh;
  FieldRegistry fields;
  std::shared_ptr<Physics> physics;
  std::shared_ptr<SpatialOperator> discretization;
};
class NearestCellTransfer final : public FieldTransfer {
public:
  NearestCellTransfer(const Mesh &source, const Mesh &target) : source_(source), target_(target) {}
  void apply(const Field<double> &input, Field<double> &output) const override {
    if (input.location() != Location::cell || output.location() != Location::cell ||
        input.components() != output.components() || input.entities() != source_.cells.size() ||
        output.entities() != target_.cells.size())
      throw Error("incompatible transfer fields");
    for (Index target = 0; target < target_.cells.size(); ++target) {
      Index best = 0;
      double distance = std::numeric_limits<double>::infinity();
      for (Index source = 0; source < source_.cells.size(); ++source) {
        double d = norm(target_.cells[target].center - source_.cells[source].center);
        if (d < distance) {
          distance = d;
          best = source;
        }
      }
      for (Index q = 0; q < input.components(); ++q)
        output.value(target, q) = input.value(best, q);
    }
    output.touch();
  }

private:
  const Mesh &source_;
  const Mesh &target_;
};
// Volume-overlap projection for axis-aligned quadrilateral/hexahedral meshes.
class ConservativeCartesianTransfer final : public FieldTransfer {
public:
  ConservativeCartesianTransfer(const Mesh &source, const Mesh &target);
  void apply(const Field<double> &input, Field<double> &output) const override;

private:
  const Mesh &source_;
  const Mesh &target_;
  MeshRevision::Token source_revision_ = source_.geometry_token(), target_revision_ = target_.geometry_token();
};
class ConservativeCellTransfer final : public FieldTransfer {
public:
  ConservativeCellTransfer(const Mesh &source, const Mesh &target);
  void apply(const Field<> &input, Field<> &output) const override;

private:
  MeshRevision::Token source_revision_, target_revision_;
  Index source_count_;
  std::vector<std::vector<std::pair<Index, double>>> weights_;
};

class ConservativeInterfaceTransfer final : public FieldTransfer {
public:
  ConservativeInterfaceTransfer(const Mesh &source, std::string source_boundary, const Mesh &target,
                                std::string target_boundary);
  void apply(const Field<double> &input, Field<double> &output) const override;

private:
  const Mesh &source_, &target_;
  MeshRevision::Token source_revision_ = source_.geometry_token(), target_revision_ = target_.geometry_token();
  std::vector<std::pair<Index, std::vector<std::pair<Index, double>>>> overlaps_;
};
struct CouplingExchange {
  virtual ~CouplingExchange() = default;
  virtual double transfer(Zone &source, Zone &target) = 0; // Returns interface residual.
};
struct CouplingResult {
  Index iterations = 0;
  double residual = 0;
  bool converged = false;
};
inline CouplingResult partitioned_coupling(Zone &a, Zone &b, CouplingExchange &exchange_ab,
                                           CouplingExchange &exchange_ba, double tolerance,
                                           Index max_iterations) {
  if (tolerance <= 0 || max_iterations == 0)
    throw Error("invalid coupling control");
  double last_residual = std::numeric_limits<double>::infinity();
  for (Index k = 0; k < max_iterations; ++k) {
    double ra = exchange_ab.transfer(a, b), rb = exchange_ba.transfer(b, a),
           r = std::max(std::abs(ra), std::abs(rb));
    if (!std::isfinite(r))
      throw Error("nonfinite coupling residual");
    last_residual = r;
    if (r <= tolerance)
      return {k + 1, r, true};
  }
  return {max_iterations, last_residual, false};
}
// Rows map solid nodal motion to the fluid. Their transpose maps integrated
// fluid traction to solid nodal loads, preserving discrete virtual work.
class InterfaceMap {
  MeshRevision::Token solid_, fluid_;
  std::map<Index, std::vector<std::pair<Index, double>>> rows_;

public:
  InterfaceMap(const Mesh &solid, std::string source, const Mesh &fluid, std::string target,
               bool reference = false);
  const auto &rows() const {
    solid_.check();
    fluid_.check();
    return rows_;
  }
  Vec3 motion(Index node, const std::function<Vec3(Index)> &value) const;
  void load(Index node, Vec3 force, std::span<double> loads, Index dimension) const;
};
class FsiCoupler {
public:
  using DomainSolve =
      std::function<void(const Field<double> &interface_input, Field<double> &interface_output)>;
  FsiCoupler(const Mesh &fluid, std::string fluid_boundary, const Mesh &solid, std::string solid_boundary);
  CouplingResult iterate(Field<double> &fluid_displacement, Field<double> &fluid_traction,
                         Field<double> &solid_displacement, Field<double> &solid_traction,
                         const DomainSolve &solve_fluid, const DomainSolve &solve_solid, double relaxation,
                         double tolerance, Index max_iterations) const;
  void transfer_velocity(const Field<double> &solid_velocity, Field<double> &fluid_velocity) const;

private:
  const Mesh &fluid_;
  std::string fluid_boundary_;
  ConservativeInterfaceTransfer fluid_to_solid_, solid_to_fluid_;
};

} // namespace flotelle
