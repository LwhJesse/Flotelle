// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/coupling.h>
#include <flotelle/fem.h>
#include <flotelle/fvm.h>

namespace flotelle {
struct PlanarFsiOptions {
  std::string fluid_boundary, solid_boundary;
  double relaxation = 0.8, tolerance = 1e-11;
  Index max_iterations = 50;
  std::map<std::string, BoundaryCondition> exterior;
};
CouplingResult advance_planar_fsi(Mesh &fluid, const Euler &gas, Vector &fluid_state,
                                  const ElasticityFem &solid, const DofMap &supports, Vector &solid_state,
                                  double &time, double dt, const PlanarFsiOptions &options);
CouplingResult advance_deforming_fsi(Mesh &fluid, const Euler &gas, Vector &fluid_state,
                                     const ElasticityFem &solid, const DofMap &supports, Vector &solid_state,
                                     double &time, double dt, const PlanarFsiOptions &options);
} // namespace flotelle
