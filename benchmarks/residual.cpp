// SPDX-License-Identifier: MIT
#include <flotelle/diagnostics.h>
#include <flotelle/fvm.h>

#include <flotelle/parallel.h>
#include <iostream>
int main(int argc, char **) {
  using namespace flotelle;
  Mesh mesh = Mesh::cartesian(200, 200);
  Euler physics;
  FvmOptions options;
  options.reconstruction = Reconstruction::muscl;
  options.flux = FluxKind::hllc;
#ifdef _OPENMP
  if (argc > 1)
    options.backend = std::make_shared<OpenMpBackend>();
#endif
  EulerFvm op(mesh, physics, options);
  Vector state(op.size()), residual(op.size());
  auto constant = physics.conservative(1, {0.2, 0.1, 0}, 1, 2);
  for (Index c = 0; c < mesh.cells.size(); ++c)
    std::copy(constant.begin(), constant.end(), state.begin() + static_cast<std::ptrdiff_t>(c * 4));
  Stopwatch timer;
  for (int iteration = 0; iteration < 20; ++iteration)
    op.residual(state, 0, residual);
  std::cout << "cells=" << mesh.cells.size() << " residuals=20 elapsed_seconds=" << timer.seconds() << '\n';
}
