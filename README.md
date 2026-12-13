<!-- SPDX-License-Identifier: MIT -->
# Flotelle

[![CI](https://github.com/LwhJesse/Flotelle/actions/workflows/ci.yml/badge.svg)](https://github.com/LwhJesse/Flotelle/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Flotelle is a compact C++20 research framework for continuum-mechanics solvers. It provides a physics-independent core for meshes, fields, degrees of freedom, operators, nonlinear and linear solution, time integration, coupling, runtime services, and restart data, with numerical algorithms exposed through typed extension contracts.

The project is intentionally small. CI enforces a 40,000-source-line budget so that the solver remains readable, auditable, and practical for numerical-method development.

> **Project status**
>
> Flotelle is early-stage research software. It contains working and tested CFD, transport, solid-mechanics, coupling, parallel, restart, and adjoint components, but it is not a validated production replacement for established engineering CFD/FSI packages. See [Implementation Status](docs/status.md) for the exact scope and current limitations.

## Design

Flotelle is built around a stable core and replaceable numerical algorithms. Built-in implementations and external shared-library plugins use the same contracts and registries. The generic runner does not select algorithms through a central physics or solver switch; composition is driven by typed factories, configuration schemas, state-layout contracts, and capability checks.

```mermaid
flowchart TB
    Client["CLI / library client"] --> Runner["Generic runner"]
    Runner --> Catalog["ModuleCatalog<br/>configuration · factories · capability checks"]

    Builtins["Built-in modules"] --> Catalog
    Plugins["External shared-library plugins"] --> Catalog

    Catalog --> Case["SimulationCase"]
    Catalog --> Physics["Physics · EOS · boundary operators"]
    Catalog --> Space["Flux · reconstruction · limiter · discretization"]
    Catalog --> Solve["Time · nonlinear · linear · preconditioner"]
    Catalog --> Multi["Transfer · coupling · mesh motion · I/O · backend"]

    Case --> Core
    Physics --> Core
    Space --> Core
    Solve --> Core
    Multi --> Core

    Core["Stable core<br/>Mesh · Geometry · Field · DOF · Operators · Runtime · Checkpoint"]
```

The architectural boundary is deliberate:

- **Core data and execution semantics are stable.** Mesh, field, DOF, operator, runtime, and checkpoint abstractions are not plugin-defined.
- **Numerical algorithms are replaceable.** Physics models, fluxes, reconstructions, spatial discretizations, time steppers, nonlinear and linear solvers, preconditioners, transfer operators, coupling algorithms, mesh motion, I/O formats, and execution backends can be registered independently.
- **Composition is capability-aware.** Modules declare requirements such as matrix-free versus assembled operation, SPD assumptions, history, stage callbacks, moving meshes, viscosity, distributed execution, and device support.
- **External plugins are first-class.** Installed headers and CMake package files support out-of-tree plugins; the loader checks plugin API and C++ SDK ABI compatibility before registration.
- **Architecture is regression-tested.** CI checks include boundaries to prevent concrete algorithms from leaking back into the generic runner and core registration layer.

See [Architecture and Extension Model](docs/architecture.md) for details.

## Implemented capabilities

The table below is a high-level summary. The detailed, test-backed matrix is maintained in [docs/status.md](docs/status.md).

| Area | Current capabilities |
| --- | --- |
| Mesh and geometry | 2D/3D Cartesian meshes, Gmsh 2.x linear meshes, explicit face topology, polyhedra, periodic pairing, ALE mesh motion, Cartesian AMR, remeshing, overset support, MPI partition/ghost infrastructure, curved P2 triangle/tetrahedron geometry kernels |
| Fields and DOFs | Arbitrary components and locations, multiple time levels, AoS/SoA storage, derived-field caching, constrained and mixed DOFs, distributed assembly, quadrature fields |
| Fluid physics | Compressible Euler, laminar Navier–Stokes, ideal-gas and van der Waals EOS paths, Sutherland viscosity, characteristic/far-field and wall boundary operators |
| Solid mechanics | Linear elasticity, compressible Neo-Hookean, isotropic-hardening J2 plasticity, Maxwell deviatoric relaxation, transactional quadrature history |
| Transport and reactions | Scalar advection/diffusion, multi-species transport, mass-action reaction networks |
| Spatial discretization | Cell-centered FVM, MUSCL, Cartesian WENO-Z/TENO, unstructured linear-candidate WENO/TENO, Roe/HLLC/Rusanov/AUSM+up, P1 scalar FEM, P1 scalar DG with SIP diffusion and stage limiting |
| Time and nonlinear solution | Euler, RK2, SSP-RK3, backward Euler, variable-step BDF2, DIRK/SDIRK2, local pseudo-time, dual-time stepping, multirate integration, Newton/JFNK, Picard |
| Linear algebra | CSR, CG/GMRES/FGMRES/BiCGStab, Jacobi/block Jacobi/ILU0/ASM/LU-SGS, geometric multigrid, smoothed-aggregation AMG, distributed CSR/CG/GMRES/AMG |
| Coupling | Conservative cell/interface transfer, partitioned FSI, planar nonmatching interface coupling, matching deforming-interface ALE coupling |
| Parallel and runtime | MPI partition/halo/reductions, OpenMP execution path, parallel VTU/restart infrastructure, aligned memory abstraction |
| Differentiation and adjoint | Forward dual numbers, reverse tape, Euler flux Jacobians, global residual directional/transpose products, GMRES discrete adjoint and objective gradients |
| I/O | ASCII VTU, binary checkpoints, optional portable HDF5 checkpoints, optional CGNS linear single-zone mesh I/O |
| Extensibility | Typed registries, configuration schemas, capability negotiation, shared-library loading with API/ABI checks, out-of-tree CMake plugin test |

## Requirements

- CMake 3.20 or newer
- A C++20 compiler
- Python 3 for the test suite and project checks

Optional dependencies are discovered only when their corresponding build option is enabled:

- MPI: `-DFLOTELLE_MPI=ON`
- OpenMP: `-DFLOTELLE_OPENMP=ON`
- HDF5: `-DFLOTELLE_HDF5=ON`
- CGNS: `-DFLOTELLE_CGNS=ON`

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python3 tools/check_lines.py
```

Sanitizer, MPI, and benchmark builds are separate configurations:

```sh
cmake -S . -B build-san -DFLOTELLE_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-san --parallel 2
ctest --test-dir build-san --output-on-failure

cmake -S . -B build-mpi -DFLOTELLE_MPI=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-mpi --parallel 2
ctest --test-dir build-mpi --output-on-failure

cmake -S . -B build-bench -DFLOTELLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --parallel 2
./build-bench/flotelle_benchmark
```

## Running cases

`flotelle_run` uses configuration files or `--key value` overrides. The runner loads plugins first, resolves the selected case and its module dependencies, merges their configuration schemas, validates compatibility, and then advances the case.

```sh
./build/flotelle_run --config examples/sod.case --output build/sod.vtu
./build/flotelle_run --config examples/vortex.case --output build/vortex.vtu
./build/flotelle_run --config examples/couette.case --output build/couette.vtu
./build/flotelle_run --config examples/shu_osher.case --reconstruction weno5 --output build/shu_weno.vtu
./build/flotelle_run --config examples/advection.case --discretization scalar_dg --output build/advection_dg.vtu
./build/flotelle_run --config examples/wedge.case --output build/wedge.vtu
./build/flotelle_run --config examples/airfoil.case --output build/airfoil.vtu
./build/flotelle_run --config examples/flat_plate.case --output build/flat_plate.vtu
```

The built-in cases are:

`advection`, `airfoil`, `couette`, `diffusion`, `flat_plate`, `freestream`, `shu_osher`, `sod`, `uniform`, `vortex`, and `wedge`.

Output is ASCII VTU and can be opened in ParaView.

### Reconstruction and flux selection

Compressible FVM currently registers six face-reconstruction choices:

- `first_order`
- `muscl`
- `weno5` — Cartesian five-point WENO-Z
- `teno5` — Cartesian five-point TENO
- `weno` — unstructured linear-candidate WENO
- `teno` — unstructured linear-candidate TENO

`weno5` and `teno5` require uniform axis-aligned Cartesian stencils and fall back when a full stencil is unavailable. The unstructured `weno` and `teno` paths use weighted least-squares linear candidates over local neighborhoods; they are not fifth-order schemes.

Available compressible numerical fluxes include Rusanov, Roe, HLLC, and AUSM+up. MUSCL supports `minmod`, `barth_jespersen`, `venkatakrishnan`, or no limiter. Registered shock-sensor and positivity modules can be selected independently.

### Time integration

A physical time step may be supplied with `--dt` or estimated from `--cfl` when the spatial operator provides `StableTimeStep`.

- `local_time` uses a local CFL step and does not advance physical time.
- `backward_euler`, `bdf2`, and `sdirk2` can use registered Newton/JFNK or Picard nonlinear solvers.
- Newton can select a registered linear solver and preconditioner.
- BDF2 owns its startup and history requirements; restart restores the previous state and previous time step.
- SSP-RK3 invokes the generic stage callback, allowing DG stage limiting without runner-side type checks.

### Restart

```sh
./build/flotelle_run --config examples/sod.case \
  --steps 4 --checkpoint build/sod.chk --output build/first.vtu

./build/flotelle_run --config examples/sod.case \
  --restart build/sod.chk --steps 4 --output build/continued.vtu
```

`.chk` is Flotelle's native binary checkpoint format. With `-DFLOTELLE_HDF5=ON`, `.h5` and `.hdf5` use the portable HDF5 checkpoint path. Current restart limitations are documented in [docs/status.md](docs/status.md).

## External plugins

Flotelle installs a CMake package and public headers. An out-of-tree plugin can use:

```cmake
find_package(Flotelle CONFIG REQUIRED)
target_link_libraries(my_plugin PRIVATE Flotelle::flotelle)
```

The runtime entry point is a versioned C-linkage descriptor, while registered module objects use the C++ SDK. Plugins should therefore be built against the same Flotelle SDK with a compatible compiler, standard library, and ABI configuration. The host validates the plugin API version and SDK ABI fingerprint before registration.

A complete independent plugin integration test is provided in `tests/out_of_tree_plugin`:

```sh
cmake --install build --prefix /tmp/flotelle-sdk
cmake -S tests/out_of_tree_plugin -B /tmp/flotelle-plugin \
  -DCMAKE_PREFIX_PATH=/tmp/flotelle-sdk
cmake --build /tmp/flotelle-plugin --parallel 2

run=/tmp/flotelle-sdk/bin/flotelle_run
plugin=/tmp/flotelle-plugin/libflotelle_external_plugin.so

"$run" --plugin "$plugin" --case external_decay \
  --integrator external_rk2 --stage_fraction 0.75 \
  --dt 0.1 --steps 2 --checkpoint /tmp/decay.chk --output /tmp/first.vtu
```

The integration test verifies independent installation/build, dynamic loading, custom cases and algorithms, restart continuity, and rejection of incompatible API/SDK descriptors.

## Project layout

| Path | Purpose |
| --- | --- |
| `include/flotelle/` | Public core, numerical interfaces, registries, plugin SDK, and solver APIs |
| `src/` | Built-in implementations and generic runner |
| `examples/` | Reproducible case configurations |
| `tests/` | Unit, integration, architecture, restart, MPI, and plugin tests |
| `docs/` | Architecture and implementation status |
| `benchmarks/` | Focused residual-evaluation benchmark |
| `tools/` | Repository checks, including the source-line budget |
| `cmake/` | Installed CMake package configuration |

## Development policy

New numerical modules are expected to preserve the architecture boundary, include tests, and add numerical verification appropriate to the method. New physics should include an analytical or manufactured solution and a conservation check where applicable; new numerical schemes should include a convergence or method-specific verification test.

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Flotelle is licensed under the [MIT License](LICENSE).
