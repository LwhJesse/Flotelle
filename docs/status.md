<!-- SPDX-License-Identifier: MIT -->
# Implementation Status — 2026-12-13

This document records the verified implementation scope of the current development baseline. “Implemented and tested” means that the corresponding path exists in the codebase and has targeted unit, integration, convergence, conservation, restart, or regression coverage. It does not imply production-level validation for arbitrary meshes, Reynolds numbers, materials, or coupled configurations.

Additional verified items include material acceleration, constant-coefficient transport, Couette wall pressure and viscous force/moment, linear and nonlinear iteration monitoring, module compatibility checks, and ASM/geometric-multigrid factories. Wall loads use the force exerted by the fluid on the wall as the positive sign convention; pressure acts along the fluid outward normal. The CLI rejects unknown options, and finite-value checks distinguish NaN from infinity.

| Area | Implemented and tested | Partial / current limitations | Not implemented |
| --- | --- | --- | --- |
| Mesh / Geometry | 2D/3D Cartesian meshes; Gmsh 2.x linear elements, quadratic simplices and named boundaries, with registered simplex read/write; explicit face-topology polyhedra; point/edge/face/cell adjacency; geometric measures; reference/current cell mappings and Jacobians; periodic-face pairing; Laplacian mesh motion and mesh velocity; MPI local mesh and ghosts; quadtree/octree local AMR; non-uniform Cartesian remeshing; two-grid overset; recursive-bisection partitioning and weighted MPI load balancing; curved P2 triangle/tetrahedron mapping, integration, and local diffusion matrices; revision-tracked cell geometry metrics with a shared wall-distance service carried through initial partitioning and repartitioning | Curved simplex geometry supports scalar FEM and restart, Euler FVM uses linear geometry with center-fan swept fluxes on warped faces; AMR uses static Cartesian roots and migrates cell fields; cell-overlap remeshing needs coincident convex planar-faced cells, nodal remeshing uses projection on coincident domains; overset uses Cartesian tensor grids with optional global correction; initial partitioning uses a global mesh, subsequent migrations support cell fields; distributed moving-mesh regeneration of derived geometry metrics is not automatic | — |
| Field / DOF | Arbitrary component counts; six location tags including element-local nodes; multiple time levels; AoS/SoA storage; views/slices; recursive derived-field cache; restorable field serialization; quadratic least-squares gradient/Hessian; numbering/fixed-value/master-slave mappings; mixed block maps; constraint elimination/recovery; distributed cell DOF/halo maps; distributed mixed-field CSR/RHS assembly with rank-local fixed and equality constraints; quadrature-field binding and per-cell integration; contiguous and arbitrary-ID assembly without a global numbering table | Distributed recovery requires explicit natural ghost IDs. Stale quadrature, overset, transfer and halo data are rejected on access | — |
| Kinematics / Materials | Small/finite strain and strain rate; ideal gas; van der Waals gas; injectable Euler EOS; Sutherland transport; Newtonian fluid; linear elasticity; compressible Neo-Hookean; isotropic-hardening J2 plasticity; Maxwell deviatoric relaxation; trial/commit/rollback quadrature history; J2/Maxwell history restart and conservative cross-mesh projection; per-cell multi-material assignment | Generic EOS support covers Rusanov/HLLC, pressure outlet, isothermal wall when temperature inversion is available, and nonlinear isentropic characteristics and viscous fluxes for EOS with thermal derivatives; Maxwell assumes constant strain over a step; direct restart requires the same quadrature layout; cross-mesh history projection preserves only cell averages | — |
| Physics / Operators | Composable residuals; block residuals across fields; physics-independent multi-field stepping; Euler; laminar Navier–Stokes; scalar advection/diffusion; mass-conserving mass-action reaction network and multi-species advection/diffusion coupling; 2D plane-strain and 3D linear-elastic FEM static systems; free-dynamics residuals and quadrature stress; Neo-Hookean/J2/Maxwell quasistatic and backward-Euler dynamic FEM; constraint elimination and failure rollback | Reactions are not coupled to heat release or compressible flow; surface traction is piecewise constant and distributed uniformly to face vertices; only Neo-Hookean uses finite deformation; nonlinear dynamics use lumped mass, stationary supports, and first-order time integration | Multiphase and MHD physics |
| Spatial discretization | Cell-centered FVM; first-order/MUSCL; uniform Cartesian five-point WENO-Z/TENO; unstructured linear-candidate WENO/TENO with periodic translation stencils and automatic rebuild after geometry changes; Green–Gauss and least-squares gradients; Rusanov/Roe/HLLC/AUSM+up; injectable gradient, reconstruction, flux and positivity modules; three limiter families; 2D/3D P1 scalar advection-diffusion DG with mean-preserving vertex limiter and Robin diffusion boundary; P1/P2 triangular/tetrahedral scalar FEM diffusion; oriented arbitrary-order simplex, tensor and prism elements with independent solution and geometry order, third-order L2 convergence for P2 Poisson, linear reference basis functions; centroid integration and configurable Gauss rules for six reference-cell families; scalar/NS viscous non-orthogonal correction; quadratic wall-normal gradient | Moving nodal DG with linear trajectories, endpoint mass solves and restart, conservative nodal remeshing with global correction. Stationary DG supports Cartesian modal P1 and nodal simplex, tensor and prism cells with spatially variable coefficients; quadrature accuracy is defined on the reference element; incomplete reconstruction stencils fall back to first order | — |
| Boundary / Interface | Dirichlet; extrapolation/zero gradient; periodic; slip/no-slip/adiabatic/isothermal walls; inlet; pressure outlet; characteristic far field; external boundary operators; scalar Dirichlet/Neumann/Robin; conservative projection for convex polygons/polyhedra and coplanar convex interfaces; partitioned FSI fixed-point iteration; 2D/3D Euler–linear-elasticity two-way coupling; node-wise deforming-interface ALE coupling | Polygon projection assumes planar faces. Deforming FSI uses a reference affine map with work-conjugate nodal loads and optional open boundaries | — |
| Time / Nonlinear | Euler; RK2; SSP-RK3 with stage callbacks; backward Euler; variable-step BDF2; operator-driven local pseudo-time; dual-time BE/BDF2 pseudo-iterations; configurable DIRK/SDIRK2; independent multirate scheduling; strongly coupled multirate waveform relaxation with rollback; registered BE/BDF2/SDIRK2 can inject Newton/JFNK or Picard; Newton can select a linear solver and preconditioner | Generic cases commit one physical step at a time and retain one previous state; multirate accepts trajectory and relaxation strategies and transactional steppers. Regional residuals and callbacks must be pure | — |
| Linear / Multigrid | CSR; CG/GMRES/FGMRES/BiCGStab; matrix-free Richardson preconditioning for serial JFNK; Jacobi/block Jacobi/ILU0/ASM; user-provided V-cycle hierarchy; Cartesian geometric Galerkin coarsening; smoothed-aggregation AMG on shuffled 2D/3D Poisson problems; distributed CSR/vector/CG/restarted GMRES; process-local Jacobi/block Jacobi/ILU0/LU-SGS; distributed aggregation AMG; frozen-wave-speed Euler physics preconditioner | Serial AMG supports node-major blocks and a tested nonsymmetric coupled problem with positive diagonal; distributed scalar AMG aggregates across ranks and replicates at most 128 terminal rows for inversion; the Euler preconditioner uses frozen exterior states and supports nonideal flux blocks | — |
| Parallel / Memory | MPI partitioned mesh; configurable ghost depth; AoS/SoA field exchange; halo and reductions; serial/parallel residual agreement for 2D/3D first-order, MUSCL, WENO-Z, and TENO Euler FVM; parallel VTU and partition-based restart; distributed CSR/CG/GMRES; OpenMP two-thread `for_each`, compressible face-flux evaluation, and cell-source evaluation; aligned buffers | Configured CUDA FVM with explicit-dt resident RK2 and one state upload/download per step, stationary linear periodic ideal-gas Rusanov first order and unlimited centered MUSCL, resident matrix-free FGMRES and spectral Jacobi, synchronous staged MPI halos; partition_mesh can infer ghost depth from the operator and local FVM checks it at construction; OpenMP must be explicitly enabled; parallel cell gather uses fixed incident-face order | Additional device operators and direct-device MPI |
| Configuration / Plugins | Eleven built-in cases and external cases share one runner; selected-module schemas are merged and capabilities/state layouts are checked; namespaced required and provided tags, typed extension registries, constitutive laws, transport, turbulent transport corrections, transported auxiliary blocks, gradients, reactions, adaptation, overset connections, six face reconstructions, EOS models, fluxes, limiters/stage limiters, sensors, positivity modules, boundaries, discretizations, solvers, field/interface transfers, partitioned coupling, mesh motion, formats, and execution backends are registrable; plugin version handshake; transactional registration rollback; shared runtime with process-resident plugin code and tested exception/RTTI/callback lifetimes; installed SDK supports independent out-of-tree build and restart tests; catalog-based serial and partition archive selection, native/HDF5 runner restart identity checks | Built-in compressible cases use CompressiblePhysics and a matching cell layout; scalar cases require a projection interface; CLI does not automatically partition cases for MPI; plugins require a rebuild for SDK revision 19 | — |
| AD / Adjoint | Forward dual numbers; reverse tape; local Euler physical-flux Jacobian; parameterized global residual directional derivatives and transpose products; GMRES discrete adjoint and objective gradient | Exact tape covers ideal-gas first-order Rusanov. Numerical derivatives extend to viscous and limited MUSCL, MPI, ALE and transient replay | — |
| I/O / Tests | ASCII VTU including polyhedra, vertex/cell multi-fields, and other-location FieldData; binary restart containing mesh/history/registered fields; fixed-width portable HDF5 checkpoint format; optional CGNS linear unstructured single-zone mesh read/write; parallel VTU/restart; CFL/conservation/probe/mesh-quality/memory diagnostics; GCC/Clang/ASan/UBSan/MPI tests; linear advection; 2D/3D diffusion and NS manufactured-solution convergence; Poiseuille/Couette; Sod conservation; isentropic-vortex convergence; Shu–Osher-type case; supersonic wedge; inviscid airfoil; laminar flat plate; 2D/3D scalar restart consistency | CGNS supports standard linear and quadratic simplex cells and a single-zone checkpoint extension. Both formats support per-partition nodal fields and history with a deterministic HDF5 endian fixture. The external cases verify wedge shock angle and pressure, transient airfoil Cp and force, and plate velocity and wall shear within the bounds below | — |

## Capability inventory

The 2026-12-13 architecture review covered registry composition and rollback, dependencies, device selection and checkpoint dispatch. The installed SDK probe injects a history-bearing solid and checks gradient and turbulent transport plugins. Separate shared libraries supply a host backend and one- and two-field auxiliary models. Auxiliary models may declare read-only dependencies on fields owned by other auxiliary models; initialization follows the dependency graph and cycles are rejected. Wall-dependent plugins can request the shared `flotelle.wall_distance` geometry metric, which is partitioned and migrated with cell state. Tests cover conservative interior diffusion, sources, wall loads, cross-model dependencies, wall-distance access, stage-dependent feedback, multi-field stepping, JFNK access and split restarts for SSP-RK3, backward Euler and BDF2. SA and SST remain future implementations. Cell-centered flow supports local pseudo-time and explicit MPI stepping through the SDK. Two-rank tests compare against serial runs, poison ghost state, migrate both time levels, restore partition archives and check collective failure handling. Global setup and output replicate the mesh and checkpoint. Registered implicit steppers remain single-rank.

Host iteration and device memory/vector operations are independent capabilities. The SDK test registers an emulated device with an explicit-only operator and checks its configuration and version. Real CUDA tests cover the registered periodic Euler combinations, an external resident decay block, device linear algebra and staged MPI halo exchange. The auxiliary device adapter supports global stepping on one device. GPU kernels require explicit registration for each supported combination.

The checklist below expands the partial and unimplemented cells above. It is a development inventory, not a release-percentage metric.

- [x] CGNS linear unstructured single-zone mesh and named-boundary read/write with 2D/3D round-trip tests
- [x] Scalar-DG Robin diffusion boundary with 2D/3D linear steady-state tests
- [x] Injectable-EOS isothermal wall with van der Waals 2D/3D flux tests
- [x] Unstructured WENO/TENO periodic translation stencils with 2D/3D cross-boundary linear face-trace tests
- [x] Isentropic characteristic far field for a generic EOS with van der Waals uniform/perturbed 2D/3D tests
- [x] Mass-action reaction network with analytical decay, mass conservation, and explicit-step tests
- [x] Reaction/multi-species scalar-transport coupling with 2D closed-domain mass-conservation test
- [x] AMR root mesh and leaf paths stored/restored through native and HDF5 checkpoints with 2D/3D continued-coarsening tests
- [x] Connect curved P2 elements to mesh files and solver discretizations
- [x] Connect AMR hanging nodes to FEM constraints
- [x] Conservative replacement of coincident unstructured nodal meshes and migration of all registered nodal histories. Cartesian refinement and overset remain specialized.
- [x] MPI repartitioning without a replicated global mesh
- [x] Table-free assembly for non-contiguous row ownership
- [x] Distributed mixed-field constraint elimination
- [x] Revision checks reject stale quadrature layouts after mesh changes. Reconstruct the layout before reuse.
- [x] Generic-EOS nonlinear characteristic far field and viscous terms
- [ ] Maxwell variable-strain integration within a step and higher-order cross-mesh history projection
- [ ] Heat release coupled to compressible reacting flow; multiphase and MHD modules
- [x] Dynamic-geometry rebuild for unstructured WENO/TENO with 2D/3D moving-mesh trace/residual comparisons
- [x] DG on stationary simplices with variable coefficients
- [x] Variable-order DG numbering and polynomial transfer on simplices, quads, hexes and prisms
- [x] Moving-mesh DG with P3 scalar and compressible solutions on curved P2 geometry
- [x] Nonmatching deforming FSI, open-domain coupling, and general curved moving interfaces
- [x] General temporal interpolation for strongly coupled multirate integration and support for steppers with side effects
- [x] Serial block AMG for a coupled nonsymmetric system
- [x] Cross-process aggregation and two- and four-rank partition comparisons
- [x] Matrix-free preconditioning through the solver catalog with P2 DG and BDF2
- [x] Generic-EOS Euler preconditioning
- [x] Device-resident CUDA Euler residual, GMRES/FGMRES vector operations, registered Jacobi and staged MPI halos
- [x] Shared validation/run/checkpoint path for built-in and external cases; external time-stepper, preconditioner, reconstruction, flux, discretization, sensor, and transfer tests
- [x] Arbitrary state layouts in built-in compressible cases
- [x] Full-time RK2 and BDF2 reverse propagation, viscous, limiter, moving-mesh and MPI residual derivatives
- [x] High-order partitioned CGNS/HDF5 checkpoints, opposite-endian HDF5 fixtures and quantitative external-flow verification
- [ ] Steady airfoil convergence and tighter wall-shear accuracy for later numerical development

## Verification notes

### Restart compatibility

The runner rejects missing identity on legacy or low-level archives. Low-level archive readers still support the older versions. The native partition path uses its separate cell mapping contract.

CGNS stores standard single-zone mixed connectivity (including TRI_6 and TETRA_10) and current coordinates. The zone's `FlotelleCheckpoint` user data holds the same arrays as the HDF5 archive. These include state and previous state, time and last step, reference/current coordinates and velocities, named field arrays with all levels, optional AMR data, and integer metadata for connectivity, periodic partners, layout and restart identity. Use the archive reader for restart. A mesh-only CGNS file returns a mesh without solver state. Format version 4 records both state lengths and partition ghost depth. Partition files include cell volumes because outer ghosts can lack faces. Readers accept metadata versions 1 through 3. HDF5 writes little-endian datasets. The test rewrites integer and double arrays in big-endian order and checks exact recovery and rejection of a corrupt version.

For distributed nodal output, write one checkpoint per rank as `part-<size>-<rank>.h5` or `.cgns`, including local ghosts. Store `rank`, `size`, `owned` and `cell<i>` (global ID for local index i) as decimal strings in the identity. Owned cells precede ghosts. Recreate the same partition and check the identity before attaching local state to its halo. The archive carries no independent repartition plan. See `tests/archive.cpp` for the two-rank 2D and 3D example.

### AMR and remeshing

`CartesianAmr` has been tested for two levels of local refinement, face-neighbor level difference limited to one, periodic synchronization, sibling coarsening, conservation of multiple fields across time levels, and uniform Euler residuals. `remesh_conservative` stages all cell histories on a supplied replacement grid. `CartesianOverset::synchronize_conservative` offsets interpolated non-hole values to preserve the supplied volume-weighted integral, including old fringe values. `remesh_cartesian` accepts new axis coordinates and transfers cell data by volume overlap. `Checkpoint::amr` stores the root mesh and leaf paths; `CartesianAmr::restore` verifies reconstructed geometry before further adaptation. `SolidFem::constraints` generates weighted edge and face constraints for serial Q1 solids. Rebuild after adaptation and expand algebraic solutions with `expand_dof_solution`.

### Moving meshes

For a linear vertex trajectory, pass midpoint coordinates, vertex velocities and the interval to `EulerFvm::conservative_rate`. The swept volume uses the same face center as the endpoint volume formula. The zero-interval default gives instantaneous rates. Distorted 2D and warped 3D tests preserve uniform flow to 1e-12.

### Partitioning and load balancing

`balanced_owners` recursively splits along the longest direction with cell weights. `rebalance` partitions the rank-ordered weighted prefix using only per-rank totals and distributed ownership queries. It accepts per-rank costs for owned cells, migrates all time levels of multiple AoS/SoA fields by global cell index, and rebuilds halos. A two-rank periodic-mesh test redistributes weights from 144/48 to 96/96 and verifies two ghost layers and rollback on invalid input.

### Boundary conditions

Boundary tests compare prescribed-state, extrapolation, slip, symmetry, adiabatic wall, isothermal wall, and pressure-outlet numerical fluxes in 2D and 3D. Separate stationary-fluid tests verify zero heat flux for adiabatic walls and the conductive heat flux for isothermal walls. These local tests are not a general convergence validation for thermal boundaries on arbitrary non-orthogonal meshes.

### Nonlinear solid dynamics

Nonlinear dynamics tests cover constant-force rigid-body motion in 2D and 3D, Neo-Hookean extension with master/slave constraints, first-order temporal convergence of elastic free vibration, and J2/Maxwell rollback, restart consistency, and end-of-step force balance after loading.

### Matrix-free preconditioning

With Newton, select `preconditioner=richardson` for two Richardson steps per application. The damping parameter `richardson_damping` must be positive and finite. Its default is 1. Effectiveness depends on the operator spectrum. The serial GMRES test uses damping 0.5 and converges in one iteration for eigenvalues 1 and 3. On the skew triangular P2 DG case, four BDF2 steps with damping 0.8 agree with the identity-preconditioned trajectory to 1e-9 across all 108 coefficients. Newton rejects assembled-only preconditioners before construction.

### Scalar DG

`NodalLayout` (also `SimplexLayout`) numbers discontinuous polynomial nodes per cell. Interpolation and physical L2 restriction transfer all components and time levels. C++ callers can save order_field() in the field registry and use restore(). The CLI selects a uniform order.

`scalar_dg` accepts positive `dg_order` up to a resource guard of 128. High orders are limited in practice by equispaced interpolation and dense mass solves. Uniform Cartesian P1 keeps its existing mean and slopes. The nodal path supports triangles, tetrahedra, quads, hexes and prisms, including mixed orders via C++. It samples spatial coefficients during assembly and requires agreement across periodic traces. This operator rejects mesh motion.

Use `advance_ale_dg` for moving nodal conservation laws on a complete mesh with nonperiodic boundaries. It integrates the old mass times state, volume and swept interface terms along linear point trajectories, then solves with the new mass. State is held at the old time for a first-order update. The checkpoint must contain `solution_order` and, after startup, `previous_coordinates`, the lagged state, previous dt and consistent vertex velocities. Geometry and history checks precede flux evaluation. Deforming curved P2 triangle tests with P3 solutions preserve scalar and Euler constants within 1e-11 through restart.

`migrate_nodal` locates source points on coincident domains, projects by target mass and corrects the global integral. It stages all nodal field levels, state and lag before replacing the mesh. This serial projection does not guarantee positivity or local subcell conservation. Non-nodal history such as ALE coordinates needs a separate transfer and is rejected.

`scalar_dg` has been tested for constant preservation in 2D and 3D, time-varying inflow on variable-spacing meshes, oblique periodic advection waves, axial periodic heat waves, mass conservation, second-order L2 convergence, linear Dirichlet steady state, adiabatic dissipation, and vertex bounds after SSP-RK3 limiting of discontinuous transport. Without limiting, SSP-RK3 and BDF2 advection/diffusion trajectories and split restarts produce byte-identical VTU and full-checkpoint outputs.

### Navier–Stokes viscous discretization

`NavierStokes` viscous face fluxes use least-squares gradients with non-orthogonal correction. Wall-normal velocity gradients use a quadratic interpolation through two interior points and the prescribed wall velocity. Tests cover skewed-grid Couette flow, exact 2D/3D Poiseuille momentum balance, and manufactured-solution convergence. Strict second-order accuracy on arbitrary mixed meshes has not been established. AUSM+up falls back to HLLC for strong pressure jumps; low-Mach behavior and engineering robustness have not been systematically validated.

### Partitioned FVM

Partitioned FVM supports translational periodic pairs when pairing is completed before partitioning. First-order reconstruction uses one ghost layer, MUSCL and viscous gradients use two, and Cartesian WENO-Z/TENO use three. All four reconstruction families have 2D/3D two-rank periodic residual comparisons. Parallel restart stores each partition's current and historical states and requires the same external partition mesh when loading.

### External-flow verification

`flotelle_external_flows` retains the original smoke checks. All three quantitative runs start at unit density and pressure with gamma 1.4. RMS denotes the unweighted square root of mean squared sample error. Column and row indices start at zero. Results below are from the GCC Release run. These are CI verification problems with finite resolution and run length.

| Case | Quantity | Error | Upper bound |
| --- | --- | ---: | ---: |
| Wedge | Shock angle RMS, degrees | 0.324367 | 0.6 |
| Wedge | Pressure ratio relative RMS | 0.0135715 | 0.02 |
| Airfoil | Cp RMS | 0.0805505 | 0.12 |
| Airfoil | Force coefficient vector norm | 0.0160162 | 0.02 |
| Plate | Normalized velocity RMS | 0.0889395 | 0.15 |
| Plate | Skin friction relative RMS | 0.309196 | 0.35 |

- The Mach 2 wedge turns 10 degrees at x = 0.25. Run 180 local steps at CFL 0.9 on 32 by 24 cells. Solve the weak theta-beta-M relation by bisection and apply the normal shock pressure jump at normal Mach number 2 sin(beta). In columns 16 through 23, use linear interpolation to the half pressure rise for angle and the wall-adjacent pressure for the ratio.
- The unit-chord symmetric 12% airfoil runs at Mach 0.3 and zero incidence. Run 120 RK2 steps of 0.0015 on 48 by 24 cells. For the reference use the same case on 96 by 48 cells with 480 RK2 steps of 0.000375. At time 0.18 average adjacent pairs of fine wall-cell Cp = (p - 1)/0.063 and compare all 48 samples with the mirrored table in `tests/external_flows.py`. Divide the Euclidean force error relative to (0.009776283590607006, 0) by 0.063. This measures grid agreement at a fixed time. Longer local pseudo-time trials showed pressure drift, so steady airfoil accuracy remains unverified.
- The adiabatic plate uses Mach 0.3, viscosity 0.0002, 24 by 20 cells over 1 by 0.2, MUSCL and 1400 local steps at CFL 0.9. Compare columns 9 through 14 away from the leading edge and outlet. For eta = y sqrt(U/(mu x)) up to 5, compare u/U to the Blasius solution f' with f(0) = f'(0) = 0, f''(0) = 0.332057336215 and f''' = -f f''/2. Midpoint integration uses steps at most 0.001. Compare the quadratic wall derivative times mu/0.063 with 0.664/sqrt(Re_x). This low-Mach laminar comparison has substantial wall-shear error on the coarse grid.

### Adjoint verification

PrimalDerivative samples the actual operator including limiter, sensor, admissibility fallback and positivity decisions. Use it on a smooth branch. It rejects nonfinite values, incompatible one-sided second-order slopes and inconsistent combined probes (absolute plus relative tolerance 1e-5 at default relative step 1e-5). These checks cannot certify differentiability at every possible switch. Supply a smooth strategy through the existing interfaces or move off the switch. Each rank stores only local sparse columns, exchanges input tangents and accumulates ghost cotangents. Time reversal differentiates converged step maps numerically, replaying pure fixed-schedule steps from an immutable checkpoint with one history level. Replay uses quadratic time in step count and constant trajectory storage.

`EulerResidual` has been cross-checked against the global 2D/3D moving-mesh `EulerFvm` residual. State/gamma directional derivatives and the transpose inner-product identity are verified. A single backward-Euler-step adjoint agrees with a central-difference re-solve under perturbed heat-capacity ratio to better than `2e-12`. `ResidualTape` is valid only at the recorded state; at non-smooth points it differentiates the selected branch. The primal solve must converge before a gradient is returned.
