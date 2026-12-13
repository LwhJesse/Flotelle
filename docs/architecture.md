<!-- SPDX-License-Identifier: MIT -->
# Architecture and Extension Model

Flotelle is organized around a small physics-independent core and typed numerical extension contracts. The architecture is designed for research work in which a flux, reconstruction, discretization, solver, preconditioner, coupling method, or execution backend may need to be replaced without changing the generic runner or the core data model.

Implementation coverage and algorithm-specific limitations are documented separately in [status.md](status.md).

## 1. Dependency direction

```mermaid
flowchart TB
    App["flotelle_run / library application"] --> Runner["Generic runner"]
    Runner --> Catalog["ModuleCatalog"]

    Builtin["Built-in implementations"] --> Catalog
    Plugin["External plugins"] --> Catalog

    Catalog --> Contracts["Typed extension contracts"]
    Contracts --> Core["Core data and execution semantics"]

    Core --> Mesh["Mesh · Geometry"]
    Core --> State["Field · DOF · Checkpoint"]
    Core --> Ops["LinearOperator · SpatialOperator"]
    Core --> Runtime["Runtime · memory · errors"]
```

The dependency rule is simple: **implementations depend on contracts; contracts depend on the core; the core does not depend on concrete numerical algorithms.**

The generic entry points are intentionally independent of Euler, FVM, DG, GMRES, BDF2, AMG, or other concrete implementations. `tests/architecture.py` checks important include and symbol boundaries so that this separation does not silently regress.

## 2. Stable core

The stable core defines the objects that numerical methods operate on rather than the numerical methods themselves. It includes:

- mesh topology, geometry, reference/current coordinates, and geometric rebuilding;
- fields, locations, component layouts, time levels, and derived-field storage;
- DOF maps, constraints, mixed maps, and distributed numbering contracts;
- `LinearOperator` and `SpatialOperator` interfaces;
- runtime services used for reductions and data exchange;
- checkpoint state and field containers;
- common error and ownership semantics.

These abstractions are not dynamically replaceable plugin objects. Keeping them stable prevents the plugin system from fragmenting the data model.

`Mesh::rebuild_geometry` publishes changes after direct array edits. Geometry tokens expire on every rebuild. Topology tokens also expire on changed connectivity, periodic pairing and mesh replacement. Copies receive independent tokens. Reconstruct stale layouts and plans before use and discard previously borrowed views. Mesh mutation and access must be serialized.

## 3. Extension layer

`ModuleCatalog` owns typed registries for replaceable algorithms. Current first-class extension categories include:

- `SimulationCase`
- `Physics`
- equation of state
- boundary operators
- positivity preservation
- stage limiters
- gradient/solution limiters and shock sensors
- numerical fluxes
- face and gradient reconstruction
- constitutive laws, molecular transport and turbulent transport corrections
- cell-local reaction models, mesh adaptation and overset connections
- spatial discretization
- time stepping
- linear solvers
- preconditioners
- nonlinear solvers
- field/interface transfer
- coupling algorithms
- mesh motion
- external mesh formats
- external archive formats
- execution backends

Built-in modules are registered in `src/builtin_modules.cpp` and built-in cases in `src/builtin_cases.cpp` / `src/external_flows.cpp`. External plugins register into the same catalog. Use `ModuleCatalog::extension<R>()` for a domain-specific typed registry. The registry type is its identity, so two independent axes with identical factory signatures need distinct types. Registration rollback restores existing registries in place and removes newly introduced ones. Returned objects retain their plugin libraries. The C++ SDK revision is 19. Rebuild external modules with the installed headers and shared library. Repeat `--plugin` to load libraries in order. Command-line libraries replace the case file's plugin setting.

For checkpoint I/O with plugins, pass `host.catalog()` as the first argument to `save_checkpoint`, `load_checkpoint` and their partition equivalents. The suffix selects the registered codec, including for rank-specific files. Standalone two-argument save and one-argument load use built-in codecs only. The legacy partition overloads retain the PART1 file format. None of these helpers creates a plugin host.

## 4. Construction contexts

Factories receive small, typed construction contexts rather than unstructured `void*` data or a global service object.

`DiscretizationContext`, for example, carries the mesh, optional physics object, typed configuration, boundary specification, and case parameters required to construct a spatial discretization. Concrete FVM or scalar implementations interpret their own boundary specifications; the global catalog is not parameterized by an FVM-specific boundary type.

This keeps construction strongly typed without turning the catalog into a physics-specific factory.

## 5. Configuration and dependency resolution

Each module can describe configuration through `ModuleMetadata`:

- accepted configuration keys;
- defaults;
- validators;
- dependencies selected by configuration;
- provided capabilities;
- required capabilities;
- optional state-layout contract;
- a refinement callback for configuration-dependent metadata.

The runner recursively merges the schema of the selected case, time stepper, and their dependencies. Unknown options are rejected before execution.

Selection is by registry and configuration, not by a central algorithm switch. A module that introduces a new reconstruction, preconditioner, or time stepper should normally require only a new implementation and a registration call.

## 6. Capability negotiation

Compatibility is expressed through module capabilities instead of concrete algorithm names. Current capability concepts include, among others:

- serial and distributed execution;
- assembled and matrix-free operators;
- SPD requirements;
- variable-preconditioner support;
- block systems;
- moving meshes;
- stable-step and local-step providers;
- multistep history;
- stage callbacks;
- viscous support;
- device execution;
- differentiability;
- calorically perfect thermodynamics;
- scalar projection;
- fixed-point nonlinear stages.

Keep common flags in the bit mask. A plugin may add qualified strings such as `acme.wall_transport` to `provides_tags` and `needs_tags`. Tags are case-sensitive, with at least two nonempty dot-separated components made of ASCII letters, digits, underscores or hyphens. Every required bit and tag must be present. Register dependencies with `select` for schema resolution. Use `describe` and `require_compatible` at composition points to check the actual provider for each dependency.

A non-empty state-layout identifier is also checked for compatibility. These checks catch invalid combinations before time advancement begins. Low-level users that construct objects directly are responsible for performing equivalent checks themselves.

## 7. Time integration and transactional state

The generic time-advance path passes a `TimeStepper::Context` containing the trial state, current time, previous state, previous time step, completed-step count, requested `dt`/CFL data, and runtime services.

This allows multistep and local-time methods to own their requirements without runner-side type checks:

- BDF2 performs its own backward-Euler startup and requires valid history afterward;
- local pseudo-time obtains CFL-based local steps through the `LocalTimeStep` capability;
- physical-step selection uses `StableTimeStep` when a case does not receive an explicit `dt`;
- SSP-RK3 invokes `SpatialOperator::after_stage`, which allows DG stage limiting through the generic operator contract.

A step is committed only after state-size, finite-value, time, and case validation succeeds. A failed step leaves the last successfully committed case state and time unchanged. Plugins that mutate independent external objects must provide their own rollback semantics.

## 8. Nonlinear and linear solution

Nonlinear solvers implement a common `NonlinearSolver` contract. Implicit time steppers can therefore inject Newton/JFNK or Picard without being hard-wired to a specific implementation.

Newton can select a registered linear solver and preconditioner. Linear compatibility checks distinguish matrix-free and assembled operators, SPD requirements, execution capabilities, and variable-preconditioner support.

Preconditioners consume the `LinearOperator` abstraction. A factory may borrow the operator for the lifetime of the preconditioner. Callers must keep that operator alive and its linearization valid through the solve. Factories can inspect `LinearOperator::linearization()` for borrowed spatial operator, state, time, implicit factor and transpose direction. Newton constructs a fresh preconditioner for each Jacobian. Matrix-free polynomial preconditioning uses operator products alone. Implementations that require explicit CSR declare the assembled capability requirement and use an assembled adapter. Algebraic and geometric multigrid use the same preconditioner contract.

## 9. Physics and spatial discretization

`Physics` describes the governing state and physical operations; `SpatialDiscretization` constructs a `SpatialOperator` from a typed context. The time layer only depends on `SpatialOperator`.

The built-in compressible chain is therefore a composition rather than a core dependency:

```mermaid
flowchart LR
    Mesh --> Physics["Euler / Navier-Stokes"]
    EOS --> Physics
    Transport --> Physics
    Turbulence --> Physics
    Physics --> Disc["Euler FVM"]
    Gradient --> Disc
    Backend --> Disc
    Flux["NumericalFlux"] --> Disc
    Rec["FaceReconstruction"] --> Disc
    BC["BoundaryOperator"] --> Disc
    Pos["Positivity / limiter / sensor"] --> Disc
    Disc --> Blocks["Optional auxiliary blocks"]
    Models["AuxiliaryModels"] --> Blocks
    Blocks --> Step["TimeStepper"]
    Step --> Run["SimulationCase / runner"]
```

The `navier_stokes` factory selects `eos`, `transport` and optional `turbulence`. Register the latter two through `extension<TransportModels>()` and `extension<TurbulenceModels>()`. The correction receives the face states, temperature, heat capacity, gradients and molecular coefficients. It returns additive viscosity and conductivity. The built-in Euler FVM uses the standard density, momentum and energy layout. Register a `NumericalFlux` via `fluxes()` and a `GradientReconstruction` via `gradients()`. Built-in enum factories remain direct C++ conveniences.

### Transported auxiliary fields

Register an `AuxiliaryModel` in `catalog.extension<AuxiliaryModels>()` from `flotelle/auxiliary.h`. The flow adapter in `flotelle/flow_case.h` supports the built-in compressible cases. External cases can use `flow_options` and `FlowCase::compose`, or wrap their own host operator in `AuxiliarySystem`. The installed SDK example in `tests/out_of_tree_plugin/transported.cpp` runs with

```sh
flotelle_run --plugin ./libtransported.so --case flat_plate --nx 4 --ny 3 \
  --auxiliary pair --auxiliary.extra tracer --integrator bdf2 --dt 0.001 --steps 3
```

The factory receives a borrowed `DiscretizationContext`. Copy the settings and boundary data needed after construction. The case retains the mesh and physics for the lifetime of the operators. Check patch requirements at construction and implement the auxiliary boundary flux in the model. Use metadata for defaults, dependencies, required physics capabilities and restart version.

The primary vector comes first. Models follow in lexicographic option-key order, then fields in declaration order with adjacent components per entity. Use this order for `advance_fields`. Each model initializes its own slice, reads primary and local trial values, fills a zeroed residual and adds sources. A model can declare read-only dependencies on fields owned by other auxiliary models through `dependencies()` and access only those fields through `AuxiliaryState::dependencies`; field names are globally unique, initialization is topologically ordered, and dependency cycles are rejected. Stage callbacks read a common snapshot so one model cannot observe another model half-updated in the same stage. Optional hooks contribute to the primary rate, validate the state, handle stage updates, request ghost layers and limit the global step. A model that relies on stage callbacks must declare `Capability::stage_callback` in its needs. Store all evolving values in declared fields. The current state and multistep history include every block. Restart checks field names, order, location, counts and component widths as well as the resolved module identities.

Wall-dependent closures can require the namespaced tag `flotelle.wall_distance`. `FlowCase` then provides a cell-centered geometry metric under `wall_distance_metric`; serial meshes lazily regenerate the metric when the geometry revision changes, initial partitioning carries it to local meshes, and repartitioning migrates it with the cell state. The current implementation measures from cell centers to straight 2D wall segments or triangulated planar 3D wall faces. Distributed moving-mesh wall-distance regeneration is not yet automatic.

Implement `TransportClosure` for additive face viscosity and conductivity. The primary discretization implements `CoupledTransport` for residuals and loads. All corrections see the same base coefficients and the current trial state. They must be thread-safe and free of side effects. Newton differentiates the combined residual by finite differences. A preconditioner can inspect `LinearOperator::linearization()`, cast its spatial operator to `AuxiliarySystem`, and use `models()` and `view()` for model-specific information. Host implicit methods operate on the full state in serial builds and on a single rank in MPI builds.

Declare `Capability::local_step` for a model compatible with cell-local updates. A primary implementing `CellTimeSteps` supplies one increment per cell. `LocalAuxiliarySystem<>` takes the minimum of that increment, each scalar `step_limit` and each nonempty `local_limits` vector. The latter uses local mesh order including ghosts, which can use positive infinity. The same increment applies to every component of the cell across fields. Physical time stays fixed. Automatic global CFL also includes these bounds. Include any stability restriction from the closure in the model's limits.

Declare `Capability::distributed` for partition-aware models. All fields must be cell-centered with one entry per local cell, including ghosts. The primary discretization, host backend and stepper must support distributed execution too. Call `run_case(catalog, config, runtime)` on all ranks with an initialized `MpiRuntime` and identical options. Cases implementing `CellStateLayout` build local operators on prepared meshes. The deepest stencil determines halo depth. `Mesh::owned_cell_count()` gives the writable prefix. Each residual, stage hook, step estimate and validation sees refreshed neighbors. Only owner results enter the stepper. Plugins must use matching collective sequences on all ranks.

The high-level API uses a replicated mesh and checkpoint at run boundaries. For persistent partitions, use `flotelle/partitioned_case.h`. Set the halo width to the sum of all field widths. `partition_state` packs cell rows, `advance_partition` advances owned rows, and `rebalance` migrates current and previous rows together. The catalog overloads of `save_partition_checkpoint` and `load_partition_checkpoint` use the current halo and preserve field layout and case identity. Check the identity against the intended configuration before resuming a low-level archive. Use `collect_state` for a global checkpoint that can restart with another partition.

For a resident implementation register a `DeviceAuxiliaryKernel` in `catalog.extension<DeviceAuxiliaryKernels>()` under `auxiliary_kernel_key(backend, model)` and advertise `Capability::device`. The factory receives the context, resident primary and model. Use the primary backend and its stream. During `evaluate`, read device trial spans, write the entire auxiliary rate including sources, and accumulate any feedback into the primary rate. Host transport callbacks do not run on device. Initialization, validation, automatic CFL and output use host state. Stage requirements from either registration must match the stepper. The case resolves every kernel through `ModuleMetadata::specializations` for defaults, validation and restart versions. The current resident adapter supports single-device global stepping.

Register a `ConstitutiveModel` through `constitutive_models()` and pass the selected object to the FEM constructor. The linear assembler requires a linear elastic response. The nonlinear assembler supplies a trial history and commits after convergence. A history-bearing law defines a stable name, width and validation rule. `ReactiveTransport` accepts a shared `ReactionModel`. The registered mass-action factory takes the cell count, species masses and reaction list. `AdaptationModels` and `OversetConnections` construct strategies with caller-supplied marking and masking functions.

## 10. Coupling and transfer

Coupling is split into three concerns:

- region solvers and states;
- `FieldTransfer` / `CouplingExchange` for data movement between interfaces;
- `CouplingAlgorithm` for iteration and convergence control.

Concrete Euler/elasticity FSI implementations live outside the generic coupling contract. This allows future interface-transfer or coupling-acceleration methods to be introduced without changing the core region model.

For a nonmatching moving interface, construct `InterfaceMap` from the two current surfaces. The motion weights reproduce affine fields and their transpose returns integrated nodal loads with matching discrete work. Rebuild after motion. The small-displacement FSI driver uses a fixed reference configuration and accepts independent exterior boundaries.

`MultirateIntegrator::advance_coupled` accepts interpolation and relaxation callbacks via `WaveformPolicy`. Each trial starts from committed region data. A stepper declaring side effects must expose a `StepTransaction` that owns its history snapshot. Shared transactions begin once per iteration and roll back on rejection or exception. Only convergence commits history. Spatial operators and exchange callbacks must be pure.

## 11. Runtime, parallelism, and ownership

Objects are owned by value, `unique_ptr`, or `shared_ptr` according to their lifetime requirements. Spatial operators may hold non-owning references to mesh or physics objects; callers must keep those objects alive for the operator lifetime.

Migration and arbitrary-row assembly share a sharded ownership directory. Repartitioning uses rank totals and exchanges cell records with the destination and requested ghost ranks. Recreate runtimes after repartition. DistributedMixedDofMap uses local field addresses and opaque global IDs. Only the owner supplies constraints. Recovery fetches root values independently of the reduced matrix halo, which may omit eliminated columns.

`Runtime` provides reductions and exchange services. MPI-specific implementation details are confined to the parallel, distributed algebra, and I/O layers. Serial builds do not require MPI.

`ExecutionBackend` provides a common registry identity. `HostExecution` supplies synchronous host iteration for serial and OpenMP. `DeviceBackend` supplies memory and vector operations and advertises the device bit. Only host-capable objects expose `for_each`. `src/cuda.cu` owns memory, vector operations and stream management. A device discretization returns a `DeviceSpatialOperator`. The runner checks the actual operator against the case's device declaration.

The optional `ModuleMetadata::specialization` selects registry-owned metadata using several configuration keys. The selected implementation contributes its defaults, validators, dependencies and restart identity. Device FVM specializations can declare extra capabilities such as viscous transport. Explicit-only kernels implement `DeviceSpatialOperator`. Kernels providing linear stages can additionally use `ResidentOperator`.

The ordinary `euler_fvm` factory resolves the selected physics, flux, reconstruction and backend. It looks up a fused implementation in `extension<DeviceFvmKernels>()` with `fvm_kernel_key(backend, physics, flux, reconstruction)`. Each specialization validates the remaining options. A new combination needs an implementation and registration. Missing combinations fail explicitly. The first CUDA specializations live in `src/fvm_cuda.cu`. They support stationary linear periodic ideal-gas Euler with Rusanov and either first order or centered unlimited Green-Gauss MUSCL. For example, run

```sh
flotelle_run --case vortex --backend cuda --integrator resident_rk2 --dt 0.001 --flux rusanov --reconstruction muscl --gradient green_gauss --limiter none --nx 12 --ny 12 --steps 3
```

`resident_rk2` requires explicit dt and transfers the state once in each direction per step. Residual stages and Krylov vectors stay on the device. The registered device Jacobi and GMRES use the common linear operator interfaces. The small Hessenberg solve, scalar reductions and error checks synchronize with the host. Use one caller per backend workspace. Device spans borrow backend memory. Keep the mesh alive through the operator, which retains the backend, and keep the operator alive through its linear stages and preconditioners.

`MpiRuntime::exchange_staged` synchronously copies only halo entities to temporary host storage, exchanges them and uploads received entries. Its return value counts device-to-host plus host-to-device bytes. The caller retains ownership and may reuse the field upon return.

Hosts and plugins link the same shared runtime, which owns the key function for `Error`. Registry objects retain the library owner. Since copied callbacks, exceptions and RTTI can escape the catalog, plugin code stays resident until process exit, including after failed registration. The loader balances handles with `RTLD_NODELETE` where available and retains the handle otherwise. Reloading a replaced binary requires a new process. Catalog references captured by a callback still require a live catalog.

## 12. Plugin API and C++ SDK ABI

The dynamic entry point is:

```cpp
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1();
```

The descriptor contains the plugin API version, the Flotelle C++ SDK ABI fingerprint, and the registration callback. The host validates all three before invoking plugin registration. Registration is transactional: an exception restores the previous catalog state.

The SDK ABI fingerprint records toolchain and public-layout information used to reject obviously incompatible plugins. This is intentionally not presented as a universal stable C ABI. Plugin objects use the C++ SDK and should be built with the same Flotelle SDK and a compatible compiler, standard library, and build configuration.

Any incompatible public SDK change must increment the SDK revision. A descriptor protocol change requires a new entry-point version.

## 13. I/O extension points

Mesh and archive formats are registered separately from numerical algorithms. File extensions can be bound to a registered mesh or archive implementation. The built-in native checkpoint path remains available when no external archive binding is selected.

Optional HDF5 and CGNS support is compiled only when requested. Their current functional scope is listed in [status.md](status.md).

## 14. Architectural tests and invariants

The repository treats architecture as a tested property. In addition to numerical tests, the suite verifies:

- generic runner/core files do not acquire concrete algorithm dependencies;
- external plugins can be built from an installed Flotelle SDK in an independent CMake project;
- plugin API/SDK mismatches are rejected;
- plugin-created objects outlive their library handle safely;
- restart works through external cases and time steppers;
- time-history and stage-callback paths do not require concrete-type dispatch.

The intended invariant is:

> Adding a new implementation of an existing algorithm category should require implementing its contract and registering it, not modifying the generic runner or core data model.

## 15. Deliberate boundaries

Several restrictions are intentional at the current stage:

- built-in compressible cases validate CompressiblePhysics slot indices and a versioned cell layout identity;
- built-in scalar cases use the scalar-projection interface;
- low-level built-in option enums may remain inside individual implementations and are not extension mechanisms;
- runner checkpoints require resolved option strings, layout and history semantics, and each loaded plugin’s API, SDK and binary fingerprint. Modules can declare `restart_version`. Output and archive paths, step counts and plugin filenames are excluded. Custom archive formats must round-trip `Checkpoint::identity`;
- the CLI does not automatically partition a case for MPI execution;
- device and differentiability capabilities describe compatibility; they do not synthesize GPU kernels or adjoints.

These are implementation-scope limits, not reasons for the core to depend on specific physics.
