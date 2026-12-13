<!-- SPDX-License-Identifier: MIT -->
# Contributing to Flotelle

Flotelle is a research solver framework with a deliberately small core. Contributions are expected to preserve both numerical correctness and the architectural boundary between core data/execution semantics and replaceable algorithms.

## Development setup

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python3 tools/check_lines.py
```

Before submitting a change, run the relevant optional configurations when the modified code affects them:

```sh
cmake -S . -B build-san -DFLOTELLE_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-san --parallel 2
ctest --test-dir build-san --output-on-failure

cmake -S . -B build-mpi -DFLOTELLE_MPI=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-mpi --parallel 2
ctest --test-dir build-mpi --output-on-failure
```

CI builds GCC and Clang configurations, sanitizer tests, and MPI tests.

## Source-line budget

`tools/check_lines.py` enforces a 40,000-source-line limit. The limit is intentional: Flotelle should remain small enough for a researcher to understand and modify without navigating a large framework layer.

Prefer compact, explicit interfaces over additional abstraction layers. Do not introduce a framework dependency when a small C++20 interface or value type is sufficient.

## Architectural rules

New algorithms should use existing extension contracts whenever possible.

A new implementation of a flux, reconstruction, spatial discretization, time stepper, nonlinear solver, linear solver, preconditioner, transfer method, coupling algorithm, mesh motion method, I/O format, or execution backend should normally be added by:

1. implementing the relevant public contract;
2. registering the implementation with `ModuleCatalog`;
3. declaring configuration schema and capability requirements;
4. adding focused tests and numerical verification.

Do not add central dispatch such as `if (method == "...")` or a switch on a concrete physics/solver identity to the generic runner, catalog, or core. Implementation-local enums are acceptable when they remain internal to an implementation.

`tests/architecture.py` protects selected dependency boundaries. Extend that test when a new architectural invariant needs enforcement.

## Numerical verification

A feature being compilable is not sufficient evidence of correctness.

- New physics should include an analytical solution, manufactured solution, or another quantitative reference where practical, together with conservation checks where applicable.
- New discretizations should include an order-of-accuracy, conservation, stability, or method-specific verification test.
- New shock-capturing or limiting methods should include smooth and discontinuous cases so that both accuracy retention and robustness are exercised.
- New linear/nonlinear solvers or preconditioners should include known-solution tests and convergence/failure-path checks.
- New restart/stateful algorithms must test uninterrupted and restarted trajectories.
- Parallel changes should compare serial and parallel results where the algorithms are expected to be equivalent.

For algorithms derived from published work, document the defining reference and any implementation choices that materially differ from the paper.

## Plugins

Built-in and external algorithms use the same extension contracts. Changes to public plugin-facing types require particular care.

If a public C++ SDK change is ABI-incompatible, update the plugin SDK revision. If the plugin descriptor protocol changes, introduce a new versioned entry point rather than silently changing `flotelle_plugin_init_v1`.

Run the out-of-tree plugin integration test after modifying registries, plugin loading, installed headers, CMake exports, or public extension interfaces:

```sh
ctest --test-dir build -R flotelle_out_of_tree_plugin --output-on-failure
```

## Style

- C++20 is the baseline language standard.
- Public headers and source files use SPDX license identifiers.
- Keep ownership and lifetime rules explicit.
- Prefer typed configuration and small context objects to untyped containers.
- Avoid hidden global registries or mutable process-wide plugin state.
- Keep comments focused on numerical or architectural intent rather than restating code.

## Documentation

Update `docs/status.md` whenever the verified implementation scope changes. Update `docs/architecture.md` only when contracts, dependency direction, lifecycle, or extension semantics change.

Do not describe planned work as implemented. Qualify benchmark and validation claims with the exact scope that has been tested.
