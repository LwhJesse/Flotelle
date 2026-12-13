// SPDX-License-Identifier: MIT
#include <charconv>
#include <filesystem>
#include <flotelle/adjoint.h>
#include <flotelle/adaptation.h>
#include <flotelle/overset.h>
#include <flotelle/reaction.h>
#include <flotelle/coupling.h>
#include <flotelle/device_fvm.h>
#include <flotelle/distributed_linalg.h>
#include <flotelle/fvm.h>
#include <flotelle/io.h>
#include <flotelle/materials.h>
#include <flotelle/mesh_motion.h>
#include <flotelle/modules.h>
#include <flotelle/multigrid.h>
#include <flotelle/parallel.h>
#include <flotelle/time.h>
#include <flotelle/transport.h>

namespace flotelle {
Configuration make_fvm_configuration() {
  Configuration config;
  config.define("flux", std::string("rusanov"));
  config.define("reconstruction", std::string("first_order"));
  config.define("viscous", false);
  config.define("backend", std::string("serial"));
  return config;
}
Configuration make_scalar_configuration() {
  Configuration config;
  for (const char *axis : {"velocity_x", "velocity_y", "velocity_z"}) config.define(axis, 0.0);
  config.define("diffusivity", 0.0, [](const ConfigValue &value) {
    return std::get<double>(value) >= 0;
  });
  config.define("stage_limiter", false);
  return config;
}
Configuration make_preconditioner_configuration() {
  Configuration config;
  auto positive = [](const ConfigValue &value) { return std::get<std::int64_t>(value) > 0; };
  config.define("block_size", std::int64_t{1}, positive);
  for (const char *key : {"nx", "ny", "nz", "smoothing_steps"})
    config.define(key, std::int64_t{1}, positive);
  config.define("max_levels", std::int64_t{10}, positive);
  config.define("coarse_size", std::int64_t{16}, positive);
  config.define("strength", 0.25, [](const ConfigValue &value) {
    double strength = std::get<double>(value);
    return strength > 0 && strength <= 1;
  });
  return config;
}
Configuration make_mesh_motion_configuration() {
  Configuration config;
  config.define("iterations", std::int64_t{100}, [](const ConfigValue &value) {
    return std::get<std::int64_t>(value) > 0;
  });
  config.define("relaxation", 1.0, [](const ConfigValue &value) {
    double setting = std::get<double>(value);
    return setting > 0 && setting <= 1;
  });
  return config;
}
struct VertexLimiter final : StageLimiter {
  void apply(const SpatialOperator &op, std::span<double> state, double) const override {
    auto *limiting = dynamic_cast<const VertexLimiting *>(&op);
    if (!limiting) throw Error("missing vertex limiting support");
    limiting->limit(state);
  }
};
struct NoLimiter final : StageLimiter {
  void apply(const SpatialOperator &, std::span<double>, double) const override {}
};
class BuiltinLinearSolver final : public LinearSolver {
public:
  using Solve = std::function<SolveInfo(const LinearOperator &, std::span<const double>,
                                        std::span<double>, const Preconditioner &, double, Index)>;
  explicit BuiltinLinearSolver(Solve function) : solve_(std::move(function)) {}
  SolveInfo solve(const LinearOperator &op, std::span<const double> rhs, std::span<double> solution,
                  const Preconditioner &preconditioner) const override {
    return solve_(op, rhs, solution, preconditioner, 1e-10, 1000);
  }
  SolveInfo solve(const LinearOperator &op, std::span<const double> rhs, std::span<double> solution,
                  const Preconditioner &preconditioner, double tolerance, Index limit) const override {
    return solve_(op, rhs, solution, preconditioner, tolerance, limit);
  }

private:
  Solve solve_;
};
class BuiltinNonlinearSolver final : public NonlinearSolver {
public:
  using Solve = NonlinearInfo (*)(const NonlinearProblem &, std::span<double>, NonlinearOptions);
  explicit BuiltinNonlinearSolver(Solve function, std::shared_ptr<const LinearSolver> linear = {},
                                  NonlinearOptions::Precondition precondition = {})
      : solve_(function), linear_(std::move(linear)), precondition_(std::move(precondition)) {}
  NonlinearInfo solve(const NonlinearProblem &problem, std::span<double> state,
                      NonlinearOptions options) const override {
    if (!options.linear_solver) options.linear_solver = linear_;
    if (!options.precondition) options.precondition = precondition_;
    return solve_(problem, state, options);
  }
private:
  Solve solve_;
  std::shared_ptr<const LinearSolver> linear_;
  NonlinearOptions::Precondition precondition_;
};
class PartitionedCoupling final : public CouplingAlgorithm {
public:
  CouplingResult advance(Zone &a, Zone &b, CouplingExchange &ab, CouplingExchange &ba,
                          double tolerance, Index iterations) const override {
    return partitioned_coupling(a, b, ab, ba, tolerance, iterations);
  }
};
class GmshMeshFormat final : public ExternalMeshFormat {
public:
  Mesh read(const std::string &path) const override { return Mesh::from_gmsh(path); }
  void write(const std::string &path, const Mesh &mesh) const override { mesh.write_gmsh(path); }
};
#ifdef FLOTELLE_USE_CGNS
class CgnsMeshFormat final : public ExternalMeshFormat {
public:
  Mesh read(const std::string &path) const override { return Mesh::from_cgns(path); }
  void write(const std::string &path, const Mesh &mesh) const override { mesh.write_cgns(path); }
};
#endif
std::string module_compatibility_issue(const ModuleCatalog &catalog, const Mesh &,
                                       const std::string &physics, const std::string &flux,
                                       const std::string &discretization, const std::string &integrator,
                                       bool viscous) {
  try {
    const auto &model = catalog.physics().metadata(physics);
    const auto &space = catalog.discretizations().metadata(discretization);
    require_compatible(model, catalog.fluxes().metadata(flux), flux);
    require_compatible(model, space, discretization);
    if (viscous) {
      require_compatible(model, {0, capability(Capability::viscous)}, physics);
      require_compatible(space, {0, capability(Capability::viscous)}, discretization);
    }
    auto offered = space;
    offered.provides |= capability(Capability::history);
    require_compatible(offered,
                       catalog.time_steppers().metadata(integrator), integrator);
  } catch (const Error &error) { return error.what(); }
  return {};
}
namespace {
void archive_formats(const auto &add) {
  add("native", std::array{"", ".chk"}, [] { return std::make_unique<NativeArchive>(); });
#ifdef FLOTELLE_USE_CGNS
  add("cgns", std::array{".cgns"}, [] { return std::make_unique<CgnsArchive>(); });
#endif
  add("hdf5", std::array{".h5", ".hdf5"}, []() -> std::unique_ptr<ExternalArchiveFormat> {
#ifdef FLOTELLE_USE_HDF5
    return std::make_unique<Hdf5Archive>();
#else
    throw Error("HDF5 checkpoints require FLOTELLE_HDF5=ON");
#endif
  });
}
std::unique_ptr<ExternalArchiveFormat> builtin_archive(const std::string &path) {
  auto suffix = std::filesystem::path(path).extension().string();
  std::unique_ptr<ExternalArchiveFormat> format;
  archive_formats([&](const char *, auto extensions, auto create) {
    if (std::ranges::find(extensions, suffix) != extensions.end()) format = create();
  });
  if (!format) format = std::make_unique<NativeArchive>();
  return format;
}
}
void save_checkpoint(const std::string &path, const Checkpoint &checkpoint) {
  builtin_archive(path)->write(path, checkpoint);
}
Checkpoint load_checkpoint(const std::string &path) {
  return builtin_archive(path)->read(path);
}
namespace {
struct LocalMethod {
  LocalSolver kind;
  const char *name;
  Preconditioners::Factory factory;
  ModuleMetadata metadata;
};
const auto &local_methods() {
  static const auto serial = capability(Capability::serial), csr = capability(Capability::assembled);
  static const LocalMethod methods[]{
    {LocalSolver::identity, "identity", [](const LinearOperator &, const Configuration &) {
      return std::make_unique<IdentityPreconditioner>();
    }, {serial}},
    {LocalSolver::jacobi, "jacobi", assembled_factory([](const SparseMatrix &a, const Configuration &) {
      return std::make_unique<Jacobi>(a);
    }), {serial, csr}},
    {LocalSolver::block_jacobi, "block_jacobi", assembled_factory([](const SparseMatrix &a, const Configuration &c) {
      return std::make_unique<BlockJacobi>(a, static_cast<Index>(c.get<std::int64_t>("block_size")));
    }), {serial | capability(Capability::block), csr}},
    {LocalSolver::ilu0, "ilu0", assembled_factory([](const SparseMatrix &a, const Configuration &) {
      return std::make_unique<ILU0>(a);
    }), {serial, csr}},
    {LocalSolver::lu_sgs, "lu_sgs", assembled_factory([](const SparseMatrix &a, const Configuration &) {
      return std::make_unique<LUSGS>(a);
    }), {serial, csr}}
  };
  return methods;
}
}
std::shared_ptr<Preconditioner> builtin_local_solver(LocalSolver kind, const SparseMatrix &matrix, Index block_size) {
  Configuration config;
  config.define("block_size", static_cast<std::int64_t>(block_size));
  for (const auto &entry : local_methods())
    if (entry.kind == kind) return entry.factory(matrix, config);
  throw Error("invalid local solver");
}
void register_builtin_modules(ModuleCatalog &catalog) {
  extern void register_device_modules(ModuleCatalog &);
  register_device_modules(catalog);
  catalog.default_stepper = "ssp_rk3";
  catalog.bind_mesh_extension("", "gmsh");
#ifdef FLOTELLE_USE_CUDA
  extern void register_cuda(Registry<ExecutionBackend> &);
  register_cuda(catalog.execution_backends());
  extern void register_cuda_fvm(ModuleCatalog &);
  register_cuda_fvm(catalog);
#endif
  CapabilitySet host_modes = capability(Capability::serial);
#ifdef FLOTELLE_USE_MPI
  host_modes |= capability(Capability::distributed);
#endif
  ModuleMetadata sequential{host_modes};
  sequential.provides_tags.insert("flotelle.sequential");
  catalog.execution_backends().add("serial", [] { return std::make_unique<HostExecution>(); }, sequential);
#ifdef _OPENMP
  catalog.execution_backends().add("openmp", [] { return std::make_unique<OpenMpBackend>(); },
                                   {host_modes});
#endif
  catalog.mesh_motions().add("laplacian", [](std::function<Vec3(Vec3, double)> displacement,
                                              const Configuration &config) {
    return std::make_unique<LaplacianMeshMotion>(std::move(displacement),
        static_cast<Index>(config.get<std::int64_t>("iterations")), config.get<double>("relaxation"));
  });
  catalog.constitutive_models().add("linear_elasticity", [] { return std::make_unique<LinearElasticity>(); });
  catalog.constitutive_models().add("neo_hookean", [] { return std::make_unique<NeoHookean>(); });
  catalog.constitutive_models().add("j2", [] { return std::make_unique<J2Plasticity>(); });
  catalog.constitutive_models().add("maxwell", [] { return std::make_unique<MaxwellSolid>(); });
  catalog.extension<TransportModels>().add("sutherland", [] { return std::make_unique<Sutherland>(); });
  catalog.extension<TransportModels>().add("constant", [] { return std::make_unique<ConstantTransport>(); });
  catalog.gradients().add("least_squares", [] { return make_gradient(GradientKind::least_squares); });
  catalog.gradients().add("green_gauss", [] { return make_gradient(GradientKind::green_gauss); });
  catalog.extension<ReactionModels>().add("mass_action", [](Index cells, auto masses, auto reactions) {
    return std::make_unique<ReactionNetwork>(cells, std::move(masses), std::move(reactions));
  });
  catalog.extension<AdaptationModels>().add("cartesian", [](const Mesh &mesh, AdaptIndicator mark, Index level) {
    return std::make_unique<CartesianAmr>(mesh, std::move(mark), level);
  });
  catalog.extension<OversetConnections>().add("cartesian", [](const Mesh &mesh, OversetMask a, OversetMask b) {
    return std::make_unique<CartesianOverset>(mesh, std::move(a), std::move(b));
  });
  register_builtin_cases(catalog);
  register_external_flows(catalog);
  const auto perfect = capability(Capability::calorically_perfect);
  catalog.equations_of_state().add("ideal_gas", [] { return std::make_unique<IdealGas>(); }, {perfect});
  catalog.equations_of_state().add("van_der_waals", [] { return std::make_unique<VanDerWaalsGas>(); });
  ModuleMetadata gas{perfect, 0, "euler_conservative"};
  gas.config_defaults["eos"] = "ideal_gas";
  gas.select("eos", catalog.equations_of_state());
  gas.refine = [&catalog](const CaseParameters &config, ModuleMetadata &model) {
    auto eos = catalog.equations_of_state().describe(config.at("eos"), config);
    model.provides = eos.provides;
    model.provides_tags.insert(eos.provides_tags.begin(), eos.provides_tags.end());
  };
  catalog.physics().add_configured("euler", [&catalog](const CaseParameters &config) {
    auto material = catalog.equations_of_state().create_configured(config.at("eos"), config);
    if (auto ideal = dynamic_cast<const IdealGas *>(material.get())) return std::make_unique<Euler>(*ideal);
    return std::make_unique<Euler>(std::move(material));
  }, gas);
  auto refine_gas = gas.refine;
  gas.provides |= capability(Capability::viscous);
  gas.config_defaults["transport"] = "sutherland";
  gas.select("transport", catalog.extension<TransportModels>());
  gas.select("turbulence", catalog.extension<TurbulenceModels>());
  gas.refine = [&catalog, refine_gas](const CaseParameters &config, ModuleMetadata &model) {
    refine_gas(config, model);
    model.provides |= capability(Capability::viscous);
    auto compose = [&](const auto &registry, const std::string &key) {
      if (auto it = config.find(key); it != config.end()) {
        auto module = registry.describe(it->second, config);
        require_compatible(model, module, it->second);
        model.provides_tags.insert(module.provides_tags.begin(), module.provides_tags.end());
      }
    };
    compose(catalog.extension<TransportModels>(), "transport");
    compose(catalog.extension<TurbulenceModels>(), "turbulence");
  };
  catalog.physics().add_configured(
      "navier_stokes",
      [&catalog, gas](const CaseParameters &config) {
        auto model = gas;
        model.refine(config, model);
        auto material = catalog.equations_of_state().create_configured(config.at("eos"), config);
        auto transport = catalog.extension<TransportModels>().create_configured(config.at("transport"), config);
        auto ideal = dynamic_cast<const IdealGas *>(material.get());
        auto result = ideal ? std::make_unique<NavierStokes>(*ideal, transport)
                            : std::make_unique<NavierStokes>(std::move(material), transport);
        if (auto it = config.find("turbulence"); it != config.end())
          result->turbulence = catalog.extension<TurbulenceModels>().create_configured(it->second, config);
        return result;
      },
      gas);
  auto flux = [&](const char *name, FluxKind kind, CapabilitySet needs = 0) {
    catalog.fluxes().add(name, [kind] { return make_numerical_flux(kind); },
                         {0, needs, "euler_conservative"});
  };
  flux("rusanov", FluxKind::rusanov);
  flux("roe", FluxKind::roe, perfect);
  flux("hllc", FluxKind::hllc);
  flux("ausm_plus_up", FluxKind::ausm_plus_up, perfect);
  auto trace = [&](const char *name, Reconstruction method) {
    catalog.reconstructions().add(name, [method](const ReconstructionContext &context) {
      return make_reconstruction(method, context);
    });
  };
  trace("first_order", Reconstruction::first_order);
  trace("muscl", Reconstruction::muscl);
  trace("weno5", Reconstruction::weno5);
  trace("teno5", Reconstruction::teno5);
  trace("weno", Reconstruction::weno);
  trace("teno", Reconstruction::teno);
  auto limiter = [&](const char *name, LimiterKind kind) {
    catalog.limiters().add(name, [kind] { return std::make_unique<GradientLimiter>(kind); });
  };
  limiter("none", LimiterKind::none);
  limiter("minmod", LimiterKind::minmod);
  limiter("barth_jespersen", LimiterKind::barth_jespersen);
  limiter("venkatakrishnan", LimiterKind::venkatakrishnan);
  catalog.stage_limiters().add("none", [] { return std::make_unique<NoLimiter>(); });
  ModuleMetadata vertex{0, capability(Capability::stage_callback), "scalar_modal"};
  vertex.needs_tags.insert("flotelle.vertex_limiting");
  catalog.stage_limiters().add("vertex", [] { return std::make_unique<VertexLimiter>(); }, vertex);
  ModuleMetadata fvm{host_modes | capability(Capability::moving_mesh) |
                     capability(Capability::stable_step) | capability(Capability::local_step) |
                     capability(Capability::viscous) | capability(Capability::block), 0, "euler_conservative"};
  auto &kernels = catalog.extension<DeviceFvmKernels>();
  auto specialization = [&catalog, &kernels](const CaseParameters &options) -> std::string {
    auto it = options.find("backend");
    if (it == options.end() ||
        !(catalog.execution_backends().describe(it->second, options).provides & capability(Capability::device)))
      return {};
    auto key = fvm_kernel_key(it->second, options.at("physics"), options.at("flux"), options.at("reconstruction"));
    if (!kernels.contains(key)) throw Error("unsupported device FVM combination: " + key);
    return key;
  };
  fvm.specialization = [&kernels, specialization](const CaseParameters &options) {
    auto key = specialization(options);
    return key.empty() ? nullptr : &kernels.metadata(key);
  };
  fvm.refine = [&kernels, specialization](const CaseParameters &options, ModuleMetadata &space) {
    auto key = specialization(options);
    if (key.empty()) return;
    auto kernel = kernels.describe(key, options);
    if (!kernel.state_layout.empty() && kernel.state_layout != space.state_layout)
      throw Error("incompatible device FVM layout: " + key);
    space.provides = capability(Capability::serial) | capability(Capability::device) | kernel.provides;
    space.needs |= kernel.needs;
    space.needs_tags.insert(kernel.needs_tags.begin(), kernel.needs_tags.end());
    space.provides_tags.insert(kernel.provides_tags.begin(), kernel.provides_tags.end());
  };
  catalog.discretizations().add(
      "euler_fvm",
      [&catalog, &kernels](const DiscretizationContext &request) -> std::unique_ptr<SpatialOperator> {
        const auto &mesh = request.mesh;
        const auto &config = request.config;
        auto *specified = dynamic_cast<const FvmBoundarySpecification *>(&request.boundaries);
        if (!specified)
          throw Error("Euler FVM requires FVM boundary specifications");
        const auto *euler = dynamic_cast<const Euler *>(request.physics);
        if (!euler)
          throw Error("Euler FVM requires Euler-compatible physics");
        FvmOptions options;
        const auto &parameters = request.parameters;
        options.custom_flux = catalog.fluxes().create_configured(config.get<std::string>("flux"), parameters);
        const auto &reconstruction = config.get<std::string>("reconstruction");
        options.custom_reconstruction = catalog.reconstructions().create_configured(reconstruction, parameters,
            {mesh, [spec = *specified](const Face &face) { return spec.periodic(face); }});
        if (auto it = parameters.find("gradient"); it != parameters.end())
          options.custom_gradient = catalog.gradients().create_configured(it->second, parameters);
        if (auto found = parameters.find("limiter"); found != parameters.end()) {
          if (!options.custom_reconstruction->needs_limited_gradients())
            throw Error("limiter requires gradient reconstruction");
          options.gradient_limiter = catalog.limiters().create_configured(found->second, parameters);
        }
        if (auto found = parameters.find("shock_sensor"); found != parameters.end())
          options.shock_sensor = catalog.shock_sensors().create_configured(found->second, parameters);
        if (auto found = parameters.find("positivity"); found != parameters.end())
          options.positivity_preserver = catalog.positivity().create_configured(found->second, parameters,
              *euler, mesh.dimension);
        options.viscous = config.get<bool>("viscous");
        const auto &name = config.get<std::string>("backend");
        auto backend = catalog.execution_backends().create_configured(name, parameters);
        auto device = std::dynamic_pointer_cast<DeviceBackend>(backend);
        bool advertised = catalog.execution_backends().describe(name, parameters).provides & capability(Capability::device);
        if (advertised != bool(device)) throw Error("execution backend capability mismatch");
        if (device) {
          auto key = fvm_kernel_key(name, parameters.contains("physics") ? parameters.at("physics") : "euler",
                                    config.get<std::string>("flux"), reconstruction);
          if (!kernels.contains(key)) throw Error("unsupported device FVM combination: " + key);
          return kernels.construct(key, parameters, request, options, std::move(device));
        }
        options.backend = std::dynamic_pointer_cast<HostExecution>(backend);
        if (!options.backend) throw Error("execution backend lacks host execution");
        return std::make_unique<EulerFvm>(mesh, *euler, std::move(options), specified->conditions, specified->operators);
      },
      fvm);
  auto scalar_factory = [&catalog](const DiscretizationContext &request, bool dg) -> std::unique_ptr<SpatialOperator> {
    if (request.physics) throw Error("scalar discretization does not accept a physics module");
    auto *specified = dynamic_cast<const ScalarBoundarySpecification *>(&request.boundaries);
    if (!specified) throw Error("scalar discretization requires scalar boundary specifications");
    const auto &config = request.config;
    Vec3 velocity{config.get<double>("velocity_x"), config.get<double>("velocity_y"),
                  config.get<double>("velocity_z")};
    double diffusivity = config.get<double>("diffusivity");
    if (dg) {
      auto result = std::make_unique<ScalarAdvectionDg>(
          request.mesh, velocity, specified->conditions, diffusivity,
          request.parameters.contains("dg_order") ? std::stoi(request.parameters.at("dg_order")) : 1);
      if (auto stage = request.parameters.find("dg_limiter"); stage != request.parameters.end())
        result->stage_limiter(catalog.stage_limiters().create_configured(stage->second, request.parameters));
      else result->enable_stage_limiter(config.get<bool>("stage_limiter"));
      return result;
    }
    return std::make_unique<ScalarTransport>(request.mesh,
        [velocity](Vec3, double) { return velocity; }, diffusivity,
        ScalarTransport::Source{}, specified->conditions);
  };
  catalog.discretizations().add("scalar_fvm", [scalar_factory](const DiscretizationContext &request) {
    return scalar_factory(request, false);
  }, {capability(Capability::serial) | capability(Capability::scalar_projection) |
      capability(Capability::stable_step), 0, "scalar_cell", {}});
  ModuleMetadata dg{capability(Capability::serial) | capability(Capability::stable_step) |
                        capability(Capability::stage_callback) | capability(Capability::scalar_projection),
                    0, "scalar_modal", {"dg_order"}};
  dg.config_defaults["dg_order"] = "1";
  dg.config_validators["dg_order"] = [](std::string_view p) {
    return !p.empty() && p.size() <= 3 && p.front() != '0' && p.find_first_not_of("0123456789") == p.npos &&
           std::stoi(std::string(p)) <= 128;
  };
  dg.provides_tags.insert("flotelle.vertex_limiting");
  dg.restart_version = "2";
  catalog.discretizations().add("scalar_dg", [scalar_factory](const DiscretizationContext &request) {
    return scalar_factory(request, true);
  }, dg);
  const auto stable = capability(Capability::stable_step);
  auto explicit_step = [&](const char *name, IntegratorKind kind, ModuleMetadata metadata) {
    metadata.provides |= host_modes;
    catalog.time_steppers().add(name, [kind] { return std::make_unique<TimeIntegrator>(kind); }, metadata);
  };
  explicit_step("explicit_euler", IntegratorKind::explicit_euler, {0, stable});
  explicit_step("euler", IntegratorKind::explicit_euler, {0, stable});
  explicit_step("rk2", IntegratorKind::rk2, {0, stable});
  explicit_step("ssp_rk3", IntegratorKind::ssp_rk3, {capability(Capability::stage_callback), stable});
  explicit_step("pseudo_time", IntegratorKind::pseudo_time, {0, stable});
  explicit_step("local_time", IntegratorKind::local_time, {0, capability(Capability::local_step)});
  ModuleMetadata implicit{0, stable};
  implicit.config_defaults = {{"nonlinear_solver", "newton"}};
  implicit.select("nonlinear_solver", catalog.nonlinear_solvers());
  auto solver = [&catalog](const CaseParameters &config) {
    require_compatible({capability(Capability::matrix_free) | capability(Capability::serial) |
                         capability(Capability::fixed_point)},
                       catalog.nonlinear_solvers().metadata(config.at("nonlinear_solver")), config.at("nonlinear_solver"));
    return catalog.nonlinear_solvers().create_configured(config.at("nonlinear_solver"), config);
  };
  catalog.time_steppers().add_configured("sdirk2", [solver](const CaseParameters &config) {
    return std::make_unique<DirkIntegrator>(DirkTableau::sdirk2(), NonlinearOptions{}, solver(config));
  }, implicit);
  catalog.time_steppers().add_configured("backward_euler", [solver](const CaseParameters &config) {
    return std::make_unique<TimeIntegrator>(IntegratorKind::backward_euler, solver(config));
  }, implicit);
  implicit.needs |= capability(Capability::history);
  catalog.time_steppers().add_configured("bdf2", [solver](const CaseParameters &config) {
    return std::make_unique<TimeIntegrator>(IntegratorKind::bdf2, solver(config));
  }, implicit);
  const auto linear = capability(Capability::serial) | capability(Capability::assembled) |
                      capability(Capability::matrix_free);
  const auto flexible =
      linear | capability(Capability::device) | capability(Capability::variable_preconditioner);
  catalog.linear_solvers().add("cg", [] { return std::make_unique<BuiltinLinearSolver>(
      [](const auto &op, auto rhs, auto solution, const auto &preconditioner, double tolerance, Index limit) {
        return cg(op, rhs, solution, preconditioner, tolerance, limit);
      }); }, {linear, capability(Capability::spd)});
  catalog.linear_solvers().add("gmres", [] { return std::make_unique<BuiltinLinearSolver>(
      [](const auto &op, auto rhs, auto solution, const auto &preconditioner, double tolerance, Index limit) {
        return gmres(op, rhs, solution, preconditioner, tolerance, limit);
      }); }, {flexible});
  catalog.linear_solvers().add("fgmres", [] { return std::make_unique<BuiltinLinearSolver>(
      [](const auto &op, auto rhs, auto solution, const auto &preconditioner, double tolerance, Index limit) {
        return fgmres(op, rhs, solution, preconditioner, tolerance, limit);
      }); }, {flexible});
  catalog.linear_solvers().add("bicgstab", [] { return std::make_unique<BuiltinLinearSolver>(
      [](const auto &op, auto rhs, auto solution, const auto &preconditioner, double tolerance, Index limit) {
        return bicgstab(op, rhs, solution, preconditioner, tolerance, limit);
      }); }, {linear});
  auto assembled = [&catalog](const char *name, auto factory, CapabilitySet extra = 0) {
    catalog.preconditioners().add(name, assembled_factory(std::move(factory)),
        {capability(Capability::serial) | extra, capability(Capability::assembled)});
  };
  for (const auto &entry : local_methods())
    catalog.preconditioners().add(entry.name, entry.factory, entry.metadata);
  ModuleMetadata richardson{capability(Capability::serial) | capability(Capability::matrix_free)};
  richardson.config_defaults = {{"richardson_damping", "1"}};
  auto damping = [](std::string_view text) {
    double value = 0;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(value) ? value : 0.;
  };
  richardson.config_validators["richardson_damping"] = [damping](auto text) { return damping(text) > 0; };
  catalog.preconditioners().add_configured("richardson", [damping](const CaseParameters &options,
      const LinearOperator &op, const Configuration &) {
    return std::make_unique<RichardsonPreconditioner>(op, damping(options.at("richardson_damping")));
  }, richardson);
  assembled(
      "additive_schwarz", [](const SparseMatrix &matrix, const Configuration &config) {
        Index block = static_cast<Index>(config.get<std::int64_t>("block_size"));
        std::vector<std::vector<Index>> subdomains;
        for (Index start = 0; start < matrix.n; start += block) {
          std::vector<Index> indices;
          for (Index i = start; i < std::min(start + block, matrix.n); ++i)
            indices.push_back(i);
          subdomains.push_back(std::move(indices));
        }
        return std::make_unique<AdditiveSchwarz>(matrix, std::move(subdomains));
      });
  assembled("amg", [](const SparseMatrix &matrix, const Configuration &config) {
    AggregationOptions options;
    options.max_levels = static_cast<Index>(config.get<std::int64_t>("max_levels"));
    options.coarse_size = static_cast<Index>(config.get<std::int64_t>("coarse_size"));
    options.smoothing_steps = static_cast<Index>(config.get<std::int64_t>("smoothing_steps"));
    options.strength = config.get<double>("strength");
    options.block_size = static_cast<Index>(config.get<std::int64_t>("block_size"));
    return std::make_unique<Multigrid>(make_algebraic_multigrid(matrix, options));
  }, capability(Capability::block));
  assembled("multigrid", [](const SparseMatrix &matrix, const Configuration &config) {
    return std::make_unique<Multigrid>(make_cartesian_multigrid(
        matrix, static_cast<Index>(config.get<std::int64_t>("nx")),
        static_cast<Index>(config.get<std::int64_t>("ny")),
        static_cast<Index>(config.get<std::int64_t>("nz")),
        static_cast<Index>(config.get<std::int64_t>("max_levels")),
        static_cast<Index>(config.get<std::int64_t>("smoothing_steps"))));
  });
  catalog.preconditioners().add(
      "frozen_wave",
      [](const LinearOperator &op, const Configuration &) {
        return std::make_unique<EulerPreconditioner>(op.linearization());
      },
      {capability(Capability::serial), capability(Capability::block), "euler_conservative"});
  ModuleMetadata newton_options;
  newton_options.config_defaults = {{"linear_solver", "gmres"}, {"preconditioner", "identity"}};
  newton_options.select("linear_solver", catalog.linear_solvers());
  newton_options.select("preconditioner", catalog.preconditioners());
  catalog.nonlinear_solvers().add_configured("newton", [&catalog](const CaseParameters &options) {
    const auto &name = options.at("linear_solver");
    auto system = capability(Capability::serial) | capability(Capability::matrix_free);
    ModuleMetadata description{system};
    if (options.contains("case") || options.contains("discretization")) {
      auto space = options.contains("case") ? catalog.cases().describe(options.at("case"), options)
                                            : catalog.discretizations().describe(options.at("discretization"), options);
      description.provides |= space.provides & capability(Capability::block);
      description.state_layout = space.state_layout;
      description.provides_tags = space.provides_tags;
    }
    auto issue = linear_compatibility_issue(catalog, description, name, options.at("preconditioner"), options);
    if (!issue.empty()) throw Error(issue);
    auto prepare = [factories = catalog.preconditioners(), options](const LinearOperator &jacobian) {
      return factories.create_configured(options.at("preconditioner"), options, jacobian, make_preconditioner_configuration());
    };
    return std::make_unique<BuiltinNonlinearSolver>(newton, catalog.linear_solvers().create_configured(name, options),
                                                   std::move(prepare));
  }, newton_options);
  catalog.nonlinear_solvers().add("picard", [] { return std::make_unique<BuiltinNonlinearSolver>(picard); },
                                   {0, capability(Capability::fixed_point)});
  catalog.transfers().add("nearest_cell", [](const Mesh &source, const Mesh &target) {
    return std::make_unique<NearestCellTransfer>(source, target);
  });
  catalog.transfers().add("conservative_cell", [](const Mesh &source, const Mesh &target) {
    return std::make_unique<ConservativeCellTransfer>(source, target);
  });
  catalog.transfers().add("conservative_cartesian", [](const Mesh &source, const Mesh &target) {
    return std::make_unique<ConservativeCartesianTransfer>(source, target);
  });
  catalog.transfers().add_configured("conservative_interface", [](const CaseParameters &config,
      const Mesh &source, const Mesh &target) {
    if (!config.contains("source_boundary") || !config.contains("target_boundary"))
      throw Error("interface transfer requires source_boundary and target_boundary");
    return std::make_unique<ConservativeInterfaceTransfer>(source, config.at("source_boundary"),
                                                            target, config.at("target_boundary"));
  }, {0, 0, {}, {"source_boundary", "target_boundary"}});
  catalog.coupling_algorithms().add("partitioned", [] { return std::make_unique<PartitionedCoupling>(); });
  catalog.mesh_formats().add("gmsh", [] { return std::make_unique<GmshMeshFormat>(); });
  catalog.bind_mesh_extension(".msh", "gmsh");
#ifdef FLOTELLE_USE_CGNS
  catalog.mesh_formats().add("cgns", [] { return std::make_unique<CgnsMeshFormat>(); });
  catalog.bind_mesh_extension(".cgns", "cgns");
  catalog.bind_mesh_extension(".cgn", "cgns");
#endif
  archive_formats([&](const char *name, auto extensions, auto create) {
    catalog.archives().add(name, create);
    for (auto suffix : extensions) catalog.bind_archive_extension(suffix, name);
  });
}
} // namespace flotelle
