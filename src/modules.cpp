// SPDX-License-Identifier: MIT
#include <cstring>
#include <dlfcn.h>
#include <flotelle/modules.h>
#include <filesystem>
#include <fstream>
#include <bit>


namespace flotelle {
Error::~Error() = default;
std::string compatibility_issue(const ModuleMetadata &provider, const ModuleMetadata &consumer) {
  constexpr const char *names[]{"serial", "distributed", "assembled", "matrix_free", "spd",
      "variable_preconditioner", "block", "moving_mesh", "stable_step", "local_step", "history",
      "stage_callback", "viscous", "device", "differentiable", "calorically_perfect", "scalar_projection", "fixed_point"};
  if (auto missing = consumer.needs & ~provider.provides) {
    auto bit = static_cast<Index>(std::countr_zero(missing));
    return "missing capability: " + (bit < std::size(names) ? std::string(names[bit]) : std::to_string(bit));
  }
  for (const auto &tag : consumer.needs_tags)
    if (!provider.provides_tags.contains(tag)) return "missing capability: " + tag;
  if (!consumer.state_layout.empty() && consumer.state_layout != provider.state_layout)
    return "state layout mismatch: expected " + consumer.state_layout + ", got " +
           (provider.state_layout.empty() ? "unspecified" : provider.state_layout);
  return {};
}
void require_compatible(const ModuleMetadata &provider, const ModuleMetadata &consumer,
                        const std::string &selection) {
  if (auto issue = compatibility_issue(provider, consumer); !issue.empty())
    throw Error(selection + ": " + issue);
}
void save_checkpoint(const ModuleCatalog &catalog, const std::string &path, const Checkpoint &checkpoint) {
  catalog.archives().create(catalog.archive_format(path))->write(path, checkpoint);
}
Checkpoint load_checkpoint(const ModuleCatalog &catalog, const std::string &path) {
  return catalog.archives().create(catalog.archive_format(path))->read(path);
}
std::string linear_compatibility_issue(const ModuleCatalog &catalog, const ModuleMetadata &system,
                                       const std::string &solver, const std::string &preconditioner,
                                       const CaseParameters &options) {
  try {
    auto method = catalog.linear_solvers().describe(solver, options);
    auto conditioner = catalog.preconditioners().describe(preconditioner, options);
    require_compatible(system, method, solver);
    require_compatible(system, conditioner, preconditioner);
    auto runtime = capability(Capability::serial) | capability(Capability::distributed) | capability(Capability::device);
    require_compatible(conditioner, {0, system.provides & runtime}, preconditioner);
    auto execution = capability(Capability::assembled) | capability(Capability::matrix_free) |
                     capability(Capability::serial) | capability(Capability::distributed) | capability(Capability::device);
    require_compatible(method, {0, (system.provides & execution) |
        (conditioner.provides & capability(Capability::variable_preconditioner))}, solver);
  } catch (const Error &error) { return error.what(); }
  return {};
}
struct NativeLibrary {
  void *handle;
  std::string identity;
  explicit NativeLibrary(const std::string &path) {
    // Exceptions, RTTI, copied callbacks and weak control blocks can escape every owner.
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    handle = dlopen(path.c_str(), flags);
    if (!handle) throw Error("cannot load plugin: " + std::string(dlerror()));
  }
  ~NativeLibrary() {
#ifdef RTLD_NODELETE
    dlclose(handle);
#endif
    // Without NODELETE, retain the loader reference for the life of the process.
  }
  NativeLibrary(const NativeLibrary &) = delete;
  NativeLibrary &operator=(const NativeLibrary &) = delete;
};
std::vector<std::string> ModuleCatalog::plugin_identities() const {
  std::vector<std::string> result;
  for (const auto &library : *libraries_) result.push_back(library->identity);
  return result;
}
std::string ModuleCatalog::mesh_format(const std::string &path) const {
  auto extension = std::filesystem::path(path).extension().string();
  auto found = mesh_extensions_.find(extension);
  return found == mesh_extensions_.end() ? mesh_extensions_.at("") : found->second;
}
std::string ModuleCatalog::archive_format(const std::string &path) const {
  auto extension = std::filesystem::path(path).extension().string();
  auto found = archive_extensions_.find(extension);
  return found == archive_extensions_.end() ? archive_extensions_.at("") : found->second;
}
PluginHost::PluginHost() : catalog_(std::make_unique<ModuleCatalog>()) {
  register_builtin_modules(*catalog_);
}
PluginHost::~PluginHost() = default;
void PluginHost::load_library(const std::string &path) {
  auto library = std::make_shared<NativeLibrary>(path);
  void *symbol = dlsym(library->handle, "flotelle_plugin_init_v1");
  if (!symbol) {
    throw Error("plugin has no flotelle_plugin_init_v1 entry point: " + path);
  }
  static_assert(sizeof(symbol) == sizeof(PluginInit));
  PluginInit init = nullptr;
  std::memcpy(&init, &symbol, sizeof symbol);
  PluginDescriptor descriptor{};
  try { descriptor = init(); }
  catch (const std::exception &error) { throw Error("plugin initialization failed: " + path + ": " + error.what()); }
  catch (...) { throw Error("plugin initialization failed: " + path); }
  if (descriptor.api_version != plugin_api_version || descriptor.sdk_abi != plugin_catalog_sdk_abi() ||
      !descriptor.register_modules) {
    throw Error("plugin API or C++ SDK ABI is incompatible: " + path +
                " (API " + std::to_string(descriptor.api_version) + "/" +
                std::to_string(plugin_api_version) + ", SDK " +
                std::to_string(descriptor.sdk_abi) + "/" +
                std::to_string(plugin_catalog_sdk_abi()) + ")");
  }
  Dl_info info{};
  std::ifstream binary(dladdr(symbol, &info) && info.dli_fname ? info.dli_fname : path, std::ios::binary);
  std::uint64_t hash = 14695981039346656037ull;
  char buffer[8192];
  while (binary) {
    binary.read(buffer, sizeof buffer);
    for (std::streamsize i = 0; i < binary.gcount(); ++i)
      hash = (hash ^ static_cast<unsigned char>(buffer[i])) * 1099511628211ull;
  }
  if (!binary.eof() || binary.bad()) throw Error("cannot fingerprint plugin: " + path);
  library->identity = std::to_string(descriptor.api_version) + "/" + std::to_string(descriptor.sdk_abi) +
                      "/" + std::to_string(hash);
  ModuleCatalog backup(*catalog_);
  std::vector<std::function<void()>> restore;
  for (auto &[key, extension] : catalog_->extensions_) restore.push_back(extension.snapshot());
  catalog_->libraries_->push_back(library);
  auto rollback = [&] {
    for (auto &action : restore) action();
    *catalog_ = std::move(backup);
    catalog_->libraries_->pop_back();
  };
  try {
    descriptor.register_modules(*catalog_);
  } catch (const std::exception &error) {
    rollback();
    throw Error("plugin registration failed: " + path + ": " + error.what());
  } catch (...) {
    rollback();
    throw Error("plugin registration failed: " + path);
  }
}
} // namespace flotelle
