#pragma once
#include <flotelle/core.h>
#include <map>
#include <set>

namespace flotelle {
using CaseParameters = std::map<std::string, std::string>;
enum class Capability : std::uint64_t {
  serial = 1ull << 0, distributed = 1ull << 1, assembled = 1ull << 2,
  matrix_free = 1ull << 3, spd = 1ull << 4, variable_preconditioner = 1ull << 5,
  block = 1ull << 6, moving_mesh = 1ull << 7, stable_step = 1ull << 8,
  local_step = 1ull << 9, history = 1ull << 10, stage_callback = 1ull << 11,
  viscous = 1ull << 12, device = 1ull << 13, differentiable = 1ull << 14,
  calorically_perfect = 1ull << 15, scalar_projection = 1ull << 16, fixed_point = 1ull << 17
};
using CapabilitySet = std::uint64_t;
constexpr CapabilitySet capability(Capability value) { return static_cast<CapabilitySet>(value); }
struct ModuleMetadata {
  std::set<std::string> provides_tags, needs_tags;
  void validate_tags() const {
    for (auto tags : {&provides_tags, &needs_tags})
      for (const auto &tag : *tags)
        if (tag.find('.') == tag.npos || tag.starts_with('.') || tag.ends_with('.') ||
            tag.find("..") != tag.npos ||
            tag.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != tag.npos)
          throw Error("invalid namespaced capability: " + tag);
  }
  CapabilitySet provides = 0;
  CapabilitySet needs = 0;
  std::string state_layout;
  std::string restart_version;
  std::vector<std::string> config_keys;
  std::map<std::string, std::string> config_defaults;
  std::map<std::string, std::function<bool(std::string_view)>> config_validators;
  using Lookup = std::function<const ModuleMetadata &(const std::string &)>;
  std::map<std::string, Lookup> dependencies;
  // Optional implementation selected by a combination of options. The returned
  // metadata is owned by the registry, like entries returned by Lookup.
  std::function<const ModuleMetadata *(const CaseParameters &)> specialization;
  // Multiple independently selected implementations, indexed by option name.
  using Selections = std::map<std::string, const ModuleMetadata *>;
  std::function<Selections(const CaseParameters &)> specializations;
  std::function<void(const CaseParameters &, ModuleMetadata &)> refine;
  void select(std::string key, const auto &registry) {
    dependencies.emplace(std::move(key), [&registry](const std::string &name) -> const ModuleMetadata & {
      return registry.metadata(name);
    });
  }
  ModuleMetadata(CapabilitySet offered = 0, CapabilitySet required = 0,
                 std::string layout = {}, std::vector<std::string> keys = {})
      : provides(offered), needs(required), state_layout(std::move(layout)),
        config_keys(std::move(keys)) {}
};
std::string compatibility_issue(const ModuleMetadata &provider, const ModuleMetadata &consumer);
void require_compatible(const ModuleMetadata &provider, const ModuleMetadata &consumer,
                        const std::string &selection);

struct NativeLibrary;
using LibrarySet = std::vector<std::shared_ptr<NativeLibrary>>;

template <class Base, class... Args> class Registry {
public:
  using Factory = std::function<std::unique_ptr<Base>(Args...)>;
  using ConfiguredFactory = std::function<std::unique_ptr<Base>(const CaseParameters &, Args...)>;
  explicit Registry(std::shared_ptr<LibrarySet> libraries = {}) : libraries_(std::move(libraries)) {}
  void add(std::string key, Factory factory, ModuleMetadata metadata = {}) {
    if (!factory) throw Error("empty factory: " + key);
    add_configured(std::move(key), [factory = std::move(factory)](const CaseParameters &, Args... args) {
      return factory(std::forward<Args>(args)...);
    }, std::move(metadata));
  }
  void add_configured(std::string key, ConfiguredFactory factory, ModuleMetadata metadata = {}) {
    if (key.empty() || !factory) throw Error("invalid module registration: " + key);
    metadata.validate_tags();
    if (!entries_.try_emplace(key, std::move(factory), std::move(metadata)).second)
      throw Error("duplicate module registration: " + key);
  }
  std::shared_ptr<Base> create(const std::string &key, Args... args) const {
    return create_configured(key, metadata(key).config_defaults, std::forward<Args>(args)...);
  }
  std::shared_ptr<Base> create_configured(const std::string &key, const CaseParameters &config, Args... args) const {
    auto instance = construct(key, config, std::forward<Args>(args)...);
    struct Owner {
      std::shared_ptr<LibrarySet> libraries;
      std::unique_ptr<Base> object;
    };
    auto pointer = instance.get();
    return {std::make_shared<Owner>(libraries_, std::move(instance)), pointer};
  }
  // For nested factories only. The outer registry retains library ownership.
  std::unique_ptr<Base> construct(const std::string &key, const CaseParameters &config, Args... args) const {
    const auto &selected = entry(key);
    auto settings = configured(selected.metadata, config);
    for (const auto &[name, valid] : selected.metadata.config_validators)
      if (auto found = settings.find(name); found != settings.end() && valid && !valid(found->second))
        throw Error(key + ": invalid option: " + name);
    auto instance = selected.factory(settings, std::forward<Args>(args)...);
    if (!instance) throw Error("null module: " + key);
    return instance;
  }
  bool contains(std::string_view key) const { return entries_.contains(std::string(key)); }
  const ModuleMetadata &metadata(const std::string &key) const { return entry(key).metadata; }
  ModuleMetadata describe(const std::string &key, const CaseParameters &config) const {
    auto description = metadata(key);
    if (description.refine) description.refine(configured(description, config), description);
    description.validate_tags();
    return description;
  }

private:
  static CaseParameters configured(const ModuleMetadata &metadata, const CaseParameters &config) {
    auto settings = metadata.config_defaults;
    for (const auto &[name, value] : config) settings.insert_or_assign(name, value);
    return settings;
  }
  struct Entry { ConfiguredFactory factory; ModuleMetadata metadata; };
  const Entry &entry(const std::string &key) const {
    auto found = entries_.find(key);
    if (found == entries_.end()) throw Error("unknown module: " + key);
    return found->second;
  }
  std::shared_ptr<LibrarySet> libraries_;
  std::unordered_map<std::string, Entry> entries_;
};
} // namespace flotelle
