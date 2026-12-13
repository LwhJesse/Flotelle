// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <flotelle/core.h>
#include <variant>

namespace flotelle {
using ConfigValue = std::variant<std::int64_t, double, bool, std::string>;
class Configuration {
public:
  void define(std::string name, ConfigValue default_value,
              std::function<bool(const ConfigValue &)> valid = {}) {
    if (valid && !valid(default_value))
      throw Error("configuration default out of range");
    if (!entries_.emplace(std::move(name), Entry{std::move(default_value), std::move(valid)}).second)
      throw Error("duplicate configuration key");
  }
  void set(const std::string &name, ConfigValue value) {
    auto &entry = entries_.at(name);
    if (value.index() != entry.value.index())
      throw Error("configuration type mismatch: " + name);
    if (entry.valid && !entry.valid(value))
      throw Error("configuration range error: " + name);
    entry.value = std::move(value);
  }
  template <class T> const T &get(const std::string &name) const {
    return std::get<T>(entries_.at(name).value);
  }
  bool contains(std::string_view name) const { return entries_.contains(std::string(name)); }

private:
  struct Entry {
    ConfigValue value;
    std::function<bool(const ConfigValue &)> valid;
  };
  std::unordered_map<std::string, Entry> entries_;
};
} // namespace flotelle
