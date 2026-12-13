// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <flotelle/core.h>
#include <map>
#include <set>

namespace flotelle {
enum class Location { vertex, edge, face, cell, quadrature, element_node };
enum class FieldRole { primary, derived, auxiliary };
enum class DataLayout { aos, soa };
template <class Scalar> class FieldSlice {
public:
  FieldSlice(Scalar *data, Index count, Index stride) : data_(data), count_(count), stride_(stride) {}
  Index size() const { return count_; }
  Scalar &operator[](Index index) const {
    if (index >= count_)
      throw Error("field slice index out of range");
    return data_[index * stride_];
  }

private:
  Scalar *data_;
  Index count_, stride_;
};
template <class Scalar> class FieldView {
public:
  FieldView(Scalar *data, Index entities, Index components, DataLayout layout)
      : data_(data), entities_(entities), components_(components),
        entity_stride_(layout == DataLayout::aos ? components : 1),
        component_stride_(layout == DataLayout::aos ? 1 : entities) {}
  Index entities() const { return entities_; }
  Index components() const { return components_; }
  Scalar &operator()(Index entity, Index component) const {
    if (entity >= entities_ || component >= components_)
      throw Error("field view index out of range");
    return data_[entity * entity_stride_ + component * component_stride_];
  }
  FieldSlice<Scalar> slice(Index component) const {
    if (component >= components_)
      throw Error("field component out of range");
    return {data_ + component * component_stride_, entities_, entity_stride_};
  }

private:
  Scalar *data_;
  Index entities_, components_, entity_stride_, component_stride_;
};
template <class Scalar = double> class Field {
public:
  Field(std::string name, Location where, FieldRole role, Index entities, Index components, Index levels = 1,
        DataLayout layout = DataLayout::aos)
      : name_(std::move(name)), where_(where), role_(role), entities_(entities), components_(components),
        layout_(layout), levels_(levels, std::vector<Scalar>(entities * components)) {
    if (components == 0 || levels == 0)
      throw Error("field needs components and time levels");
  }
  const std::string &name() const { return name_; }
  Location location() const { return where_; }
  FieldRole role() const { return role_; }
  Index entities() const { return entities_; }
  Index components() const { return components_; }
  Index time_levels() const { return levels_.size(); }
  DataLayout layout() const { return layout_; }
  Scalar &value(Index entity, Index component, Index level = 0) {
    return levels_.at(level).at(offset(entity, component));
  }
  const Scalar &value(Index entity, Index component, Index level = 0) const {
    return levels_.at(level).at(offset(entity, component));
  }
  std::span<Scalar> entity(Index i, Index level = 0) {
    if (layout_ != DataLayout::aos)
      throw Error("SoA entity is not contiguous");
    return {levels_.at(level).data() + i * components_, components_};
  }
  std::span<const Scalar> entity(Index i, Index level = 0) const {
    if (layout_ != DataLayout::aos)
      throw Error("SoA entity is not contiguous");
    return {levels_.at(level).data() + i * components_, components_};
  }
  std::span<Scalar> values(Index level = 0) { return levels_.at(level); }
  std::span<const Scalar> values(Index level = 0) const { return levels_.at(level); }
  FieldView<Scalar> view(Index level = 0) {
    return {levels_.at(level).data(), entities_, components_, layout_};
  }
  FieldView<const Scalar> view(Index level = 0) const {
    return {levels_.at(level).data(), entities_, components_, layout_};
  }
  void advance() {
    std::rotate(levels_.rbegin(), levels_.rbegin() + 1, levels_.rend());
    levels_[0] = levels_[1 % levels_.size()];
    ++version_;
  }
  void touch() { ++version_; }
  void replace_data(Field &&other) {
    if (name_ != other.name_ || where_ != other.where_ || role_ != other.role_ ||
        components_ != other.components_ || layout_ != other.layout_ || time_levels() != other.time_levels())
      throw Error("incompatible field replacement");
    entities_ = other.entities_;
    levels_ = std::move(other.levels_);
    touch();
  }
  Index version() const { return version_; }

private:
  Index offset(Index entity, Index component) const {
    if (entity >= entities_ || component >= components_)
      throw Error("field index out of range");
    return layout_ == DataLayout::aos ? entity * components_ + component : component * entities_ + entity;
  }
  std::string name_;
  Location where_;
  FieldRole role_;
  Index entities_, components_, version_ = 0;
  DataLayout layout_;
  std::vector<std::vector<Scalar>> levels_;
};
class FieldRegistry {
public:
  Field<double> &add(std::unique_ptr<Field<double>> field) {
    auto name = field->name();
    auto [it, inserted] = fields_.emplace(name, std::move(field));
    if (!inserted)
      throw Error("duplicate field: " + name);
    return *it->second;
  }
  Field<double> &at(const std::string &name) { return *fields_.at(name); }
  const Field<double> &at(const std::string &name) const { return *fields_.at(name); }
  const std::map<std::string, std::unique_ptr<Field<double>>> &all() const { return fields_; }
  Index size() const { return fields_.size(); }

private:
  std::map<std::string, std::unique_ptr<Field<double>>> fields_;
};
class DerivedFieldCache {
public:
  using Compute = std::function<void(FieldRegistry &)>;
  void register_field(std::string result, std::vector<std::string> dependencies, Compute compute) {
    if (!entries_.emplace(std::move(result), Entry{std::move(dependencies), std::move(compute), {}, false})
             .second)
      throw Error("duplicate derived field");
  }
  Field<double> &get(FieldRegistry &fields, const std::string &name) {
    std::set<std::string> visiting;
    return get_recursive(fields, name, visiting);
  }
  void invalidate(const std::string &name) { entries_.at(name).valid = false; }

private:
  Field<double> &get_recursive(FieldRegistry &fields, const std::string &name,
                               std::set<std::string> &visiting) {
    if (!visiting.insert(name).second)
      throw Error("cyclic derived field dependency");
    auto &entry = entries_.at(name);
    std::vector<Index> versions;
    for (auto &dependency : entry.dependencies) {
      if (entries_.contains(dependency))
        get_recursive(fields, dependency, visiting);
      versions.push_back(fields.at(dependency).version());
    }
    if (!entry.valid || versions != entry.versions) {
      entry.compute(fields);
      fields.at(name).touch();
      entry.versions = std::move(versions);
      entry.valid = true;
    }
    visiting.erase(name);
    return fields.at(name);
  }
  struct Entry {
    std::vector<std::string> dependencies;
    Compute compute;
    std::vector<Index> versions;
    bool valid;
  };
  std::map<std::string, Entry> entries_;
};
struct FieldTransfer {
  virtual ~FieldTransfer() = default;
  virtual void apply(const Field<double> &, Field<double> &) const = 0;
};
} // namespace flotelle
