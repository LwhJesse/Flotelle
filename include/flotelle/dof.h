// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/field.h>
#include <flotelle/linear_operator.h>
#include <optional>

namespace flotelle {
struct DofExpansion {
  std::map<Index, double> free; // Natural root indices.
  double offset = 0;
};
struct DofMap {
  Location location = Location::cell;
  Index entities = 0, components = 0, per_component = 1;
  std::vector<Index> ordering;                     // Optional permutation from natural to algebraic index.
  std::vector<std::optional<Index>> masters;       // Optional constrained/periodic master.
  std::vector<std::optional<double>> fixed_values; // Optional prescribed value per natural DOF.
  std::map<Index, std::map<Index, double>> interpolation;
  std::vector<DofExpansion> expansion() const;
  Index size() const { return entities * components * per_component; }
  Index natural_index(Index entity, Index component, Index local = 0) const {
    if (entity >= entities || component >= components || local >= per_component)
      throw Error("DOF out of range");
    return (entity * components + component) * per_component + local;
  }
  Index index(Index entity, Index component, Index local = 0) const {
    Index n = natural_index(entity, component, local);
    Index hops = 0;
    while (!masters.empty() && masters.at(n)) {
      n = *masters[n];
      if (++hops > size())
        throw Error("cyclic DOF masters");
    }
    if (interpolation.contains(n))
      throw Error("interpolated DOF has no single index");
    return ordering.empty() ? n : ordering.at(n);
  }
  std::optional<double> fixed_value(Index entity, Index component, Index local = 0) const {
    Index n = natural_index(entity, component, local);
    if (fixed_values.empty())
      return {};
    return fixed_values.at(n);
  }
  void validate() const {
    if (!interpolation.empty())
      expansion();
    else
      validate_layout();
  }
  void validate_layout() const {
    if (!ordering.empty()) {
      if (ordering.size() != size())
        throw Error("invalid DOF permutation size");
      auto sorted = ordering;
      std::sort(sorted.begin(), sorted.end());
      for (Index i = 0; i < sorted.size(); ++i)
        if (sorted[i] != i)
          throw Error("invalid DOF permutation");
    }
    if (!masters.empty()) {
      if (masters.size() != size())
        throw Error("invalid DOF constraints");
      for (const auto &master : masters)
        if (master && *master >= size())
          throw Error("invalid DOF master");
      for (Index i = 0; i < size(); ++i) {
        Index n = i, hops = 0;
        while (masters[n]) {
          n = *masters[n];
          if (++hops > size())
            throw Error("cyclic DOF masters");
        }
      }
    }
    if (!fixed_values.empty() && fixed_values.size() != size())
      throw Error("invalid fixed DOF values");
    for (const auto &value : fixed_values)
      if (value && !std::isfinite(*value))
        throw Error("nonfinite fixed DOF value");
  }
};
class MixedDofMap {
public:
  Index add(std::string name, DofMap block) {
    block.validate();
    if (name.empty() || names_.contains(name))
      throw Error("empty or duplicate mixed DOF block name");
    Index id = blocks_.size();
    names_.emplace(std::move(name), id);
    offsets_.push_back(total_);
    total_ += block.size();
    blocks_.push_back(std::move(block));
    return id;
  }
  Index size() const { return total_; }
  Index blocks() const { return blocks_.size(); }
  Index offset(Index block) const { return offsets_.at(block); }
  const DofMap &at(Index block) const { return blocks_.at(block); }
  const DofMap &at(const std::string &name) const { return blocks_.at(names_.at(name)); }
  Index index(Index block, Index entity, Index component, Index local = 0) const {
    return offset(block) + at(block).index(entity, component, local);
  }

private:
  Index total_ = 0;
  std::vector<DofMap> blocks_;
  std::vector<Index> offsets_;
  std::map<std::string, Index> names_;
};
std::pair<SparseMatrix, Vector> constrain_system(const SparseMatrix &natural_matrix,
                                                 std::span<const double> natural_rhs, const DofMap &dof);
Vector expand_dof_solution(std::span<const double> algebraic, const DofMap &dof);
} // namespace flotelle
