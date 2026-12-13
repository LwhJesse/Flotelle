// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/kinematics.h>
#include <optional>

namespace flotelle {
struct ConstitutiveState {
  Vector internal_variables;
};
// Return stress conjugate to the displacement gradient. Mutate only the trial copy.
struct ConstitutiveModel {
  virtual ~ConstitutiveModel() = default;
  virtual Tensor3 response(const Kinematics &, double dt, ConstitutiveState &) const = 0;
  virtual std::string stress_name() const { return "stress"; }
  virtual std::pair<std::string, Index> history_layout() const { return {}; }
  virtual void validate_history(std::span<const double>) const {}
  virtual bool linear_elastic() const { return false; }
};
struct SmallStrainModel : ConstitutiveModel {
  virtual Index stress_components(int dimension) const = 0;
  virtual void stress(std::span<const double>, std::span<double>, ConstitutiveState &) const = 0;
  Tensor3 response(const Kinematics &motion, double, ConstitutiveState &state) const override {
    auto e = motion.small_strain();
    std::array<double, 6> strain{e[0][0], e[1][1], e[2][2], e[0][1], e[1][2], e[2][0]}, s{};
    stress(strain, s, state);
    return {{{s[0], s[3], s[5]}, {s[3], s[1], s[4]}, {s[5], s[4], s[2]}}};
  }
};
class MaterialHistory {
public:
  explicit MaterialHistory(Index points) : committed_(points), trial_(points) {}
  const ConstitutiveState &at(Index point) const { return committed_.at(point); }
  ConstitutiveState &begin_trial(Index point) {
    auto &candidate = trial_.at(point);
    candidate = committed_[point];
    return *candidate;
  }
  void commit() {
    for (Index point = 0; point < committed_.size(); ++point)
      if (trial_[point]) {
        committed_[point] = std::move(*trial_[point]);
        trial_[point].reset();
      }
  }
  void rollback() {
    for (auto &candidate : trial_)
      candidate.reset();
  }

private:
  std::vector<ConstitutiveState> committed_;
  std::vector<std::optional<ConstitutiveState>> trial_;
};

} // namespace flotelle
