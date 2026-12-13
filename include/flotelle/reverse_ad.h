// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/ad.h>
#include <limits>

namespace flotelle {
class ReverseTape;
class ReverseScalar {
public:
  ReverseScalar() = default;
  ReverseScalar(double value) : value_(value) {}
  double value() const { return value_; }
  bool active() const { return tape_ != nullptr; }
  ReverseTape *tape() const { return tape_; }
  Index node() const { return node_; }

private:
  friend class ReverseTape;
  ReverseScalar(double value, ReverseTape *tape, Index node) : value_(value), tape_(tape), node_(node) {}
  double value_ = 0;
  ReverseTape *tape_ = nullptr;
  Index node_ = 0;
};
class ReverseTape {
public:
  struct Parent {
    Index node;
    double derivative;
  };
  ReverseScalar variable(double value) { return record(value, {}); }
  ReverseScalar record(double value, std::vector<Parent> parents) {
    Index node = nodes_.size();
    nodes_.push_back({value, 0, std::move(parents)});
    return ReverseScalar(value, this, node);
  }
  Vector gradient(ReverseScalar output, std::span<const ReverseScalar> inputs) {
    if (!output.active() || output.tape() != this)
      throw Error("reverse AD output does not belong to tape");
    const double weight = 1;
    return pullback({&output, 1}, {&weight, 1}, inputs);
  }
  Vector pullback(std::span<const ReverseScalar> outputs, std::span<const double> weights,
                  std::span<const ReverseScalar> inputs) {
    if (outputs.size() != weights.size())
      throw Error("reverse AD seed size mismatch");
    for (auto &node : nodes_)
      node.adjoint = 0;
    for (Index index = 0; index < outputs.size(); ++index) {
      auto output = outputs[index];
      if (!output.active())
        continue;
      if (output.tape() != this)
        throw Error("reverse AD output belongs to another tape");
      nodes_.at(output.node()).adjoint += weights[index];
    }
    for (Index index = nodes_.size(); index-- > 0;)
      for (const Parent &parent : nodes_[index].parents)
        nodes_[parent.node].adjoint += nodes_[index].adjoint * parent.derivative;
    Vector result(inputs.size(), 0);
    for (Index i = 0; i < inputs.size(); ++i) {
      if (inputs[i].active()) {
        if (inputs[i].tape() != this)
          throw Error("reverse AD input belongs to another tape");
        result[i] = nodes_.at(inputs[i].node()).adjoint;
      }
    }
    return result;
  }

private:
  struct Node {
    double value, adjoint;
    std::vector<Parent> parents;
  };
  std::vector<Node> nodes_;
};
inline ReverseTape *common_tape(ReverseScalar a, ReverseScalar b) {
  if (a.active() && b.active() && a.tape() != b.tape())
    throw Error("reverse AD tapes differ");
  return a.active() ? a.tape() : b.tape();
}
inline ReverseScalar operator+(ReverseScalar a, ReverseScalar b) {
  auto *tape = common_tape(a, b);
  if (!tape)
    return a.value() + b.value();
  std::vector<ReverseTape::Parent> parents;
  if (a.active())
    parents.push_back({a.node(), 1});
  if (b.active())
    parents.push_back({b.node(), 1});
  return tape->record(a.value() + b.value(), std::move(parents));
}
inline ReverseScalar operator-(ReverseScalar a, ReverseScalar b) {
  auto *tape = common_tape(a, b);
  if (!tape)
    return a.value() - b.value();
  std::vector<ReverseTape::Parent> parents;
  if (a.active())
    parents.push_back({a.node(), 1});
  if (b.active())
    parents.push_back({b.node(), -1});
  return tape->record(a.value() - b.value(), std::move(parents));
}
inline ReverseScalar operator*(ReverseScalar a, ReverseScalar b) {
  auto *tape = common_tape(a, b);
  if (!tape)
    return a.value() * b.value();
  std::vector<ReverseTape::Parent> parents;
  if (a.active())
    parents.push_back({a.node(), b.value()});
  if (b.active())
    parents.push_back({b.node(), a.value()});
  return tape->record(a.value() * b.value(), std::move(parents));
}
inline ReverseScalar operator/(ReverseScalar a, ReverseScalar b) {
  if (b.value() == 0)
    throw Error("reverse AD division by zero");
  auto *tape = common_tape(a, b);
  if (!tape)
    return a.value() / b.value();
  std::vector<ReverseTape::Parent> parents;
  if (a.active())
    parents.push_back({a.node(), 1 / b.value()});
  if (b.active())
    parents.push_back({b.node(), -a.value() / (b.value() * b.value())});
  return tape->record(a.value() / b.value(), std::move(parents));
}
inline ReverseScalar sqrt(ReverseScalar a) {
  if (a.value() <= 0)
    throw Error("reverse AD square root domain error");
  double value = std::sqrt(a.value());
  if (!a.active())
    return value;
  return a.tape()->record(value, {{a.node(), 0.5 / value}});
}
inline std::vector<Vector> euler_flux_reverse_jacobian(std::span<const double> state, double gamma,
                                                       Vec3 normal, int dimension) {
  ReverseTape tape;
  std::vector<ReverseScalar> variables;
  variables.reserve(state.size());
  for (double value : state)
    variables.push_back(tape.variable(value));
  auto flux = euler_flux_generic<ReverseScalar>(variables, gamma, normal, dimension);
  std::vector<Vector> jacobian;
  jacobian.reserve(flux.size());
  for (auto component : flux)
    jacobian.push_back(tape.gradient(component, variables));
  return jacobian;
}
} // namespace flotelle
