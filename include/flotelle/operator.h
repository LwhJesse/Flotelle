// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>

namespace flotelle {
struct SpatialOperator {
  virtual ~SpatialOperator() = default;
  virtual Index required_ghost_layers() const { return 0; }
  virtual Index size() const = 0;
  virtual void residual(std::span<const double> state, double time, std::span<double> out) const = 0;
  virtual void after_stage(std::span<double>, double) const {}
};
struct DeviceBackend;
// Residual arguments are spans in this backend's device memory.
struct DeviceSpatialOperator : SpatialOperator {
  virtual DeviceBackend &backend() const = 0;
};
struct LocalTimeStep {
  virtual ~LocalTimeStep() = default;
  virtual void local_update(std::span<double> state, std::span<const double> residual, double cfl) const = 0;
};
// A composable local update uses one explicit increment per cell.
struct CellTimeSteps : LocalTimeStep {
  virtual Vector local_steps(std::span<const double> state, double cfl) const = 0;
};
struct StableTimeStep {
  virtual ~StableTimeStep() = default;
  virtual double stable_step(std::span<const double> state, double cfl) const = 0;
};
class CompositeOperator final : public SpatialOperator {
public:
  void add(std::shared_ptr<const SpatialOperator> op) {
    if (!parts_.empty() && op->size() != size())
      throw Error("operator size mismatch");
    parts_.push_back(std::move(op));
  }
  Index required_ghost_layers() const override {
    Index layers = 0;
    for (auto &part : parts_) layers = std::max(layers, part->required_ghost_layers());
    return layers;
  }
  Index size() const override { return parts_.empty() ? 0 : parts_.front()->size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override {
    std::fill(out.begin(), out.end(), 0);
    std::vector<double> work(out.size());
    for (auto &op : parts_) {
      op->residual(state, time, work);
      for (Index i = 0; i < out.size(); ++i)
        out[i] += work[i];
    }
  }

private:
  std::vector<std::shared_ptr<const SpatialOperator>> parts_;
};
class BlockSpatialOperator final : public SpatialOperator {
public:
  using Residual =
      std::function<void(std::span<const double> state, double time, std::span<double> block_out)>;
  Index add_block(Index block_size, Residual residual) {
    if (block_size == 0 || !residual)
      throw Error("invalid block operator");
    Index id = blocks_.size();
    offsets_.push_back(total_);
    total_ += block_size;
    blocks_.push_back(std::move(residual));
    return id;
  }
  Index size() const override { return total_; }
  Index offset(Index block) const { return offsets_.at(block); }
  Index blocks() const { return blocks_.size(); }
  void residual(std::span<const double> state, double time, std::span<double> out) const override {
    if (state.size() != total_ || out.size() != total_)
      throw Error("block operator state size mismatch");
    std::fill(out.begin(), out.end(), 0);
    for (Index i = 0; i < blocks_.size(); ++i) {
      Index end = i + 1 == blocks_.size() ? total_ : offsets_[i + 1];
      blocks_[i](state, time, out.subspan(offsets_[i], end - offsets_[i]));
    }
  }

private:
  Index total_ = 0;
  std::vector<Index> offsets_;
  std::vector<Residual> blocks_;
};
} // namespace flotelle
