// SPDX-License-Identifier: MIT
#include <flotelle/auxiliary.h>

namespace flotelle {
bool AuxiliaryDependencies::contains(std::string_view name) const {
  for (Index index : allowed_)
    if (index < fields_.size() && fields_[index].name == name) return true;
  return false;
}
std::span<const double> AuxiliaryDependencies::field(std::string_view name) const {
  for (Index index : allowed_)
    if (index < fields_.size() && fields_[index].name == name) {
      const auto &field = fields_[index];
      Index width = field.entities * field.components;
      if (index >= offsets_.size() || offsets_[index] > state_.size() || width > state_.size() - offsets_[index])
        throw Error("auxiliary dependency layout mismatch");
      return state_.subspan(offsets_[index], width);
    }
  throw Error("undeclared auxiliary dependency: " + std::string(name));
}

AuxiliaryLayout::AuxiliaryLayout(std::shared_ptr<const SpatialOperator> op, Models models)
    : primary_(std::move(op)), models_(std::move(models)) {
  if (!primary_ || !primary_->size() || primary_->size() > Vector{}.max_size() || models_.empty())
    throw Error("invalid auxiliary system");
  offsets_.push_back(primary_->size());
  schema_ = std::to_string(primary_->size());
  std::set<std::string> names;
  for (Index i = 0; i < models_.size(); ++i) {
    if (!models_[i]) throw Error("null auxiliary model");
    Index width = 0;
    schema_ += "|";
    for (const auto &field : models_[i]->fields()) {
      if (field.name.empty() || !names.insert(field.name).second || !field.entities || !field.components ||
          field.entities > (Vector{}.max_size() - packed_size() - width) / field.components)
        throw Error("invalid or duplicate auxiliary field: " + field.name);
      field_offsets_.push_back(packed_size() + width);
      field_models_.push_back(i);
      width += field.entities * field.components;
      fields_.push_back(field);
      schema_ += std::to_string(field.name.size()) + ":" + field.name + ":" +
                 std::to_string(int(field.location)) + ":" + std::to_string(field.entities) + ":" +
                 std::to_string(field.components) + ",";
    }
    if (!width) throw Error("empty auxiliary block");
    offsets_.push_back(packed_size() + width);
  }
  std::map<std::string, Index> field_ids;
  for (Index i = 0; i < fields_.size(); ++i) field_ids.emplace(fields_[i].name, i);
  dependencies_.resize(models_.size());
  std::vector<std::set<Index>> providers(models_.size());
  std::vector<std::vector<Index>> consumers(models_.size());
  std::vector<Index> indegree(models_.size());
  for (Index model = 0; model < models_.size(); ++model) {
    std::set<Index> unique;
    for (const auto &name : models_[model]->dependencies()) {
      auto found = field_ids.find(name);
      if (found == field_ids.end()) throw Error("missing auxiliary dependency: " + name);
      Index provider = field_models_[found->second];
      if (provider == model) throw Error("auxiliary dependency must name another model: " + name);
      if (!unique.insert(found->second).second) throw Error("duplicate auxiliary dependency: " + name);
      dependencies_[model].push_back(found->second);
      providers[model].insert(provider);
    }
    indegree[model] = providers[model].size();
    for (Index provider : providers[model]) consumers[provider].push_back(model);
  }
  std::vector<Index> ready;
  for (Index model = 0; model < models_.size(); ++model) if (!indegree[model]) ready.push_back(model);
  for (Index cursor = 0; cursor < ready.size(); ++cursor) {
    Index provider = ready[cursor];
    initialization_order_.push_back(provider);
    for (Index consumer : consumers[provider]) if (!--indegree[consumer]) ready.push_back(consumer);
  }
  if (initialization_order_.size() != models_.size()) throw Error("cyclic auxiliary dependencies");
}
AuxiliarySystem::AuxiliarySystem(std::shared_ptr<const SpatialOperator> op, Models parts)
    : AuxiliaryLayout(std::move(op), std::move(parts)) {
  if (dynamic_cast<const DeviceSpatialOperator *>(primary_.get()))
    throw Error("missing device auxiliary kernels");
  blocks_.add_block(primary_->size(), [this](auto state, double time, auto out) {
    primary_residual(state, time, out);
    for (Index i = 0; i < models_.size(); ++i)
      models_[i]->add_primary_rate(view(i, state, time), out);
  });
  for (Index i = 0; i < models_.size(); ++i) {
    blocks_.add_block(offsets_[i + 1] - offsets_[i], [this, i](auto state, double time, auto out) {
      auto trial = view(i, state, time);
      models_[i]->residual(trial, out);
      models_[i]->add_source(trial, out);
    });
  }
}
Index AuxiliaryLayout::ghost_layers() const {
  Index layers = primary_->required_ghost_layers();
  for (auto &model : models_) layers = std::max(layers, model->required_ghost_layers());
  return layers;
}
std::span<const double> AuxiliaryLayout::primary_state(std::span<const double> state) const {
  if (state.size() != packed_size() || primary_->size() != offsets_.front())
    throw Error("auxiliary state size mismatch");
  return state.first(offsets_.front());
}
AuxiliaryState AuxiliaryLayout::view(Index i, std::span<const double> state, double time) const {
  if (i >= models_.size()) throw Error("invalid auxiliary block");
  return {primary_state(state), state.subspan(offsets_[i], offsets_[i + 1] - offsets_[i]),
          AuxiliaryDependencies(fields_, field_offsets_, dependencies_[i], state), time};
}
std::span<double> AuxiliaryLayout::block(Index i, std::span<double> state) const {
  return state.subspan(offsets_[i], offsets_[i + 1] - offsets_[i]);
}
Vector AuxiliaryLayout::initialize(Vector state) const {
  if (state.size() != offsets_.front()) throw Error("wrong primary initial state size");
  state.resize(packed_size());
  for (Index i : initialization_order_)
    models_[i]->initialize(view(i, state, 0), block(i, state));
  return state;
}
void AuxiliaryLayout::validate(std::span<const double> state) const {
  for (Index i = 0; i < models_.size(); ++i) {
    models_[i]->validate(view(i, state, 0));
  }
}
void AuxiliaryLayout::output(FieldRegistry &fields, std::span<const double> state) const {
  Index offset = primary_state(state).size();
  for (const auto &field : fields_) {
    auto data = std::make_unique<Field<>>(field.name, field.location, FieldRole::auxiliary,
                                          field.entities, field.components);
    auto values = state.subspan(offset, data->values().size());
    std::copy(values.begin(), values.end(), data->values().begin());
    fields.add(std::move(data));
    offset += values.size();
  }
}
void AuxiliarySystem::primary_residual(std::span<const double> state, double time, std::span<double> out) const {
  primary_->residual(primary_state(state), time, out);
}
void AuxiliarySystem::residual(std::span<const double> state, double time, std::span<double> out) const {
  blocks_.residual(state, time, out);
}
void AuxiliarySystem::after_stage(std::span<double> state, double time) const {
  auto base_size = primary_state(state).size();
  primary_->after_stage(state.first(base_size), time);
  Vector snapshot(state.begin(), state.end());
  for (Index i = 0; i < models_.size(); ++i)
    models_[i]->after_stage(view(i, snapshot, time), block(i, state));
}
double AuxiliaryLayout::stable_limit(std::span<const double> state, double cfl) const {
  auto provider = dynamic_cast<const StableTimeStep *>(primary_.get());
  if (!provider) throw Error("missing primary stable step provider");
  double step = provider->stable_step(primary_state(state), cfl);
  if (!(step > 0)) throw Error("invalid primary step limit");
  for (Index i = 0; i < models_.size(); ++i) {
    auto trial = view(i, state, 0);
    auto limit = models_[i]->step_limit(trial, cfl);
    if (!(limit > 0)) throw Error("invalid auxiliary step limit");
    step = std::min(step, limit);
    auto limits = models_[i]->local_limits(trial, cfl);
    for (double local : limits) {
      if (!(local > 0)) throw Error("invalid auxiliary local step");
      step = std::min(step, local);
    }
  }
  return step;
}
Vector AuxiliarySystem::combined_steps(std::span<const double> state, double cfl) const {
  auto base = primary_state(state);
  auto provider = dynamic_cast<const CellTimeSteps *>(&primary());
  if (!provider) throw Error("missing capability: primary cell timesteps");
  auto dt = provider->local_steps(base, cfl);
  if (dt.empty() || base.size() % dt.size()) throw Error("invalid primary local step layout");
  for (const auto &field : fields())
    if (field.location != Location::cell || field.entities != dt.size())
      throw Error("local_step requires cell fields");
  for (Index i = 0; i < models_.size(); ++i) {
    auto trial = view(i, state, 0);
    auto limits = models_[i]->local_limits(trial, cfl);
    double limit = models_[i]->step_limit(trial, cfl);
    if (!(limit > 0) || (!limits.empty() && limits.size() != dt.size()))
      throw Error("invalid auxiliary local step limits");
    for (Index c = 0; c < dt.size(); ++c) {
      if (!(dt[c] > 0) || (!limits.empty() && !(limits[c] > 0)))
        throw Error("invalid local step");
      dt[c] = std::min(dt[c], limits.empty() ? limit : std::min(limits[c], limit));
    }
  }
  check_finite(dt);
  return dt;
}
void AuxiliarySystem::update_cells(std::span<double> state, std::span<const double> rate, double cfl) const {
  if (rate.size() != size()) throw Error("local rate size mismatch");
  auto dt = combined_steps(state, cfl);
  Index offset = 0;
  auto update = [&](Index width) {
    for (double step : dt)
      for (Index q = 0; q < width; ++q, ++offset)
        state[offset] += step * rate[offset];
  };
  update(primary().size() / dt.size());
  for (const auto &field : fields()) update(field.components);
}
std::string auxiliary_kernel_key(const std::string &backend, const std::string &model) {
  if (backend.find('/') != backend.npos || model.find('/') != model.npos)
    throw Error("invalid device auxiliary key");
  return backend + "/" + model;
}
DeviceAuxiliarySystem::DeviceAuxiliarySystem(std::shared_ptr<const DeviceSpatialOperator> op,
                                             Models parts, Kernels kernels)
    : AuxiliaryLayout(std::move(op), std::move(parts)), kernels_(std::move(kernels)) {
  if (kernels_.size() != models_.size() || std::ranges::find(kernels_, nullptr) != kernels_.end())
    throw Error("missing device auxiliary kernels");
}
DeviceBackend &DeviceAuxiliarySystem::backend() const {
  return static_cast<const DeviceSpatialOperator &>(primary()).backend();
}
void DeviceAuxiliarySystem::residual(std::span<const double> state, double time, std::span<double> out) const {
  auto base = primary_state(state);
  if (out.size() != size()) throw Error("device rate size mismatch");
  auto rate = out.first(base.size());
  primary().residual(base, time, rate);
  for (Index i = 0; i < models_.size(); ++i)
    kernels_[i]->evaluate(view(i, state, time), block(i, out), rate);
}
void DeviceAuxiliarySystem::after_stage(std::span<double> state, double time) const {
  primary().after_stage(state.first(primary_state(state).size()), time);
  for (Index i = 0; i < models_.size(); ++i)
    kernels_[i]->after_stage(view(i, state, time), block(i, state));
}
} // namespace flotelle
