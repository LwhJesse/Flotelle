// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/modules.h>

namespace flotelle {
// Field-major state, entity-major within each field. A case opting into
// partitioned execution must accept an already prepared local mesh on restart.
struct CellStateLayout {
  using Fields = std::vector<std::pair<std::string, Index>>;
  virtual ~CellStateLayout() = default;
  virtual Fields cell_fields() const = 0;
};
#ifdef FLOTELLE_USE_MPI
using LocalCaseFactory = std::function<std::shared_ptr<SimulationCase>(Mesh &)>;
void advance_distributed_cells(Checkpoint &, const SimulationCase &, const LocalCaseFactory &,
                               const TimeStepper &, const ModuleMetadata &, Index, double,
                               std::optional<double>, const Runtime &, std::span<const Index> owners = {});
#endif
void advance_case(Checkpoint &checkpoint, const SimulationCase &problem, const TimeStepper &stepper,
                  const ModuleMetadata &method, Index steps, double cfl, std::optional<double> dt = {},
                  const Runtime &runtime = {});
Checkpoint run_case(const ModuleCatalog &catalog, CaseParameters parameters, const Runtime &runtime = {});
// Packs selected fields in the listed order, advances an arbitrary operator,
// then writes back only after the time step has succeeded.
void advance_fields(const SpatialOperator &op, const TimeStepper &stepper, FieldRegistry &registry,
                    std::span<const std::string> names, double &time, double step, Index level = 0);
} // namespace flotelle
