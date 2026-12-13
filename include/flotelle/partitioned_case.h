// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/io.h>
#include <flotelle/parallel.h>
#include <flotelle/simulation.h>

#ifdef FLOTELLE_USE_MPI
namespace flotelle {
// Partition archives and migration share a single cell-major row for all
// fields. Local operators continue to see their declared field-major layout.
PartitionCheckpoint partition_state(const Checkpoint &, const CellStateLayout::Fields &, const DistributedMesh &);
void collect_state(Checkpoint &, const CellStateLayout::Fields &, const DistributedMesh &,
                   const PartitionCheckpoint &, const MpiRuntime &);
void advance_partition(PartitionCheckpoint &, DistributedMesh &, const CellStateLayout::Fields &,
                       const LocalCaseFactory &, const TimeStepper &, const ModuleMetadata &,
                       Index steps, double cfl, std::optional<double> dt, const MpiRuntime &);
void rebalance(DistributedMesh &, const MpiRuntime &, std::span<const double>, PartitionCheckpoint &);
} // namespace flotelle
#endif
