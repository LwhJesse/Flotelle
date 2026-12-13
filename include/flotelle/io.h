// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/checkpoint.h>

namespace flotelle {
struct DistributedMesh;
struct NativeArchive final : ExternalArchiveFormat {
  void write(const std::string &path, const Checkpoint &checkpoint) const override;
  Checkpoint read(const std::string &path) const override;
};
#ifdef FLOTELLE_USE_CGNS
struct CgnsArchive final : ExternalArchiveFormat {
  void write(const std::string &, const Checkpoint &) const override;
  Checkpoint read(const std::string &) const override;
};
#endif
#ifdef FLOTELLE_USE_HDF5
struct Hdf5Archive final : ExternalArchiveFormat {
  void write(const std::string &path, const Checkpoint &checkpoint) const override;
  Checkpoint read(const std::string &path) const override;
};
#endif
void write_vtu(const std::string &path, const Mesh &mesh, std::span<const double> state, Index components,
               const std::string &field_name = "state");
void write_vtu(const std::string &path, const Mesh &mesh, const FieldRegistry &fields, Index time_level = 0);
// Built-in file codecs only. Use checkpoint.h overloads for registered formats.
void save_checkpoint(const std::string &path, const Checkpoint &checkpoint);
Checkpoint load_checkpoint(const std::string &path);
void save_fields(const std::string &path, const FieldRegistry &fields);
FieldRegistry load_fields(const std::string &path);
void write_parallel_vtu(const std::string &prefix, const DistributedMesh &partition,
                        std::span<const double> state, Index components, const Runtime &runtime,
                        const std::string &field_name = "state");
struct PartitionCheckpoint {
  Vector state, previous_state;
  double time = 0, previous_dt = 0;
  Index steps = 0;
  std::map<std::string, std::string> identity{};
  std::string cell_layout{};
};
void save_partition_checkpoint(const ModuleCatalog &, const std::string &, const DistributedMesh &,
                               const PartitionCheckpoint &, const Runtime &);
PartitionCheckpoint load_partition_checkpoint(const ModuleCatalog &, const std::string &,
                                              const DistributedMesh &, const Runtime &);
void save_partition_checkpoint(const std::string &prefix, const DistributedMesh &partition,
                               const PartitionCheckpoint &checkpoint, const Runtime &runtime);
PartitionCheckpoint load_partition_checkpoint(const std::string &prefix, const DistributedMesh &partition,
                                              const Runtime &runtime);
} // namespace flotelle
