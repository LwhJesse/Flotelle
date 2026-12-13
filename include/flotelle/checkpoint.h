#pragma once
#include <flotelle/field.h>
#include <flotelle/mesh.h>
#include <map>

namespace flotelle {
struct AmrSnapshot {
  Mesh roots;
  std::vector<Index> root_ids;
  std::vector<std::vector<Index>> paths;
  std::vector<std::uint8_t> encode() const;
  static AmrSnapshot decode(std::span<const std::uint8_t> bytes);
};
struct Checkpoint {
  Mesh mesh;
  Vector state;
  double time = 0;
  Vector previous_state;
  double previous_dt = 0;
  Index steps = 0;
  FieldRegistry fields;
  std::optional<AmrSnapshot> amr;
  std::map<std::string, std::string> identity;
};
class ModuleCatalog;
void save_checkpoint(const ModuleCatalog &, const std::string &path, const Checkpoint &);
Checkpoint load_checkpoint(const ModuleCatalog &, const std::string &path);
struct ExternalArchiveFormat {
  virtual ~ExternalArchiveFormat() = default;
  virtual void write(const std::string &path, const Checkpoint &checkpoint) const = 0;
  virtual Checkpoint read(const std::string &path) const = 0;
};
} // namespace flotelle
