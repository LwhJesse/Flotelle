// SPDX-License-Identifier: MIT
#include "archive_data.h"
#include <cstdint>
#include <hdf5.h>

namespace flotelle {
namespace {
struct Handle {
  hid_t id;
  herr_t (*close)(hid_t);
  Handle(hid_t value, herr_t (*closer)(hid_t)) : id(value), close(closer) {
    if (id < 0)
      throw Error("HDF5 object unavailable");
  }
  Handle(const Handle &) = delete;
  ~Handle() { close(id); }
};
template <class Scalar>
void put(hid_t file, const std::string &name, const std::vector<Scalar> &data) {
  static_assert(std::is_same_v<Scalar, double> || std::is_same_v<Scalar, std::uint64_t> ||
                std::is_same_v<Scalar, std::uint8_t>);
  hid_t disk_type = std::is_same_v<Scalar, double> ? H5T_IEEE_F64LE :
                    std::is_same_v<Scalar, std::uint64_t> ? H5T_STD_U64LE : H5T_STD_U8LE;
  hid_t memory_type = std::is_same_v<Scalar, double> ? H5T_NATIVE_DOUBLE :
                      std::is_same_v<Scalar, std::uint64_t> ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT8;
  hsize_t length = data.size();
  Handle space(H5Screate_simple(1, &length, nullptr), H5Sclose);
  Handle dataset(H5Dcreate2(file, name.c_str(), disk_type, space.id,
                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  if (length && H5Dwrite(dataset.id, memory_type, H5S_ALL, H5S_ALL,
                         H5P_DEFAULT, data.data()) < 0)
    throw Error("HDF5 write failure: " + name);
}
template <class Scalar>
std::vector<Scalar> get(hid_t file, const std::string &name) {
  static_assert(std::is_same_v<Scalar, double> || std::is_same_v<Scalar, std::uint64_t> ||
                std::is_same_v<Scalar, std::uint8_t>);
  hid_t memory_type = std::is_same_v<Scalar, double> ? H5T_NATIVE_DOUBLE :
                      std::is_same_v<Scalar, std::uint64_t> ? H5T_NATIVE_UINT64 : H5T_NATIVE_UINT8;
  Handle dataset(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset.id), H5Sclose);
  hsize_t length = 0;
  if (H5Sget_simple_extent_ndims(space.id) != 1 || H5Sget_simple_extent_dims(space.id, &length, nullptr) != 1 ||
      length > 100000000)
    throw Error("invalid HDF5 extent: " + name);
  std::vector<Scalar> data(static_cast<Index>(length));
  if (length && H5Dread(dataset.id, memory_type, H5S_ALL, H5S_ALL,
                        H5P_DEFAULT, data.data()) < 0)
    throw Error("HDF5 read failure: " + name);
  return data;
}
}
void Hdf5Archive::write(const std::string &path, const Checkpoint &checkpoint) const {
  const auto &mesh = checkpoint.mesh;
  mesh.validate();
  Handle file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
  archive::encode(checkpoint, [&](const auto &name, const auto &data) { put(file.id, name, data); });
  if (H5Fflush(file.id, H5F_SCOPE_LOCAL) < 0)
    throw Error("HDF5 flush failed");
}
Checkpoint Hdf5Archive::read(const std::string &path) const {
  Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  return archive::decode([&]<class T>(const std::string &name) { return get<T>(file.id, name); });
}
}
