// SPDX-License-Identifier: MIT
#pragma once
#include <bit>
#include <flotelle/mesh.h>
namespace flotelle::detail {
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
struct Writer {
  std::vector<std::uint8_t> data;
  void integer(std::uint64_t value) {
    for (int byte = 0; byte < 8; ++byte)
      data.push_back(static_cast<std::uint8_t>(value >> (8 * byte)));
  }
  void real(double value) { integer(std::bit_cast<std::uint64_t>(value)); }
  void vector(Vec3 value) {
    for (double x : value)
      real(x);
  }
  void indices(const std::vector<Index> &values) {
    integer(values.size());
    for (Index value : values)
      integer(value);
  }
  void string(const std::string &value) {
    integer(value.size());
    data.insert(data.end(), value.begin(), value.end());
  }
};
struct Reader {
  std::span<const std::uint8_t> data;
  Index position = 0;
  std::uint64_t integer() {
    if (position > data.size() || data.size() - position < 8)
      throw Error("truncated mesh snapshot");
    std::uint64_t value = 0;
    for (int byte = 0; byte < 8; ++byte)
      value |= std::uint64_t{data[position++]} << (8 * byte);
    return value;
  }
  Index count(Index maximum = 100000000) {
    auto value = integer();
    if (value > maximum)
      throw Error("invalid mesh snapshot count");
    return static_cast<Index>(value);
  }
  double real() { return std::bit_cast<double>(integer()); }
  Vec3 vector() { return {real(), real(), real()}; }
  std::vector<Index> indices(Index maximum = 100000000) {
    Index length = count(maximum);
    if (length > (data.size() - position) / 8)
      throw Error("truncated mesh indices");
    std::vector<Index> result(length);
    for (auto &value : result)
      value = count();
    return result;
  }
  std::string string() {
    Index length = count(4096);
    if (length > data.size() - position)
      throw Error("truncated mesh boundary name");
    std::string result(reinterpret_cast<const char *>(data.data() + position), length);
    position += length;
    return result;
  }
};

} // namespace flotelle::detail
