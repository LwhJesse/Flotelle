// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <string>

namespace flotelle {
class ModuleCatalog;
inline constexpr std::uint32_t plugin_api_version = 1;
// The registration callback uses the C++ SDK. Match compiler family, major version,
// pointer width, and the standard-library string ABI before crossing that boundary.
constexpr std::uint64_t plugin_sdk_abi() {
#if defined(__clang__)
  constexpr std::uint64_t compiler = 0x434c0000ull + __clang_major__;
#elif defined(__GNUC__)
  constexpr std::uint64_t compiler = 0x47430000ull + __GNUC__;
#else
  constexpr std::uint64_t compiler = 0;
#endif
  std::uint64_t features = 0;
#ifdef FLOTELLE_USE_MPI
  features |= 1;
#endif
#ifdef FLOTELLE_USE_HDF5
  features |= 2;
#endif
#ifdef FLOTELLE_USE_CGNS
  features |= 4;
#endif
#ifdef _OPENMP
  features |= 8;
#endif
#ifdef _GLIBCXX_DEBUG
  features |= 16;
#endif
#if defined(_GLIBCXX_USE_CXX11_ABI) && _GLIBCXX_USE_CXX11_ABI
  features |= 32;
#endif
#ifdef _LIBCPP_VERSION
  features |= 64;
#endif
  return (compiler << 32) | (sizeof(void *) << 24) | (sizeof(std::string) << 8) | features;
}
struct PluginDescriptor {
  std::uint32_t api_version;
  std::uint64_t sdk_abi;
  void (*register_modules)(ModuleCatalog &);
};
using PluginInit = PluginDescriptor (*)();
} // namespace flotelle
