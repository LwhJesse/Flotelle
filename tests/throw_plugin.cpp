// SPDX-License-Identifier: MIT
#include <flotelle/modules.h>

namespace {
struct Failure final : flotelle::Error {
  Failure() : Error("registration interrupted") {}
  const char *what() const noexcept override { return "plugin failure"; }
};
void install(flotelle::ModuleCatalog &catalog) {
  catalog.default_stepper = "unfinished";
  catalog.time_steppers().add("unfinished", []() -> std::unique_ptr<flotelle::TimeStepper> { throw Failure(); });
  catalog.constitutive_models().add("unfinished", []() -> std::unique_ptr<flotelle::ConstitutiveModel> {
    throw Failure();
  });
  catalog.bind_archive_extension(".chk", "unfinished");
  throw Failure();
}
}
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1() {
  return {flotelle::plugin_api_version, flotelle::plugin_catalog_sdk_abi(), install};
}
