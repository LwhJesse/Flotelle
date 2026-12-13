// SPDX-License-Identifier: MIT
#include <flotelle/modules.h>
#include <flotelle/fvm.h>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  try {
    auto host = std::make_unique<flotelle::PluginHost>();
    auto *registry = &host->catalog().constitutive_models();
    const auto original = host->catalog().default_stepper;
    try {
      host->load_library(argv[2]);
      return 6;
    } catch (const flotelle::Error &error) {
      if (std::string_view(error.what()).find("plugin failure") == std::string_view::npos ||
          registry != &host->catalog().constitutive_models() || registry->contains("unfinished") ||
          !registry->contains("maxwell") || host->catalog().archive_format("test.chk") != "native" ||
          host->catalog().default_stepper != original || host->catalog().time_steppers().contains("unfinished")) return 7;
    }
    host->load_library(argv[1]);
    try {
      host->load_library(argv[1]);
      return 4;
    } catch (const flotelle::Error &error) {
      if (std::string_view(error.what()).find("duplicate module") == std::string_view::npos) return 5;
    }
    auto physics = host->catalog().physics().create("plugin_euler");
    auto config = flotelle::make_fvm_configuration();
    config.set("flux", std::string("plugin_flux"));
    auto mesh = flotelle::Mesh::cartesian(2, 2);
    auto op = host->catalog().discretizations().create("euler_fvm",
        flotelle::DiscretizationContext{mesh, physics.get(), config, flotelle::FvmBoundarySpecification{}});
    auto validate = host->catalog().cases().metadata("vertex_decay").config_validators.at("param.rate");
    std::exception_ptr escaped;
    try { host->catalog().physics().create("throwing_factory"); return 8; }
    catch (const flotelle::Error &) { escaped = std::current_exception(); }
    host.reset();
    auto value = dynamic_cast<flotelle::Euler &>(*physics).conservative(1, {0, 0, 0}, 1, 2);
    flotelle::Vector state(op->size()), residual(op->size());
    for (flotelle::Index cell = 0; cell < mesh.cells.size(); ++cell)
      std::copy(value.begin(), value.end(), state.begin() + static_cast<std::ptrdiff_t>(cell * value.size()));
    op->residual(state, 0, residual);
    for (flotelle::Index cell = 0; cell < mesh.cells.size(); ++cell)
      if (std::abs(residual[cell * value.size()] - 0.5) > 1e-10)
        return 3;
    op.reset();
    physics.reset();
    if (!validate("2") || validate("-1")) return 9;
    try { std::rethrow_exception(escaped); }
    catch (const flotelle::Error &error) {
      if (std::string_view(error.what()) != "plugin factory failure" || typeid(error) == typeid(flotelle::Error)) return 10;
    }
    std::cout << "plugin registration passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
