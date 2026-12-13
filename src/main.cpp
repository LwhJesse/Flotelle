// SPDX-License-Identifier: MIT
#include <flotelle/simulation.h>
#include <flotelle/io.h>
#include <fstream>
#include <iostream>

namespace {
using namespace flotelle;
using Options = CaseParameters;
std::string trim(std::string value) {
  auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}
void read_case(const std::string &path, Options &config) {
  std::ifstream in(path);
  if (!in) throw Error("cannot open case: " + path);
  std::string line;
  Index number = 0;
  while (std::getline(in, line)) {
    ++number;
    line = trim(line);
    if (line.empty() || line.front() == '#') continue;
    auto pos = line.find('=');
    if (pos == std::string::npos) throw Error("invalid case line " + std::to_string(number));
    config[trim(line.substr(0, pos))] = trim(line.substr(pos + 1));
  }
}
std::string value(const Options &c, const std::string &key, std::string fallback) {
  auto it = c.find(key);
  return it == c.end() ? fallback : it->second;
}
} // namespace
int main(int argc, char **argv) {
  try {
    Options config, overrides;
    std::vector<std::string> plugins;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--config") {
        if (++i >= argc) throw Error("--config needs a path");
        read_case(argv[i], config);
      } else {
        if (key.rfind("--", 0) != 0 || ++i >= argc) throw Error("expected --key value");
        if (key == "--plugin") plugins.emplace_back(argv[i]);
        else overrides[key.substr(2)] = argv[i];
      }
    }
    for (const auto &[key, setting] : overrides) config[key] = setting;
    auto output = value(config, "output", "flotelle.vtu");
    PluginHost host;
    if (plugins.empty()) plugins.push_back(value(config, "plugin", ""));
    config.erase("plugin");
    for (const auto &path : plugins) if (!path.empty()) host.load_library(path);
    auto case_name = value(config, "case", host.catalog().default_case());
    auto checkpoint = run_case(host.catalog(), config);
    write_vtu(output, checkpoint.mesh, checkpoint.fields);
    if (auto path = value(config, "checkpoint", ""); !path.empty())
      save_checkpoint(host.catalog(), path, checkpoint);
    std::cout << "Flotelle: case=" << case_name << " cells=" << checkpoint.mesh.cells.size()
              << " steps=" << checkpoint.steps << " time=" << checkpoint.time << " output=" << output << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Flotelle error: " << error.what() << '\n';
    return 1;
  }
}
