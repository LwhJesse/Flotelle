#include <flotelle/modules.h>
#include <cstdlib>
static void forbidden(flotelle::ModuleCatalog &) { std::abort(); }
extern "C" flotelle::PluginDescriptor flotelle_plugin_init_v1() {
#ifdef BAD_SDK
  return {flotelle::plugin_api_version, flotelle::plugin_catalog_sdk_abi() + 1, forbidden};
#else
  return {flotelle::plugin_api_version + 1, flotelle::plugin_catalog_sdk_abi(), forbidden};
#endif
}
