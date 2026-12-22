// Стабы supervisor-зависимостей для family_runtime_test: живой слот-конвейер
// в юните не гоняется (нужны движок и карта) — гейтится живой приёмкой.
#include "supervisor.h"

namespace lh::sup {
bool model_busy(const std::string&) { return false; }
int override_ctx_for_path(const std::string&) { return 0; }
int override_main_gpu_for_path(const std::string&) { return -1; }
std::string family_setting_for_path(const std::string&, const std::string&) { return {}; }
bool set_family_setting(const std::string&, const std::string&,
                        const std::string&, std::string&) { return true; }
void vram_settle(uint64_t, int, uint64_t) {}
void save_resident_state() {}
bool evict_idle_residents(const std::set<int>&, int, uint64_t,
                          const std::string&, std::vector<std::string>*) {
  return true;
}
} // namespace lh::sup
