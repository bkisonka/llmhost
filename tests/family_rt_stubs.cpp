// Стабы supervisor-зависимостей для family_runtime_test: живой слот-конвейер
// в юните не гоняется (нужны движок и карта) — гейтится живой приёмкой.
#include "supervisor.h"

#include <map>
#include <string>

namespace lh::sup {
// Подделки карточки модели для юнита (семья читает карточку через эти функции,
// а конфиг в юните — стабы): тест пишет значения сюда.
std::map<std::string, std::string> g_stub_family_settings; // настройка → значение
int g_stub_ctx = 0;                                         // ctx-size карточки

bool model_busy(const std::string&) { return false; }
int override_ctx_for_path(const std::string&) { return g_stub_ctx; }
int override_main_gpu_for_path(const std::string&) { return -1; }
std::string family_setting_for_path(const std::string&, const std::string& key) {
  const auto it = g_stub_family_settings.find(key);
  return it == g_stub_family_settings.end() ? std::string() : it->second;
}
bool set_family_setting(const std::string&, const std::string&,
                        const std::string&, std::string&) { return true; }
void vram_settle(uint64_t, int, uint64_t) {}
void save_resident_state() {}
bool evict_idle_residents(const std::set<int>&, int, uint64_t,
                          const std::string&, std::vector<std::string>*) {
  return true;
}
} // namespace lh::sup
