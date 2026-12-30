// Агрегаты состояния супервизора: St state(), status_json для control API и
// трея, списки моделей для чата (chat_models / default_chat_model /
// models_state), system-промпты, id по пути. Загрузки и будилки —
// sup_harness; диспетчеры и фон — supervisor.cpp.
#include "supervisor.h"
#include "sup_internal.h"

#include "engine.h"
#include "family.h"
#include "family_runtime.h"
#include "engine_history.h"
#include "metrics.h"
#include "planner_auto.h"
#include "version.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace lh::sup {

using detail::HSlot;
using detail::g_busy_mtx;
using detail::g_busy_set;
using detail::g_emb;
using detail::g_id_map;
using detail::g_mtx;
using detail::g_slots;
using detail::g_sys;
using detail::g_wake_lot;
using detail::harness_states;
using detail::path_eq;

St state() {
  std::lock_guard l(g_mtx);
  bool any_loading = false, any_loaded = false;
  for (auto& [id, s] : g_slots) {
    any_loading = any_loading || s.st == St::Loading;
    any_loaded = any_loaded || s.st == St::Loaded;
  }
  if (any_loading) return St::Loading;
  return any_loaded ? St::Loaded : St::Unloaded;
}

St state(std::string& model_path_out) {
  // «Модель» для однослотовых читателей (трей, классический UI): последняя
  // использованная среди Loaded. Агрегат — здесь же, под тем же замком
  // (state() без параметра берёт g_mtx сам — вложенный лок = дедлок).
  std::lock_guard l(g_mtx);
  const HSlot* best = nullptr;
  bool any_loading = false, any_loaded = false;
  for (auto& [id, s] : g_slots) {
    any_loading = any_loading || s.st == St::Loading;
    any_loaded = any_loaded || s.st == St::Loaded;
    if (s.st == St::Loaded && (!best || s.last_used > best->last_used)) best = &s;
  }
  model_path_out = best ? best->path : std::string();
  if (any_loading) return St::Loading;
  return any_loaded ? St::Loaded : St::Unloaded;
}

// Общие секции status_json (gpu/engine/gpus).
// Системная RAM: used = total − available (семантика free: page cache в «used»
// не считается — десятки ГиБ mmap-экспертов MoE живут в кэше и ядром
// вытесняемы; честная цифра «сколько занято»).
static nlohmann::json gpu_json(const hw::Gpu& gpu) {
  return {
    {"nvidia", gpu.nvidia},
    {"name", gpu.name},
    {"cc", gpu.cc_major >= 0 ? std::to_string(gpu.cc_major) + "." + std::to_string(gpu.cc_minor)
                             : ""},
    {"vram_free", gpu.vram_free},
    {"vram_total", gpu.vram_total},
    {"ram_total", gpu.ram_total},
    {"ram_avail", gpu.ram_avail},
    {"vulkan", gpu.vulkan},
    {"build", lh::hw::build_name(gpu.build)},
  };
}
// Что реально пойдёт в запуск: gpu.build — «на что способно железо»,
// дети могут ехать на другой сборке (engine_build, явный путь).
static nlohmann::json engine_json(const config::Config& cfg) {
  return {{"build", engine::active_build(cfg)},
          {"release", engine::pinned_release()},
          {"selected", cfg.engine_build},
          // Итог проверки живости набора именно на этом пине (engine_history.h —
          // один сборщик; проверка не ran — ключ null, клиенты молчат).
          {"etalon", engine_history::etalon_json(engine::pinned_release())},
          // Фаза автожизненного цикла корректора (planner_auto.h — один
          // сборщик на status_json и /v0/engine; пишет его обучатель).
          {"planner", planner_auto::status_json(cfg.planner)}};
}
static nlohmann::json gpus_json() {
  nlohmann::json gpus = nlohmann::json::array();
  for (auto& c : hw::query_all())
    gpus.push_back({{"index", c.index},
                    {"name", c.name},
                    {"vram_total", c.vram_total},
                    {"vram_free", c.vram_free},
                    {"ram_total", c.ram_total},
                    {"ram_avail", c.ram_avail}});
  return gpus;
}

// Телеметрия здоровья петли самоизмерения: агрегат профилей форм — пары
// «кэш/база», локальности и вердикта авто-сетки. Ключ «loop» получает
// только MoE-модель с историей замеров; плотным и нестрелявшим ключ
// не ставится вовсе («нет» для клиентов).
static nlohmann::json loop_json(const std::string& id) {
  const profiles::LoopState ls = profiles::loop_of(id);
  if (!ls.moe) return nlohmann::json();
  nlohmann::json o = {{"forms_measured", ls.forms}};
  if (ls.pair) o["pair"] = {{"ctx", ls.pair_ctx}, {"date", ls.pair_ts}};
  if (ls.a > 0.0) o["locality_a"] = ls.a;
  if (!ls.verdict.empty()) {
    nlohmann::json v = {{"kind", ls.verdict}, {"date", ls.verdict_ts}};
    if (ls.verdict == "grid") {
      v["cache_mib"] = ls.verdict_mib;
      v["est_ms"] = ls.verdict_ms;
    }
    o["grid_verdict"] = std::move(v);
  }
  return o;
}

namespace {

// Последний снимок приёма спекуляции (profiles::note_spec делает stop_hslot
// перед смертью ребёнка). «Нет» — ключа нет: спекуляции не было либо ребёнок
// ещё жив (живые счётчики — /v0/metrics).
nlohmann::json spec_json(const std::string& id) {
  const profiles::SpecRec sr = profiles::spec_of(id);
  if (sr.draft <= 0) return nlohmann::json();
  return nlohmann::json{{"accepted", sr.accepted},
                        {"draft", sr.draft},
                        {"date", (long long)sr.ts}};
}

// Форма фактического спавна слота — одна на status_json и models_state:
// что реально поехало ребёнку после лестницы (класс KV, FA, эксперты, кэш
// MoE, контекст, слои, черновик). Только для Loaded: у спящего слота формы
// нет, а форма прошлой загрузки могла деградировать и устареть.
nlohmann::json slot_form_json(const HSlot& hs) {
  return {{"kv", hs.kv_q8 ? (hs.kv_type.empty() ? "q8_0" : hs.kv_type) : "f16"},
          {"fa", hs.fa},
          // Режим FA честный: «on» — флаг -fa у ребёнка, «auto» — решает
          // движок (на CUDA это FA включённый); булев fa — «флаг выдан»,
          // не «FA выключен» (приёмка 09.12 читала её как выключенный).
          {"fa_mode", hs.fa_mode},
          {"experts", hs.exps_cpu ? "cpu" : hs.ncmoe > 0 ? "split" : "gpu"},
          {"ncmoe", hs.ncmoe},
          {"layers", hs.n_layers},
          {"moe_cache_mib", hs.moe_cache_mib},
          {"ctx", hs.ctx},
          {"ngl", hs.used_ngl},
          {"draft", hs.draft_name},
          {"draft_n_max", hs.draft_n_max}};
}

} // namespace

nlohmann::json status_json() {
  config::Config cfg = config::current();
  hw::Gpu gpu = hw::query();
  nlohmann::json j;
  std::map<std::string, HSlot> slots;
  {
    std::lock_guard l(g_mtx);
    slots = g_slots;
  }
  std::set<std::string> emb;
  {
    std::lock_guard l(g_mtx);
    emb = g_emb;
  }
  bool any_loading = false, any_loaded = false;
  for (auto& [id, s] : slots) {
    any_loading = any_loading || s.st == St::Loading;
    any_loaded = any_loaded || s.st == St::Loaded;
  }
  // Резидент descriptor-семьи — тоже загруженная модель: при готовом паке
  // семьи общий state отвечает «loaded» (прежде — «unloaded» при живом
  // резиденте: интерфейсы и метрика llmhost_supervisor_state показывали
  // «выгружено»). Только эта строка статуса: sup::state() — слот llama с
  // путём и портом ребёнка, по нему потребители идут к порту llama-server,
  // которого у семьи нет.
  for (auto& fd : family::all()) {
    if (fd.impl != family::Impl::Descriptor) continue;
    const std::string rst = family_rt::resident_json(fd).value("state", "");
    any_loading = any_loading || rst == "Loading" || rst == "Waking";
    any_loaded = any_loaded || rst == "Loaded";
  }
  j["state"] = any_loading ? "loading" : any_loaded ? "loaded" : "unloaded";
  j["pid"] = 0; // единого ребёнка нет: по процессу на модель (в models[].pid)
  j["port"] = 0;
  j["harness_mode"] = true;
  // Descriptor-семьи: установка + резидент одной секцией на семью.
  {
    nlohmann::json fams = nlohmann::json::object();
    for (auto& fd : family::all()) {
      if (fd.impl != family::Impl::Descriptor) continue;
      fams[fd.id] = nlohmann::json::parse(family_rt::status_json(fd));
      fams[fd.id]["resident"] = family_rt::resident_json(fd);
    }
    j["families"] = fams;
  }
  j["models_max"] = cfg.models_max;
  std::map<std::string, std::string> id_map;
  {
    std::lock_guard l(g_mtx);
    id_map = g_id_map;
  }
  nlohmann::json arr = nlohmann::json::array();
  // Весь реестр с живыми состояниями слотов поверх (контракт /v0/status.models
  // — все известные модели, не только резиденты).
  for (auto& [id, path] : id_map) {
    auto it = slots.find(id);
    const HSlot* s = it == slots.end() ? nullptr : &it->second;
    nlohmann::json m = {{"id", id},
                        {"state", !s ? "unloaded"
                                  : s->st == St::Loading  ? "loading"
                                  : s->st == St::Loaded   ? "loaded"
                                                          : "unloaded"},
                        {"failed", s && s->st == St::Error},
                        {"embedding", emb.count(id) > 0}};
    if (s) {
      m["pid"] = s->child ? (int)s->child->pid() : 0;
      m["port"] = s->port;
      m["ctx"] = s->ctx;
      m["np"] = s->np;
      // Аргументы спавна — диагностика: «что едет ребёнку» видно только так.
      if (s->child)
        for (auto& a : s->child->args()) m["args"].push_back(a);
      if (!s->err.empty()) m["error"] = s->err;
      if (s->st == St::Loaded && !s->note.empty()) m["note"] = s->note;
      // Форма фактического спавна — рядом с сырым argv: карточка читает её по
      // имени, а не разбирает флаги (та же форма, что в models_state).
      if (s->st == St::Loaded) m["form"] = slot_form_json(*s);
      // Парковка KV: файлы слотов модели (если есть) — наблюдаемость парка.
      if (s->parkable && !s->path.empty()) {
        const uint64_t b = detail::parked_bytes_for(s->path);
        if (b > 0) m["parked_mib"] = b >> 20;
      }
      // Чекпоинты модели: число и МиБ.
      if (!s->path.empty()) {
        int cnt = 0;
        uint64_t cb = 0;
        detail::checkpoint_stats_for_path(s->path, cnt, cb);
        if (cnt > 0) m["checkpoints"] = {{"count", cnt}, {"mib", cb >> 20}};
      }
    }
    if (!id.empty()) {
      nlohmann::json lj = loop_json(id);
      if (!lj.is_null()) m["loop"] = std::move(lj);
      nlohmann::json sj = spec_json(id);
      if (!sj.is_null()) m["spec"] = std::move(sj);
    }
    arr.push_back(std::move(m));
  }
  j["models"] = arr;
  // Последняя использованная.
  std::string prim;
  {
    std::lock_guard l(g_mtx);
    const HSlot* best = nullptr;
    for (auto& [id, s] : g_slots)
      if (s.st == St::Loaded && (!best || s.last_used > best->last_used)) best = &s;
    if (best) prim = best->path;
  }
  size_t slash = prim.find_last_of("/\\");
  j["model"] = {{"path", prim},
                {"file", slash == std::string::npos ? prim : prim.substr(slash + 1)}};
  j["busy"] = false;
  {
    std::lock_guard lb(g_busy_mtx);
    j["busy"] = !g_busy_set.empty();
  }
  j["queue_depth"] = (int)g_wake_lot.depth_total();
  j["unload_after_min"] = cfg.unload_after_min;
  // Онбординг первого запуска (plan-onboarding.md): TUI показывает экран
  // выбора движков, пока поле пусто и чат-движков нет.
  j["onboarded"] = config::load_state().onboarded;
  j["version"] = LH_VERSION;
  j["gpu"] = gpu_json(gpu);
  j["engine"] = engine_json(cfg);
  j["gpus"] = gpus_json();
  return j;
}


std::string system_prompt_for(const std::string& id) {
  if (id.empty()) return {};
  std::lock_guard l(g_mtx);
  auto it = g_sys.find(id);
  return it == g_sys.end() ? std::string() : it->second;
}

std::vector<ChatModel> chat_models() {
  std::vector<ChatModel> out;
  std::set<std::string> emb;
  {
    std::lock_guard l(g_mtx);
    emb = g_emb;
  }
  // Состояния — из слотов; остальной реестр — «unloaded» (выбор запомнится,
  // первый запрос поднимет модель).
  auto st = harness_states();
  std::lock_guard l(g_mtx);
  for (auto& [id, p] : g_id_map) {
    auto it = st.find(id);
    out.push_back({id, it == st.end() ? "unloaded" : it->second.state,
                   emb.count(id) > 0});
  }
  // Descriptor-семьи: префиксованные id рядом с llama (b-...); состояние —
  // из семейного слота.
  for (auto& fd : family::all()) {
    if (fd.impl != family::Impl::Descriptor) continue;
    const nlohmann::json rj = family_rt::resident_json(fd);
    const std::string loaded = rj.value("model", "");
    const std::string rstate =
        loaded.empty() ? "unloaded"
                       : (rj.value("state", "") == "Loading" ? "loading"
                                                             : "loaded");
    for (auto& [path, stem] : family_rt::scan_models(fd))
      out.push_back({fd.id_prefix + stem,
                     loaded == fd.id_prefix + stem ? rstate : "unloaded", false});
  }
  return out;
}

std::string default_chat_model(const std::string& requested) {
  {
    std::lock_guard l(g_mtx);
    if (!requested.empty() && requested != "any") return requested;
  }
  std::string single;
  std::set<std::string> emb;
  {
    std::lock_guard l(g_mtx);
    emb = g_emb;
    if (g_id_map.size() == 1) single = g_id_map.begin()->first;
  }
  if (!single.empty() && !emb.count(single)) return single;
  // Последний шанс: последняя использованная не-эмбеддерная Loaded-модель.
  std::lock_guard l(g_mtx);
  const HSlot* best = nullptr;
  for (auto& [id, s] : g_slots)
    if (s.st == St::Loaded && !emb.count(id) && (!best || s.last_used > best->last_used))
      best = &s;
  return best ? best->id : std::string();
}

nlohmann::json models_state() {
  auto st = harness_states();
  std::set<std::string> emb;
  std::map<std::string, std::string> park_paths;  // id → путь модели с парковкой
  std::map<std::string, std::string> all_paths;   // id → путь (чекпоинты живут
                                                  // и у спящих моделей)
  std::map<std::string, profiles::Form> form_paths; // id → форма фактического спавна
  std::map<std::string, nlohmann::json> form_json;  // id → форма карточки (факт)
  {
    std::lock_guard l(g_mtx);
    emb = g_emb;
    for (auto& [sid, hs] : g_slots) {
      if (hs.parkable && !hs.path.empty()) park_paths[sid] = hs.path;
      if (!hs.path.empty()) all_paths[sid] = hs.path;
      if (hs.spawn_form) form_paths[sid] = *hs.spawn_form;
      // Форма фактического спавна — только у живого слота: уснувший модели
      // формы не имеет, а обещать форму прошлой загрузки значило бы врать
      // (лестница могла деградировать, конфиг с тех пор — измениться).
      if (hs.st != St::Loaded) continue;
      form_json[sid] = slot_form_json(hs);
    }
  }
  nlohmann::json o = nlohmann::json::object();
  for (auto& [id, s] : st) {
    nlohmann::json m = {{"state", s.state},
                        {"failed", s.failed},
                        {"embedding", emb.count(id) > 0}};
    if (!s.note.empty()) m["note"] = s.note;
    auto fj = form_json.find(id);
    if (fj != form_json.end()) m["form"] = fj->second;
    auto pit = park_paths.find(id);
    if (pit != park_paths.end()) {
      const uint64_t b = detail::parked_bytes_for(pit->second);
      if (b > 0) m["parked_mib"] = b >> 20;
    }
    // Чекпоинты: число и суммарные МиБ.
    // Живут и у спящих моделей — снимок на NVMe переживает выселение.
    auto ait = all_paths.find(id);
    if (ait != all_paths.end()) {
      int cnt = 0;
      uint64_t cb = 0;
      detail::checkpoint_stats_for_path(ait->second, cnt, cb);
      if (cnt > 0)
        m["checkpoints"] = {{"count", cnt}, {"mib", cb >> 20}};
    }
    // Качество формы фактического спавна: последний скор суита
    // по метрикам; «нет» — ключа нет вовсе (суит ещё не прогонялся).
    auto fit2 = form_paths.find(id);
    if (fit2 != form_paths.end()) {
      profiles::QualityState qs;
      if (profiles::quality_of(id, fit2->second, qs)) {
        nlohmann::json qj;
        auto put = [&](const char* k, const std::vector<double>& v) {
          if (!v.empty()) qj[k] = v.back();
        };
        put("needle", qs.needle);
        put("tools", qs.tools);
        put("code", qs.code);
        put("agree", qs.agree);
        size_t runs = std::max(std::max(qs.needle.size(), qs.tools.size()),
                               std::max(qs.code.size(), qs.agree.size()));
        qj["runs"] = (int)runs;
        if (qj.size() > 1) m["quality"] = std::move(qj);
      }
    }
    {
      nlohmann::json lj = loop_json(id);
      if (!lj.is_null()) m["loop"] = std::move(lj);
      nlohmann::json sj = spec_json(id);
      if (!sj.is_null()) m["spec"] = std::move(sj);
    }
    o[id] = m;
  }
  return o;
}

std::string id_for_path(const std::string& path) {
  std::lock_guard l(g_mtx);
  for (auto& [i, p] : g_id_map)
    if (path_eq(p, path)) return i;
  return {};
}

nlohmann::json engine_metrics() {
  // Точная телеметрия живых детей (llamacpp:* из их /metrics): опрос строго
  // на чтение, слоты только под g_mtx, HTTP — вне замка (ребёнок может
  // молчать — таймаут короткий, рендер /v0/metrics не обязан виснуть).
  struct Child {
    std::string id;
    int port;
    std::string key;
  };
  std::vector<Child> kids;
  {
    std::lock_guard l(g_mtx);
    for (auto& [id, hs] : g_slots)
      if (hs.st == St::Loaded && hs.port > 0 && !hs.api_key.empty())
        kids.push_back({hs.id, hs.port, hs.api_key});
  }
  nlohmann::json arr = nlohmann::json::array();
  for (auto& c : kids) {
    httplib::Client cli("127.0.0.1", c.port);
    cli.set_connection_timeout(std::chrono::milliseconds(300));
    cli.set_read_timeout(std::chrono::milliseconds(500));
    auto res = cli.Get("/metrics", httplib::Headers{{"Authorization", "Bearer " + c.key}});
    if (!res || res->status != 200 || res->body.empty()) continue;
    arr.push_back(nlohmann::json{{"model", c.id},
                                 {"series", metrics::parse_engine(res->body)}});
  }
  // Descriptor-семьи: их Prometheus с картой гейджей дескриптора — факты
  // формы (KV-байты, RAM-эксперты, очередь) плюс сырые серии. Пайп-семья
  // (ребёнка без слушателя) — факты из INFO-слов драйвера.
  for (auto& fd : family::all()) {
    if (fd.impl != family::Impl::Descriptor) continue;
    family_rt::GaugeFacts pg;
    if (family_rt::pipe_gauge_facts(fd, pg)) {
      nlohmann::json g = nlohmann::json::object();
      if (pg.have_kv) g["kv_bytes"] = pg.kv_bytes;
      if (pg.have_experts) g["experts_ram"] = pg.experts_ram;
      if (pg.have_queue) g["queue"] = pg.queue;
      if (pg.have_protocol) g["protocol"] = pg.protocol;
      arr.push_back(nlohmann::json{
          {"model", fd.id_prefix + "resident"}, {"gauges", g}});
      continue;
    }
    int port = 0;
    std::string key, ferr;
    if (!family_rt::upstream(fd, port, key, ferr) || port <= 0) continue;
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(std::chrono::milliseconds(300));
    cli.set_read_timeout(std::chrono::milliseconds(500));
    auto res = cli.Get(fd.metrics.path.c_str(),
                       httplib::Headers{{"Authorization", "Bearer " + key}});
    if (!res || res->status != 200 || res->body.empty()) continue;
    family_rt::GaugeFacts gf = family_rt::gauge_facts(fd, res->body);
    nlohmann::json g = nlohmann::json::object();
    if (gf.have_kv) g["kv_bytes"] = gf.kv_bytes;
    if (gf.have_experts) g["experts_ram"] = gf.experts_ram;
    if (gf.have_queue) g["queue"] = gf.queue;
    arr.push_back(nlohmann::json{
        {"model", fd.id_prefix + "resident"},
        {"series", metrics::parse_engine(res->body, fd.metrics.prefix)},
        {"gauges", g}});
  }
  return arr;
}

} // namespace lh::sup
