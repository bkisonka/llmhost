// Общий рантайм descriptor-семей — тело (см. family_runtime.h). Один экземпляр
// кода обслуживает все impl: descriptor-семьи; состояние — на id семьи.
#include "family_runtime.h"

#include "config.h"
#include "download.h"
#include "engine.h"
#include "engine_install.h"
#include "hw.h"
#include "metrics.h"
#include "modelfacts.h"
#include "park.h"
#include "ports.h"
#include "proc.h"
#include "supervisor.h"
#include "util.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>

namespace lh::family_rt {

namespace fs = std::filesystem;
using engine::GateTicket;

// --- Состояние установки (на семью) ------------------------------------------

namespace {
struct InstallState {
  std::string state = "idle"; // idle | downloading | extracting | error
  std::string build;
  uint64_t done = 0, total = 0;
  double speed = 0;
  std::string error;
};

struct Slot {
  // Unloaded | Loading | Waking | Asleep | Loaded | Error.
  std::string st = "Unloaded";
  std::string model_path, model_id;
  int port = 0, gpu = 0;           // main-карта; полный набор — cards
  std::set<int> cards;             // карты резидента (мульти-GPU — несколько)
  std::string api_key;
  uint64_t bytes = 0;
  bool elastic = false;            // ребёнок с --vram-elastic (лестница жмёт кэш)
  uint64_t vram_trace = 0;         // след ребёнка в VRAM при засыпании (М2):
                                   // need будки и «отданное сном»; 0 — NVML
                                   // недоступен, потребители берут bytes
  std::chrono::steady_clock::time_point last_used;
  std::chrono::steady_clock::time_point slept_at; // переход в сон (Д1: срок ступени останова)
  std::string error;
  std::unique_ptr<proc::Child> child;
};

std::mutex g_inst_mtx;
std::map<std::string, InstallState> g_inst;
std::mutex g_slot_mtx;
std::map<std::string, Slot> g_slots;      // id семьи → слот
std::condition_variable g_slot_cv;

// Очередь будки descriptor-семей: тот же примитив (park::Lot) и те же ключи
// [general] queue-ttl/queue-depth, что у llama-будилки. Экземпляр отдельный
// сознательно: переходы семейного слота будят только семейных ждунов,
// llama-события их не дёргают. Ключ — id семьи; «b-»-префикс id моделей
// держит очереди непересекающимися и в метриках.
park::Lot g_wake_lot(4096);

// Исход перехода семейного слота будит ждунов очереди и обновляет метрику
// глубины. Одна точка на все переходы; зовётся и под g_slot_mtx, и без —
// мьютексы Lot листовые, обратного порядка нет.
void wake_waiters(const family::FamilyDesc& d) {
  g_wake_lot.notify_all();
  metrics::queue_depth(d.id, (int)g_wake_lot.depth(d.id));
}

InstallState inst_state(const family::FamilyDesc& d) {
  std::lock_guard l(g_inst_mtx);
  auto it = g_inst.find(d.id);
  return it == g_inst.end() ? InstallState{} : it->second;
}
void set_inst_state(const family::FamilyDesc& d, InstallState s) {
  std::lock_guard l(g_inst_mtx);
  g_inst[d.id] = std::move(s);
}

} // namespace

// --- Пути и пин --------------------------------------------------------------

std::string engine_dir(const family::FamilyDesc& d) {
  return (fs::path(app_dir()) / "engine" / d.id).string();
}

// Бинарник по имени из шаблона спавна: рекурсивный поиск в каталоге движка
// (релизный архив кладёт его в bin/).
static std::string locate_exe(const std::string& dir, const std::string& name) {
  std::error_code ec;
  if (!fs::exists(dir, ec)) return {};
  for (auto& e : fs::recursive_directory_iterator(dir, ec)) {
    if (e.is_regular_file() && e.path().filename() == name) return e.path().string();
  }
  return {};
}

std::string exe_path(const family::FamilyDesc& d) {
  if (d.spawn.argv.empty()) return {};
  return locate_exe(engine_dir(d), d.spawn.argv[0]);
}

bool installed(const family::FamilyDesc& d) { return !exe_path(d).empty(); }

// Допрос версии: первый непустой хвост-строки ребёнка, ведущая «v» снимается.
// «v0.10.0» → «0.10.0». Файл VERSION (режим file) — как есть.
static std::string interrogate_version(const std::string& exe,
                                       const std::string& arg) {
  proc::Child c;
  // Разовый отказ запуска (fork EAGAIN на всплеске нагрузки — пакер гоняет
  // ctest сразу после параллельной сборки) не должен превращать установку
  // в «стадия не отчиталась версией»: одна повторная попытка после паузы.
  if (!c.start(exe, {arg})) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!c.start(exe, {arg})) return {};
  }
  for (int i = 0; i < 100; ++i) {
    int code = 0;
    if (c.exited(code)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  std::string tail = c.log_tail();
  size_t b = tail.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return {};
  size_t e = tail.find_first_of("\r\n", b);
  std::string line = tail.substr(b, e == std::string::npos ? std::string::npos : e - b);
  while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.pop_back();
  if (line.size() > 1 && (line[0] == 'v' || line[0] == 'V')) line = line.substr(1);
  return line;
}

static std::string file_version(const std::string& dir) {
  std::string v = read_small_file((fs::path(dir) / "VERSION").string());
  while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' '))
    v.pop_back();
  return v;
}

std::string installed_pin(const family::FamilyDesc& d) {
  std::string exe = exe_path(d);
  if (exe.empty()) return {};
  static std::mutex cmtx;
  static std::map<std::string, std::tuple<uint64_t, uint64_t, std::string>> cache;
  std::error_code ec;
  uint64_t sz = (uint64_t)fs::file_size(exe, ec);
  uint64_t mt = (uint64_t)fs::last_write_time(exe, ec).time_since_epoch().count();
  std::lock_guard l(cmtx);
  auto it = cache.find(exe);
  if (it != cache.end() && std::get<0>(it->second) == sz &&
      std::get<1>(it->second) == mt)
    return std::get<2>(it->second);
  std::string pin = d.version_mode == family::VersionMode::File
                        ? file_version(engine_dir(d))
                        : interrogate_version(exe, d.version_arg);
  cache[exe] = {sz, mt, pin};
  return pin;
}

std::vector<std::string> manifest_builds(const family::FamilyDesc& d) {
  auto m = engine_inst::parse_manifest(
      (fs::path(exe_dir()) / d.manifest_name).string(), ("family " + d.id).c_str());
  std::vector<std::string> out;
  for (auto& b : m.builds) out.push_back(b.id);
  return out;
}

bool busy(const family::FamilyDesc& d) {
  InstallState s = inst_state(d);
  return s.state == "downloading" || s.state == "extracting";
}

std::string status_json(const family::FamilyDesc& d) {
  InstallState s = inst_state(d);
  std::string exe = exe_path(d);
  nlohmann::json j = {{"state", s.state},
                      {"build", s.build},
                      {"done", s.done},
                      {"total", s.total},
                      {"speed", s.speed},
                      {"found", !exe.empty()},
                      {"path", exe},
                      {"pin", installed_pin(d)}};
  auto m = engine_inst::parse_manifest(
      (fs::path(exe_dir()) / d.manifest_name).string(), ("family " + d.id).c_str());
  j["release"] = m.release;
  // Каталог официальных паков — данные для экрана «Каталог» клиента
  // (выбор движка → выбор пака → смета → загрузка kind = id семьи).
  nlohmann::json cat = nlohmann::json::array();
  for (auto& e : d.catalog) cat.push_back({{"repo", e.repo}, {"label", e.label}});
  j["catalog"] = std::move(cat);
  if (!s.error.empty()) j["error"] = s.error;
  return j.dump();
}

// --- Установка ----------------------------------------------------------------

static std::string stage_version(const family::FamilyDesc& d,
                                 const std::string& stage,
                                 const std::string& name, std::string& err) {
  std::string exe = locate_exe(stage, name);
  if (exe.empty()) {
    err = "в пакете нет " + name;
    return {};
  }
#ifndef _WIN32
  std::string xerr;
  if (!engine_inst::add_exec_bit(exe, xerr)) {
    err = xerr;
    return {};
  }
#endif
  if (d.version_mode == family::VersionMode::File) {
    std::string v = file_version(stage);
    if (v.empty()) err = "в стадии нет VERSION с пином";
    return v;
  }
  std::string v = interrogate_version(exe, d.version_arg);
  if (v.empty()) err = "стадия не отчиталась версией (" + d.version_arg + ")";
  return v;
}

bool install_from_pkg(const family::FamilyDesc& d, const std::string& pkg,
                      const std::string& expected_release, std::string& err) {
  const std::string dir = engine_dir(d);
  const std::string exe_name = d.spawn.argv.empty() ? "" : d.spawn.argv[0];
  std::string stage = dir + "/_new";
  std::error_code ec;
  fs::remove_all(stage, ec);
  auto fail = [&](const std::string& why) {
    fs::remove_all(stage, ec);
    err = why;
    logf("family %s: установка не удалась: %s", d.id.c_str(), why.c_str());
    return false;
  };
  if (exe_name.empty()) return fail("у дескриптора пустой шаблон спавна");
  std::string uerr;
#ifdef _WIN32
  if (!engine_inst::unpack(pkg, stage, uerr)) return fail(uerr);
#else
  if (!engine_inst::unpack_tar(pkg, stage, uerr)) return fail(uerr);
#endif
  if (!engine_inst::validate_stage(stage, uerr)) return fail(uerr);
  // Пин обязывает: релиз стадии обязан сойтись с манифестом до всякого promote
  // (прецедент sd: «SHA256 сходится, ассет чужой» — отказ до подмены файлов).
  std::string v = stage_version(d, stage, exe_name, uerr);
  if (v.empty()) return fail(uerr);
  if (v != expected_release)
    return fail("стадия отчиталась «" + v + "», манифест обещал «" +
                expected_release + "» — ассет чужого релиза");
  std::string perr;
  if (!engine_inst::promote(stage, dir, perr)) return fail(perr);
  fs::remove_all(stage, ec);
  std::string exe = exe_path(d);
  if (exe.empty()) return fail("после promote нет " + exe_name);
#ifndef _WIN32
  if (!engine_inst::add_exec_bit(exe, uerr)) return fail(uerr);
#endif
  logf("family %s: движок %s установлен: %s", d.id.c_str(),
       expected_release.c_str(), exe.c_str());
  return true;
}

bool env_sync(const family::FamilyDesc& d, std::string& err) {
  if (!d.uv_sync) return true;
  const config::Config cfg = config::current();
  // Ключ [general] <id>-uv — family-специфичен; пока одна семья, читаем
  // basalt-uv прямо; пусто — uv из PATH (исполнимость проверит спавн).
  std::string uv = d.id == "basalt" ? cfg.basalt_uv : std::string();
  uv = uv.empty() ? "uv" : expand_env(config::resolve_path(uv));
  std::string dir = engine_dir(d);
  proc::Child c;
  if (!c.start(uv, {"sync", "--directory", dir})) {
    err = "uv не запустился («" + uv +
          "»): питон-окружение движка не собрано — установите uv "
          "(docs.uv.dev) или задайте [general] " + d.id + "-uv";
    return false;
  }
  for (int i = 0; i < 1200; ++i) { // до 10 минут
    int code = 0;
    if (c.exited(code)) {
      if (code == 0) return true;
      err = "uv sync закончился кодом " + std::to_string(code) + ": " +
            proc::last_meaningful_line(c.log_tail());
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  c.stop_tree();
  err = "uv sync не уложился в 10 минут";
  return false;
}

bool install(const family::FamilyDesc& d, const std::string& build,
             std::string& err, GateTicket gate) {
  {
    std::lock_guard l(g_inst_mtx);
    InstallState& s = g_inst[d.id];
    if (s.state == "downloading" || s.state == "extracting") {
      err = "установка уже идёт";
      return false;
    }
    s.state = "downloading";
    s.build = build;
    s.error.clear();
  }
  if (!gate.held()) {
    std::string gate_err;
    if (!gate.acquire(GateTicket::Kind::Install, gate_err)) {
      set_inst_state(d, {"error", build, 0, 0, 0, gate_err});
      err = gate_err;
      return false;
    }
  }
  auto refuse = [&](const std::string& why) {
    set_inst_state(d, {"error", build, 0, 0, 0, why});
    err = why;
    return false;
  };
  auto m = engine_inst::parse_manifest(
      (fs::path(exe_dir()) / d.manifest_name).string(), ("family " + d.id).c_str());
  if (m.builds.empty())
    return refuse("в " + d.manifest_name + " нет сборок — ассет появится с релизом");
  engine_inst::Manifest::Build* b = nullptr;
  for (auto& x : m.builds)
    if (x.id == build) b = &x;
  if (!b) return refuse("в " + d.manifest_name + " нет сборки «" + build + "»");
  if (b->files.empty())
    return refuse("сборка «" + build + "» не пинована (нет url и sha256)");
  // Fail-closed: digest обязателен, хост — префикс дескриптора (урок
  // llama-манифеста: правка манифеста рядом с бинарником не посылает
  // скачивание+исполнение на чужой хост).
  for (auto& f : b->files) {
    if (f.sha256.size() != 64 ||
        f.sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
      return refuse("запись манифеста «" + build +
                    "» без корректного sha256 — переустановите приложение");
    bool host_ok = false;
    for (const std::string& p : d.asset_prefixes)
      if (f.url.rfind(p, 0) == 0) {
        host_ok = true;
        break;
      }
    if (!host_ok)
      return refuse("манифест ссылается на не-официальный хост: " + f.url);
  }

  const std::string dir = engine_dir(d);
  lh::ensure_dir(dir + "/_pkg");
  std::string pkg = dir + "/_pkg/" +
                    b->files[0].url.substr(b->files[0].url.find_last_of('/') + 1);
  InstallState st;
  st.state = "downloading";
  st.build = build;
  for (auto& f : b->files) st.total += f.size;
  set_inst_state(d, st);
  logf("family %s: ставлю «%s» (%llu МБ)", d.id.c_str(), build.c_str(),
       (unsigned long long)(st.total >> 20));
  if (!lh::dl::download(b->files[0].url, pkg, b->files[0].sha256,
                        [&](const lh::dl::Progress& p) {
                          std::lock_guard l(g_inst_mtx);
                          InstallState& s = g_inst[d.id];
                          s.done = p.done;
                          s.total = st.total;
                          s.speed = p.speed;
                          return true;
                        },
                        err)) {
    if (err == "остановлено") {
      set_inst_state(d, {"idle"});
      return false;
    }
    set_inst_state(d, {"error", build, 0, 0, 0, err});
    return false;
  }
  {
    std::lock_guard l(g_inst_mtx);
    g_inst[d.id].state = "extracting";
  }
  if (!install_from_pkg(d, pkg, m.release, err)) {
    set_inst_state(d, {"error", build, 0, 0, 0, err});
    return false;
  }
  std::error_code ec;
  fs::remove_all(dir + "/_pkg", ec);
  if (d.uv_sync) {
    std::lock_guard l(g_inst_mtx);
    g_inst[d.id].state = "extracting";
  }
  std::string uerr;
  if (!env_sync(d, uerr)) {
    // Движок установлен, окружение нет: ребёнок без .venv не поднимется —
    // честный error с подсказкой, повтор установки или ручной uv sync докатят.
    set_inst_state(d, {"error", build, 0, 0, 0, uerr});
    err = uerr;
    return false;
  }
  set_inst_state(d, {"idle"});
  logf("family %s: «%s» готов", d.id.c_str(), build.c_str());
  return true;
}

// --- Слот: загрузка/выгрузка/апстрим -------------------------------------------

std::string prefixed_id(const family::FamilyDesc& d, const std::string& stem) {
  return d.id_prefix + stem;
}

std::string canonical_id(const family::FamilyDesc& d, const std::string& raw) {
  if (!d.id_prefix.empty() && raw.rfind(d.id_prefix, 0) == 0) return raw.substr(d.id_prefix.size());
  return raw;
}

// Карта резидента: пер-модельный main-gpu; иначе — карта дескрипторной
// архитектуры по умолчанию (basalt — Blackwell sm_120: без явного пина CUDA
// взял бы карту 0, которой у стенда может быть старый Ada). Нет такой — 0.
static int default_gpu(const family::FamilyDesc& d) {
  std::vector<hw::Gpu> gpus = hw::query_all();
  for (auto& g : gpus)
    if (g.cc_major == 12) return g.index;
  return 0;
}
static int gpu_for(const family::FamilyDesc& d, const std::string& model_path) {
  int ov = sup::override_main_gpu_for_path(model_path);
  return ov >= 0 ? ov : default_gpu(d);
}

// Список карт из секционной настройки «gpu» («1,0» — main первым, «all» —
// все карты NVIDIA). Пусто — настройка не задана. multi — карт больше одной:
// рантайм не ставит CUDA_VISIBLE_DEVICES, basalt раскладывает сам.
static std::set<int> gpu_cards_of(const std::string& model_path, bool& multi) {
  multi = false;
  std::set<int> out;
  std::string v = sup::family_setting_for_path(model_path, "gpu");
  if (v.empty()) return out;
  if (v == "all") {
    for (auto& g : hw::query_all())
      if (g.nvidia) out.insert(g.index);
  } else {
    size_t pos = 0;
    while (pos <= v.size()) {
      size_t comma = v.find(',', pos);
      std::string tok = v.substr(pos, comma == std::string::npos
                                           ? std::string::npos
                                           : comma - pos);
      try {
        out.insert(std::stoi(tok));
      } catch (...) {}
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  multi = out.size() > 1;
  return out;
}

// Окружение ребёнка: карта по UUID (изоляция от чужих контекстов ggml-CUDA),
// LD_LIBRARY_PATH — каталог бинарника + каталог cuBLAS из настроек.
static std::vector<std::pair<std::string, std::string>> child_env(
    const family::FamilyDesc& d, const std::string& exe, int gpu,
    bool skip_cvd = false) {
  auto env = lh::engine_child_env(exe);
  std::vector<hw::Gpu> gpus = hw::query_all();
  if (!skip_cvd && gpu >= 0 && gpu < (int)gpus.size() && !gpus[gpu].uuid.empty())
    env.push_back({"CUDA_VISIBLE_DEVICES", gpus[gpu].uuid});
  const config::Config cfg = config::current();
  std::string cublas = cfg.basalt_cublas.empty()
                           ? std::string()
                           : expand_env(config::resolve_path(cfg.basalt_cublas));
  if (!cublas.empty()) {
    bool found = false;
    for (auto& kv : env)
      if (kv.first == "LD_LIBRARY_PATH") {
        kv.second = cublas + ":" + kv.second;
        found = true;
      }
    if (!found) env.push_back({"LD_LIBRARY_PATH", cublas});
  }
  return env;
}

// Готовность: GET health_path, JSON-поле (пустое поле — «200 = готов»).
static bool health_ready(const family::FamilyDesc& d, int port,
                         const std::string& key, std::string& err) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_connection_timeout(std::chrono::milliseconds(500));
  cli.set_read_timeout(std::chrono::milliseconds(1000));
  httplib::Headers h;
  if (!key.empty()) h = {{"Authorization", "Bearer " + key}};
  auto res = cli.Get(d.health_path.c_str(), h);
  if (!res) {
    err = "ребёнок не отвечает";
    return false;
  }
  if (res->status != 200) {
    err = "health " + std::to_string(res->status);
    return false;
  }
  if (d.health_ready_field.empty()) return true;
  try {
    auto j = nlohmann::json::parse(res->body);
    if (!j.contains(d.health_ready_field)) {
      err = "health без поля «" + d.health_ready_field + "»";
      return false;
    }
    const auto& v = j[d.health_ready_field];
    if (d.health_ready_value.empty())
      return v.is_boolean() ? v.get<bool>() : false;
    if (v.is_string()) return v.get<std::string>() == d.health_ready_value;
    if (v.is_boolean())
      return v.get<bool>() == (d.health_ready_value == "true");
    err = "поле «" + d.health_ready_field + "» не готово";
    return false;
  } catch (const std::exception& e) {
    err = std::string("health не разбирается: ") + e.what();
    return false;
  }
}

// Ждать готовность: параллельно смерть ребёнка. Класс смерти — с подсказкой
// про cuBLAS, если ребёнок споткнулся об него (частый первый запуск).
static bool wait_ready(const family::FamilyDesc& d, proc::Child& c, int port,
                       const std::string& key, int timeout_ms, std::string& err) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    int code = 0;
    if (c.exited(code)) {
      std::string tail = c.log_tail();
      err = "ребёнок умер при загрузке (код " + std::to_string(code) + "): " +
            proc::last_meaningful_line(tail);
      for (auto& l : proc::tail_lines(tail, 4))
        logf("family %s: хвост ребёнка: %s", d.id.c_str(), l.c_str());
      if (tail.find("cublas") != std::string::npos ||
          tail.find("cuBLAS") != std::string::npos ||
          tail.find("libcublas") != std::string::npos)
        err += " — cuBLAS из CUDA 13 не найден: установите пакет cuBLAS или "
               "задайте [general] " + d.id + "-cublas";
      return false;
    }
    std::string herr;
    if (health_ready(d, port, key, herr)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  err = "ребёнок не отчитался готовностью за " + std::to_string(timeout_ms / 1000) + " с";
  return false;
}

std::vector<std::pair<std::string, std::string>> scan_models(
    const family::FamilyDesc& d) {
  std::vector<std::pair<std::string, std::string>> out;
  if (d.container.trunk_ext.empty()) return out;
  const config::Config cfg = config::current();
  std::string dir = config::models_dir_resolved(cfg);
  std::error_code ec;
  if (!fs::exists(dir, ec)) return out;
  const std::string ext = d.container.trunk_ext;
  for (auto& e : fs::recursive_directory_iterator(dir, ec)) {
    if (!e.is_regular_file()) continue;
    std::string p = e.path().string();
    if (p.size() <= ext.size() ||
        p.compare(p.size() - ext.size(), ext.size(), ext) != 0)
      continue;
    std::string stem = e.path().stem().string();
    // Часть пака (NAME-NN, NN ≥ 02) — не модель: движок открывает часть 1
    // (NAME-01 — сама модель) и находит остальные по имени. Имя модели —
    // стем без суффикса части.
    if (d.container.part_style == "dash2" && stem.size() > 3) {
      size_t dash = stem.rfind('-');
      if (dash != std::string::npos && stem.size() - dash - 1 == 2) {
        bool digits = true;
        for (size_t k = dash + 1; k < stem.size(); ++k)
          digits = digits && stem[k] >= '0' && stem[k] <= '9';
        if (digits) {
          if (stem.compare(dash + 1, 2, "01") != 0) continue;
          stem = stem.substr(0, dash);
        }
      }
    }
    out.push_back({p, stem});
  }
  std::sort(out.begin(), out.end(),
            [](auto& a, auto& b) { return a.second < b.second; });
  return out;
}

std::vector<std::string> parts_of(const family::FamilyDesc& d,
                                  const std::string& trunk) {
  std::vector<std::string> out;
  if (d.container.part_style != "dash2" || d.container.trunk_ext.empty()) return out;
  std::string stem = std::filesystem::path(trunk).stem().string();
  size_t dash = stem.rfind('-');
  if (dash != std::string::npos && stem.size() - dash - 1 == 2)
    stem = stem.substr(0, dash); // NAME-01 → NAME
  std::string dir = trunk.substr(0, trunk.find_last_of('/'));
  std::error_code ec;
  for (auto& e : std::filesystem::directory_iterator(dir.empty() ? "." : dir, ec)) {
    std::string fn = e.path().filename().string();
    if (fn.size() <= stem.size() + 9) continue; // «-NN» + ext
    if (fn.compare(0, stem.size(), stem) != 0) continue;
    std::string tail = fn.substr(stem.size());
    if (tail[0] != '-' || tail[1] == '0' && tail[2] == '1') continue;
    if (tail.compare(tail.size() - d.container.trunk_ext.size(),
                     d.container.trunk_ext.size(), d.container.trunk_ext) != 0)
      continue;
    std::string nn = tail.substr(1, tail.size() - 1 - d.container.trunk_ext.size());
    if (nn.size() != 2 || nn.find_first_not_of("0123456789") != std::string::npos)
      continue;
    out.push_back(e.path().string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string resolve_model(const family::FamilyDesc& d, const std::string& raw) {
  std::string stem = canonical_id(d, raw);
  for (auto& [path, s] : scan_models(d))
    if (s == stem) return path;
  return {};
}

static void stop_locked(Slot& s) {
  if (s.child) {
    s.child->stop_tree();
    s.child.reset();
  }
  s.port = 0;
  s.api_key.clear();
  s.model_id.clear(); // стейл-id у выгруженного слота — резолв «mine» в статусах
  s.bytes = 0;        // форма прошлого резидента не переживает останов (М2):
  s.cards.clear();    // slot_bytes/статус выгруженного слота честны
  s.elastic = false;
  s.vram_trace = 0;
  if (s.st != "Unloaded" && s.st != "Error") s.st = "Unloaded";
}

// Флаги настроек семьи — один цикл для загрузки и пробы: значение — проба
// (req) → секция модели → умолчание дескриптора; нет нигде — флага нет
// (умолчание пака). Валидация по правилу дескриптора; false — значение вне
// правила (err): загрузка/проба отказывают, ребёнок с битым флагом всё равно
// умер бы.
static bool append_setting_flags(const family::FamilyDesc& d,
                                 const std::string& model_path,
                                 const std::map<std::string, std::string>& req,
                                 std::vector<std::string>& argv, std::string& err) {
  for (auto& [name, spec] : d.settings) {
    std::string val;
    auto it = req.find(name);
    if (it != req.end() && !it->second.empty()) val = it->second;
    if (val.empty()) val = sup::family_setting_for_path(model_path, name);
    if (val == "-") continue; // секция подавила: флага нет, и умолчание дескриптора не едет
    if (val.empty()) val = spec.def;
    if (val.empty()) continue; // нет ни пробы, ни секции, ни умолчания — флага нет
    if (!family::setting_value_ok(spec.rule, val)) {
      err = "настройка «" + name + "»: значение «" + val +
            "» вне правила «" + spec.rule + "»";
      return false;
    }
    if (spec.rule == "switch") {
      // Переключатель: «on» — флаг без значения, «off» — флага нет.
      if (val == "on") argv.push_back(spec.flag);
      continue;
    }
    argv.push_back(spec.flag);
    argv.push_back(val);
  }
  // extra-args секции модели: дословный хвост любых флагов движка, разбитый
  // по пробелам (значения с пробелами не поддерживаются — как у llama).
  // Канал ко ВСЕМ флагам движка без расширения дескриптора; проба получает
  // тот же хвост — судит тот спавн, что поедет.
  std::string ea = sup::family_setting_for_path(model_path, "extra-args");
  size_t pos = 0;
  while (pos <= ea.size()) {
    size_t sp = ea.find(' ', pos);
    std::string tok = ea.substr(pos, sp == std::string::npos ? std::string::npos
                                                             : sp - pos);
    if (!tok.empty()) argv.push_back(tok);
    if (sp == std::string::npos) break;
    pos = sp + 1;
  }
  return true;
}

bool load_pipeline(const family::FamilyDesc& d, const std::string& model_path,
                   std::string& err, int* http_status) {
  const std::string exe = exe_path(d);
  if (exe.empty()) {
    err = "движок «" + d.id + "» не установлен — установите: lhctl engine install " + d.id;
    return false;
  }
  modelfacts::Facts f;
  if (!modelfacts::facts_for(model_path, f, err)) return false;

  // Очередь будки descriptor-семей: конкурент чужой загрузки занимает место
  // в Lot и ждёт её исхода с TTL. Билет гейта «загрузка/установка не
  // совпадают» ждун не держит (как у llama: парковка установку не держит) —
  // гейт берёт только тот, кто грузит сам.
  const void* lot_ticket = nullptr;
  uint64_t lot_gen = 0;
  std::chrono::steady_clock::time_point ttl_deadline{};
  bool was_waiter = false;
  auto leave_lot = [&] {
    if (!lot_ticket) return;
    g_wake_lot.leave(lot_ticket);
    metrics::queue_depth(d.id, (int)g_wake_lot.depth(d.id));
    lot_ticket = nullptr;
  };
  GateTicket gate;
  int gpu = gpu_for(d, model_path);
  bool multi_gpu = false;
  std::set<int> fam_cards = gpu_cards_of(model_path, multi_gpu);
  // Семья сама назвала карты («0», «1,0», all) — CVD-пин/судимость по ним:
  // настройка адресует nvidia-smi, а движок с CVD-пином видит пин-нутую
  // карту своей нулевой; иначе «gpu = 0» молча ехало на умолчание
  // (поймано приёмкой lh2: флаг --gpu 0 у ребёнка, CVD — карта 1).
  if (!fam_cards.empty()) gpu = *fam_cards.begin(); // main — первая карта списка

  for (;;) {
    std::string st;
    {
      std::lock_guard l(g_slot_mtx);
      Slot& s = g_slots[d.id];
      st = s.st;
      if (s.st == "Loaded" && s.model_path == model_path) {
        s.last_used = std::chrono::steady_clock::now();
        leave_lot();
        return true;
      }
      // Разбудленный ждун не ретраит упавшую чужую попытку сам (шторм
      // серийных попыток): её исход — готовый ответ. Свежий запрос ретраит
      // как прежде. То же для неудавшейся будки из сна.
      if (was_waiter && s.st == "Error") {
        err = s.error.empty() ? "загрузка «" + d.id + "» не удалась" : s.error;
        if (http_status) *http_status = 503;
        leave_lot();
        return false;
      }
      if (was_waiter && s.st == "Asleep" && !s.error.empty()) {
        err = s.error;
        if (http_status) *http_status = 503;
        leave_lot();
        return false;
      }
    }
    if (st == "Asleep") {
      // Будить только свою модель (С2): будка чужой спящей — полная цена
      // (до 120 с, выселение чужих резидентов) ради немедленного останова
      // разбуженного. Чужую спящую остановит блок захвата ниже — дёшево,
      // без восстановления VRAM, и грузится запрошенная.
      bool same_model = false;
      {
        std::lock_guard l(g_slot_mtx);
        same_model = g_slots[d.id].model_path == model_path;
      }
      if (same_model) {
        // Будка из сна: выселить незанятых llama-резидентов карт слота,
        // /wake, слот Loaded. Неудача — честный отказ (слот остаётся Asleep
        // с причиной; свежий запрос повторит будку).
        std::string werr;
        if (!wake(d, werr)) {
          err = werr;
          if (http_status) *http_status = 503;
          leave_lot();
          return false;
        }
        continue; // пересчитать: Loaded — идемпотентный успех выше
      }
    }
    if (st == "Loading" || st == "Waking") {
      if (gate.held()) gate.release();
      config::Config cfg = config::current();
      if (cfg.queue_ttl <= 0) {
        // Очередь выключена — семантика llama: мгновенный честный отказ.
        err = "идёт загрузка «" + d.id +
              "» — очередь пробуждения выключена (queue-ttl 0)";
        if (http_status) *http_status = 503;
        leave_lot();
        return false;
      }
      if (!lot_ticket && g_wake_lot.depth(d.id) >= (size_t)cfg.queue_depth) {
        err = "очередь будки «" + d.id + "» полна (" +
              std::to_string(cfg.queue_depth) + " ждущих) — повторите позже";
        if (http_status) *http_status = 503;
        leave_lot();
        return false;
      }
      if (!lot_ticket) {
        lot_ticket = g_wake_lot.enter(d.id);
        if (!lot_ticket) {
          err = "очередь будки полна — повторите позже";
          if (http_status) *http_status = 503;
          return false;
        }
        lot_gen = g_wake_lot.generation_snapshot();
        ttl_deadline = std::chrono::steady_clock::now() +
                       std::chrono::seconds(cfg.queue_ttl);
        metrics::queue_depth(d.id, (int)g_wake_lot.depth(d.id));
        logf("family %s: запрос ждёт чужую загрузку (TTL %d с)", d.id.c_str(),
             cfg.queue_ttl);
      }
      if (std::chrono::steady_clock::now() >= ttl_deadline ||
          g_wake_lot.wait(lot_ticket, ttl_deadline, lot_gen) ==
              park::Lot::Wake::Expired) {
        metrics::queue_timeout(d.id);
        err = "очередь будки «" + d.id + "»: истекло ожидание загрузки (TTL " +
              std::to_string(cfg.queue_ttl) + " с)";
        if (http_status) *http_status = 504;
        leave_lot();
        return false;
      }
      was_waiter = true;
      continue; // будка: пересчитать состояние (Loaded/Error/снова Loading)
    }
    // Стало грузить сам: гейт — на всю попытку.
    if (!gate.held() && !gate.acquire(GateTicket::Kind::Load, err)) {
      leave_lot();
      return false;
    }
    {
      // Занять слот атомарно: между снимком и отметкой Loading конкурент мог
      // успеть первым — тогда встанем в его очередь с тем же тикетом.
      std::unique_lock l(g_slot_mtx);
      Slot& s = g_slots[d.id];
      if (s.st == "Loading" || s.st == "Waking") continue;
      if (s.st == "Loaded" && s.model_path == model_path) {
        s.last_used = std::chrono::steady_clock::now();
        leave_lot();
        return true;
      }
      // Занятая модель не останавливается: инвариант «занятое не выселяется».
      // Проверка — по СТАРОМУ резиденту: свой запрос уже пометил НОВУЮ модель
      // занятой (BusyModel в прокси ставится до будки).
      if (s.st == "Loaded" && sup::model_busy(s.model_id) &&
          s.model_path != model_path) {
        err = "модель «" + s.model_id +
              "» занята запросом — смена запрещена (lhctl unload или дождитесь)";
        leave_lot();
        return false;
      }
      // Смена = останов старого ребёнка: его память нужна новому.
      stop_locked(s);
      s.st = "Loading";
      s.model_path = model_path;
      s.model_id = prefixed_id(d, f.id);
      s.gpu = gpu;
      s.cards = fam_cards.empty() ? std::set<int>{gpu} : fam_cards;
      s.bytes = f.bytes;
      s.elastic = false;
      s.error.clear();
      g_slot_cv.notify_all();
    }
    break; // слот наш — спавн
  }
  leave_lot(); // место ждуну больше не нужно — этот запрос грузит сам
  // Освободить карту от хвостов прежнего ребёнка (образ try_attempt: «ребёнок
  // держал N МиБ» — цель по факту, не по плану). basalt serve перевыполняет
  // движок дочерним процессом: смерть serve осиротевший движок оставляет с
  // VRAM на карте — подметание сирот под каталогом движка до settle.
  proc::sweep_orphans(engine_dir(d));
  // Освободить карты от незанятых llama-резидентов (образ image-спавна):
  // семейный конвейер минует лестницу — выселение делает сам; занятые
  // остаются, ребёнок тогда честно упадёт при загрузке.
  {
    std::vector<std::string> ev_busy;
    sup::evict_idle_residents(fam_cards.empty() ? std::set<int>{gpu} : fam_cards,
                              gpu, f.bytes, "«" + f.id + "»", &ev_busy);
    sup::vram_settle(0, gpu);
  }

  int port = lh::free_tcp_port(d.port_lo, d.port_hi);
  if (!port) {
    err = "нет свободного порта для " + d.id;
    {
      std::lock_guard l(g_slot_mtx);
      g_slots[d.id].st = "Error";
      g_slots[d.id].error = err;
      g_slot_cv.notify_all();
      wake_waiters(d);
    }
    sup::save_resident_state();
    return false;
  }
  std::string key = lh::random_hex(32);
  const long long ov_ctx = sup::override_ctx_for_path(model_path);
  const long long max_ctx = ov_ctx > 0 ? ov_ctx : (long long)d.default_context;
  std::map<std::string, std::string> vars = {
      {"model", model_path},
      {"port", std::to_string(port)},
      {"host", "127.0.0.1"},
      {"api_key", key},
      {"max_context", std::to_string(max_ctx)}};
  std::vector<std::string> argv_full;
  if (!family::substitute_spawn(d, vars, argv_full, err)) {
    {
      std::lock_guard l(g_slot_mtx);
      g_slots[d.id].st = "Error";
      g_slots[d.id].error = err;
      g_slot_cv.notify_all();
      wake_waiters(d);
    }
    sup::save_resident_state();
    return false;
  }
  // argv шаблона несёт argv[0] (имя бинарника — источник для locate_exe);
  // Child::start принимает хвост без argv[0] — exe сам становится argv[0].
  std::vector<std::string> argv(argv_full.begin() + 1, argv_full.end());
  // Настройки семьи: секция модели → умолчание дескриптора → флаги спавна.
  // Отказ ошибочной настройки — отказ загрузки (ребёнок с невалидным флагом
  // всё равно умер бы).
  // Одиночная карта семействной настройки («gpu = 0»): CVD уже изолировал её, и в нумерации ребёнка она 0 -
  // флаг --gpu с номером nvidia-smi был бы вне диапазона. Маркер «-» подавляет и секцию, и умолчание.
  std::map<std::string, std::string> spawn_settings;
  if (fam_cards.size() == 1) spawn_settings["gpu"] = "-";
  if (!append_setting_flags(d, model_path, spawn_settings, argv, err)) {
    {
      std::lock_guard l(g_slot_mtx);
      g_slots[d.id].st = "Error";
      g_slots[d.id].error = err;
      g_slot_cv.notify_all();
      wake_waiters(d);
    }
    sup::save_resident_state();
    return false;
  }
  // Lending VRAM: слот помнит флаг (скан ПОСЛЕ настроек — флаг добавляет
  // append_setting_flags) — лестница жмёт кэш резервом только у эластичного
  // ребёнка.
  bool elastic_requested = false;
  for (const std::string& a : argv)
    if (a == "--vram-elastic") elastic_requested = true;
  auto slot_child = std::make_unique<proc::Child>();
  if (!slot_child->start(exe, argv, child_env(d, exe, gpu, multi_gpu))) {
    err = "спавн не удался: " + exe;
    {
      std::lock_guard l(g_slot_mtx);
      g_slots[d.id].st = "Error";
      g_slots[d.id].error = err;
      g_slot_cv.notify_all();
      wake_waiters(d);
    }
    sup::save_resident_state();
    return false;
  }
  std::string werr;
  if (!wait_ready(d, *slot_child, port, key, 300000, werr)) {
    err = werr;
    slot_child->stop_tree();
    {
      std::lock_guard l(g_slot_mtx);
      Slot& s = g_slots[d.id];
      s.st = "Error";
      s.error = err;
      s.child.reset();
      s.port = 0;
      g_slot_cv.notify_all();
      wake_waiters(d);
    }
    sup::save_resident_state();
    logf("family %s: загрузка «%s» не удалась: %s", d.id.c_str(),
         f.id.c_str(), err.c_str());
    return false;
  }
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    s.st = "Loaded";
    s.port = port;
    s.api_key = key;
    s.child = std::move(slot_child);
    s.elastic = elastic_requested;
    s.last_used = std::chrono::steady_clock::now();
    g_slot_cv.notify_all();
    wake_waiters(d);
  }
  // Резидентория: семейный Loaded входит в общий список state.json
  // (save_resident_state читает resident_path под своим g_slot_mtx —
  // зовём вне нашего лока).
  sup::save_resident_state();
  // Факты формы из метрик ребёнка — строка в журнал (Prometheus-карта
  // дескриптора; движок сам управляет размещением — факты, не план).
  std::string note;
  {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(std::chrono::milliseconds(500));
    cli.set_read_timeout(std::chrono::milliseconds(1000));
    auto res = cli.Get(d.metrics.path.c_str(),
                       httplib::Headers{{"Authorization", "Bearer " + key}});
    if (res && res->status == 200) {
      GaugeFacts gf = gauge_facts(d, res->body);
      if (gf.have_kv) note += ", KV " + std::to_string(gf.kv_bytes >> 20) + " МиБ";
      if (gf.have_experts)
        note += ", эксперты в RAM " + std::to_string(gf.experts_ram >> 20) + " МиБ";
    }
  }
  logf("family %s: «%s» загружена (%u МиБ, карта %d, порт %d)%s", d.id.c_str(),
       f.id.c_str(), (unsigned)(f.bytes >> 20), gpu, port, note.c_str());
  return true;
}

bool unload(const family::FamilyDesc& d, std::string& err) {
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st == "Loading") {
      err = "загрузка идёт — дождитесь";
      return false;
    }
    if (s.st == "Loaded" && sup::model_busy(s.model_id)) {
      err = "модель «" + s.model_id + "» занята запросом";
      return false;
    }
    stop_locked(s);
    wake_waiters(d);
  }
  sup::save_resident_state();
  return true;
}

bool upstream(const family::FamilyDesc& d, int& port, std::string& key,
              std::string& err) {
  std::unique_lock l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  if (s.st == "Loaded" && s.port > 0) {
    port = s.port;
    key = s.api_key;
    s.last_used = std::chrono::steady_clock::now();
    return true;
  }
  if (s.st == "Loading" || s.st == "Waking") {
    // Чужая загрузка/будка: дождаться исхода. Основная очередь ждунов — в
    // load_pipeline (Lot); здесь — дожимающий дедлайн того же ключа
    // queue-ttl (0 — прежние 300 с), не бесконечное ожидание.
    int wait_s = 300;
    {
      config::Config c = config::current();
      if (c.queue_ttl > 0) wait_s = c.queue_ttl;
    }
    g_slot_cv.wait_for(l, std::chrono::seconds(wait_s),
                       [&] { return g_slots[d.id].st != "Loading" &&
                                    g_slots[d.id].st != "Waking"; });
    if (g_slots[d.id].st == "Loaded" && g_slots[d.id].port > 0) {
      port = g_slots[d.id].port;
      key = g_slots[d.id].api_key;
      g_slots[d.id].last_used = std::chrono::steady_clock::now();
      return true;
    }
    err = g_slots[d.id].error.empty() ? "загрузка не удалась" : g_slots[d.id].error;
    return false;
  }
  err = s.error.empty() ? "модель не загружена" : s.error;
  return false;
}

// HTTP к ребёнку (контролы движка: /sleep /wake /v1/vram живут на том же
// порту в однопортовом режиме страницы). 0 — не достучались.
static int child_http(const family::FamilyDesc& d, const char* method, int port,
                      const std::string& key, const std::string& path,
                      const std::string& body, std::string* resp,
                      int timeout_ms) {
  (void)d;
  httplib::Client cli("127.0.0.1", port);
  cli.set_connection_timeout(std::chrono::milliseconds(2000));
  cli.set_read_timeout(std::chrono::milliseconds(timeout_ms));
  cli.set_write_timeout(std::chrono::milliseconds(5000));
  httplib::Request r;
  r.method = method;
  r.path = path;
  r.headers.emplace("Authorization", "Bearer " + key);
  if (!body.empty()) {
    r.headers.emplace("Content-Type", "application/json");
    r.body = body;
  }
  auto res = cli.send(r);
  if (!res) return 0;
  if (resp) *resp = res->body;
  return res->status;
}

// Снимки слота под локом: pid дерева ребёнка (след VRAM меряет hw) и байты
// пака (оценка отданного при останове — как прежде).
static int child_pid_of(const family::FamilyDesc& d) {
  std::lock_guard l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  return s.child ? (int)s.child->pid() : 0;
}
static uint64_t slot_bytes(const family::FamilyDesc& d) {
  std::lock_guard l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  return s.bytes;
}
// След спящего (М2): фактический след при засыпании; NVML недоступен —
// прежняя оценка размером пака.
static uint64_t slot_wake_trace(const family::FamilyDesc& d) {
  std::lock_guard l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  return s.vram_trace > 0 ? s.vram_trace : s.bytes;
}

bool sleep(const family::FamilyDesc& d, std::string& err) {
  int port = 0;
  std::string key, model_id;
  int pid = 0;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st != "Loaded" || !s.child) {
      err = "модель не загружена";
      return false;
    }
    if (sup::model_busy(s.model_id)) {
      err = "модель «" + s.model_id + "» занята запросом — сон запрещён";
      return false;
    }
    port = s.port;
    key = s.api_key;
    model_id = s.model_id;
    pid = s.child ? (int)s.child->pid() : 0;
  }
  // След в VRAM при засыпании (М2): need будки и «отданное сном» —
  // фактический след; размер пака завышает на экспертах в RAM. 0 — NVML
  // недоступен: потребители откатываются к размеру пака.
  const uint64_t trace = pid > 0 ? hw::process_vram(pid) : 0;
  std::string resp;
  const int code = child_http(d, "POST", port, key, "/sleep", "{}", &resp, 30000);
  if (code != 200) {
    err = "сон не удался (HTTP " + std::to_string(code) + "): " + resp;
    return false;
  }
  bool moved = false;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st == "Loaded") {
      s.st = "Asleep";
      s.slept_at = std::chrono::steady_clock::now(); // срок ступени останова — от сюда (Д1)
      if (trace > 0) s.vram_trace = trace;
      s.error.clear();
      moved = true;
    }
    g_slot_cv.notify_all();
    wake_waiters(d);
  }
  if (!moved) {
    // За время HTTP-вызова слот выгрузили или сменили модель: рапорт «спит»
    // был бы ложью, а возвращённый размер — чужим резидентом (С4).
    err = "состояние слота изменилось во время сна";
    return false;
  }
  // Резидентория: спящий из списка Loaded уходит (рестарт его не грузит —
  // разговоры в мёртвом процессе всё равно потеряны).
  sup::save_resident_state();
  logf("family %s: «%s» спит — VRAM освобождена, процесс и разговоры живы",
       d.id.c_str(), model_id.c_str());
  return true;
}

bool wake(const family::FamilyDesc& d, std::string& err) {
  int port = 0;
  std::string key, model_id;
  std::set<int> cards;
  int main_gpu = 0;
  uint64_t bytes = 0;
  {
    std::unique_lock l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st == "Loaded") return true; // уже бодрствует — идемпотентно
    if (s.st == "Waking") {
      // Чужая будка идёт — это не отказ, а идущая работа (Д3): дожидаемся её
      // исхода и возвращаем факт. Дедлайн — тот же ключ queue-ttl, что у
      // дожима upstream() (0 — прежние 300 с).
      int wait_s = 300;
      {
        config::Config c = config::current();
        if (c.queue_ttl > 0) wait_s = c.queue_ttl;
      }
      g_slot_cv.wait_for(l, std::chrono::seconds(wait_s),
                         [&] { return g_slots[d.id].st != "Waking"; });
      if (g_slots[d.id].st == "Loaded") return true;
      if (g_slots[d.id].st == "Waking") {
        err = "будка «" + g_slots[d.id].model_id +
              "» идёт дольше дедлайна — повторите позже";
        return false;
      }
      if (g_slots[d.id].st == "Unloaded") {
        // Будку остановили на ходу (unload при Waking легален) — причина
        // ждунам по имени события, не безликое «не удалась» (М1).
        err = "модель выгружена во время будки";
        return false;
      }
      err = g_slots[d.id].error.empty() ? "будка не удалась"
                                        : g_slots[d.id].error;
      return false;
    }
    if (s.st != "Asleep" || !s.child) {
      err = "модель не спит";
      return false;
    }
    // Гварда занятости здесь нет и не нужно: у спящего не может быть
    // генерации (ребёнок отвечает 503), busy-метки — ждущие будки запросы,
    // включая сам вызвавший (BusyModel в прокси ставится до будки).
    s.st = "Waking";
    g_slot_cv.notify_all();
    port = s.port;
    key = s.api_key;
    model_id = s.model_id;
    cards = s.cards.empty() ? std::set<int>{s.gpu} : s.cards;
    main_gpu = s.gpu;
    // Нужда выселения — след ребёнка при засыпании (М2): размер пака
    // завышает на экспертах в RAM и выгоняет лишних llama-резидентов.
    bytes = s.vram_trace > 0 ? s.vram_trace : s.bytes;
  }
  // Мирная попытка без жертв: у свободных карт /wake проходит сам. Отказ —
  // незанятые llama-резиденты карт слота выселяются общим циклом (LRU, с
  // парковкой KV), занятые остаются — вторая попытка тогда честно откажет,
  // слот вернётся в Asleep с причиной.
  std::string resp;
  int code = child_http(d, "POST", port, key, "/wake", "{}", &resp, 120000);
  if (code != 200) {
    std::vector<std::string> ev_busy;
    sup::evict_idle_residents(cards, main_gpu, bytes,
                              "будки «" + model_id + "»", &ev_busy);
    sup::vram_settle(0, main_gpu);
    logf("family %s: будка «%s»: первая попытка не прошла (HTTP %d) — "
         "выселяю незанятых с карт и повторяю", d.id.c_str(),
         model_id.c_str(), code);
    code = child_http(d, "POST", port, key, "/wake", "{}", &resp, 120000);
  }
  bool moved = false;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st == "Waking") {
      if (code == 200) {
        s.st = "Loaded";
        s.error.clear();
        s.last_used = std::chrono::steady_clock::now();
      } else {
        s.st = "Asleep";
        s.error = "будка не удалась (HTTP " + std::to_string(code) + "): " + resp;
      }
      moved = true;
    }
    g_slot_cv.notify_all();
    wake_waiters(d);
  }
  if (!moved) {
    // Слот за время HTTP-вызова остановили (unload при Waking легален):
    // рапорт «разбужена» и 200 маршруту были бы ложью по Unloaded (М1).
    err = "состояние слота изменилось во время будки";
    return false;
  }
  if (code != 200) {
    err = "будка не удалась (HTTP " + std::to_string(code) + "): " + resp;
    return false;
  }
  sup::save_resident_state();
  logf("family %s: «%s» разбужена — VRAM восстановлена", d.id.c_str(),
       model_id.c_str());
  return true;
}

int vram_reserve(const family::FamilyDesc& d, const long long* reserve_mib,
                 int wait_s, std::string& resp, std::string& err) {
  int port = 0;
  std::string key;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if ((s.st != "Loaded" && s.st != "Asleep") || !s.child) {
      err = "модель не загружена";
      return 0;
    }
    port = s.port;
    key = s.api_key;
  }
  const std::string body =
      reserve_mib ? "{\"reserve_mib\": " + std::to_string(*reserve_mib) + "}"
                  : "{\"reserve_mib\": null}";
  int code = child_http(d, "POST", port, key, "/v1/vram", body, &resp,
                        wait_s > 0 ? (wait_s + 5) * 1000 : 15000);
  if (code == 0) {
    err = "ребёнок не отвечает";
    return 0;
  }
  // 202 pending: применится после текущих запросов — эвикция дожидается
  // vram.pending == null (маршрут отвечает как есть, без ожидания). Запрос
  // не перепосылается: POST поверх ещё не применённого резерва — лишняя
  // нагрузка и риск перезаписи очереди резервов (С1); опрашивается статус.
  if (code == 202 && wait_s > 0) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(wait_s);
    while (std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      std::string st_resp;
      const int scode = child_http(d, "GET", port, key, "/v1/status", "",
                                   &st_resp, 3000);
      if (scode == 200) {
        try {
          auto j = nlohmann::json::parse(st_resp);
          const auto& vr = j.value("vram", nlohmann::json::object());
          if (!vr.contains("pending") || vr["pending"].is_null()) {
            if (vr.contains("error") && !vr["error"].is_null() &&
                !vr["error"].get<std::string>().empty()) {
              err = "движок отказал резерву: " +
                    vr["error"].get<std::string>();
              return 400;
            }
            return code; // применился — как ответил начальный POST (202)
          }
        } catch (...) {}
      }
    }
    err = "резерв не применён за " + std::to_string(wait_s) + " с";
    return code; // фактический код ребёнка, не 202 вслепую (С1)
  }
  if (code >= 400) err = "движок отказал резерву (HTTP " + std::to_string(code) + ")";
  return code;
}

uint64_t evict_for_cards(const family::FamilyDesc& d, const std::set<int>& cards,
                         uint64_t need_bytes, const std::string& who,
                         bool* busy_blocked, std::string* model_id) {
  uint64_t freed = 0;
  int port = 0;
  std::string key, mid;
  bool try_reserve = false, try_sleep = false;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    bool mine = s.cards.empty() ? cards.count(s.gpu) > 0 : false;
    for (int c : s.cards)
      if (cards.count(c)) { mine = true; break; }
    if (!mine) return 0; // чужие карты — не наша жертва и не наш блокер
    if (s.st == "Waking") {
      // Будка в полёте — становящийся занятый (С1): не жертва и не
      // «свободно», лестница паркуется и пересчитывает картину после её
      // исхода; «свободно» здесь выталкивает llama-загрузку на карты,
      // которые будка прямо сейчас восстанавливает.
      if (busy_blocked) *busy_blocked = true;
      if (model_id) *model_id = s.model_id;
      return 0;
    }
    if ((s.st != "Loaded" && s.st != "Asleep") || !s.child) return 0;
    if (s.st == "Asleep") return 0; // VRAM уже отдана — не жертва и не блокер:
                                    // busy-метки спящего — ждущие будку запросы,
                                    // проверка занятости ПОСЛЕ сна (С3) вела бы
                                    // ложный отказ лестнице «мешают занятые»
    if (sup::model_busy(s.model_id)) {
      if (busy_blocked) *busy_blocked = true;
      if (model_id) *model_id = s.model_id;
      return 0;
    }
    port = s.port;
    key = s.api_key;
    mid = s.model_id;
    // Мягкая ступень — резерв: разговоры и процесс живы, дешевле сна.
    // Семантика reserve на паре карт движком не заявлена — ступень только
    // для резидента одной карты.
    try_reserve = need_bytes > 0 && s.elastic && s.cards.size() == 1;
    try_sleep = true;
  }
  logf("family %s: «%s» уступает карты %s", d.id.c_str(), mid.c_str(),
       who.c_str());
  if (try_reserve) {
    const int pid = child_pid_of(d);
    const uint64_t before = pid > 0 ? hw::process_vram(pid) : 0;
    const long long mib = (long long)(std::min<uint64_t>(
        need_bytes >> 20, (1ull << 30)));
    std::string resp, rerr;
    const int code = vram_reserve(d, &mib, 10, resp, rerr);
    if (code == 200 || code == 202) {
      const uint64_t after = pid > 0 ? hw::process_vram(pid) : 0;
      freed = before > after ? before - after : 0;
      if (freed >= need_bytes) {
        logf("family %s: резерв %lld МиБ отдал %u МиБ — процесс и разговоры "
             "живы", d.id.c_str(), mib, (unsigned)(freed >> 20));
        return freed;
      }
      logf("family %s: резерв отдал %u из %u МиБ — мало, сон%s",
           d.id.c_str(), (unsigned)(freed >> 20),
           (unsigned)(need_bytes >> 20),
           rerr.empty() ? "" : ("; движок: " + rerr).c_str());
    } else {
      logf("family %s: резерв не применён (HTTP %d%s) — сон", d.id.c_str(),
           code, rerr.empty() ? "" : ("; движок: " + rerr).c_str());
    }
  }
  if (try_sleep) {
    const uint64_t already = freed; // отданное резервом — не считать дважды (С4)
    std::string serr;
    // «Отданное сном» — след при засыпании (М2): sleep() снимает его сам
    // и держит в слоте; размер пака — фолбэк без NVML, не главный ответ.
    if (sleep(d, serr)) return already + slot_wake_trace(d);
    freed = 0;
    // Сон не вышел (409/501/таймаут) — прежний останов-фолбэк: VRAM нужна
    // лестнице сейчас.
    logf("family %s: сон не удался (%s) — останов-фолбэк", d.id.c_str(),
         serr.c_str());
  }
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if ((s.st != "Loaded" && s.st != "Asleep") || !s.child) return 0;
    // Занятость перепроверяется под тем же локом, что и останов (Д2): между
    // первой проверкой и фолбэком проходят секунды HTTP — запрос мог успеть
    // пометить модель занятой; занятое не выселяется.
    if (sup::model_busy(s.model_id)) {
      if (busy_blocked) *busy_blocked = true;
      if (model_id) *model_id = s.model_id;
      return 0;
    }
    freed = s.bytes;
    stop_locked(s);
    wake_waiters(d);
  }
  sup::save_resident_state();
  return freed;
}

void tick_idle(const family::FamilyDesc& d) {
  const config::Config cfg = config::current();
  const int idle_min = cfg.basalt_idle_min;      // до сна
  const int stop_min = cfg.basalt_idle_stop_min; // спящего — до останова
  if (idle_min <= 0 && stop_min <= 0) return;
  bool do_stop = false;
  std::string mid;
  int slept_min = 0;
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (!s.child) return;
    if (sup::model_busy(s.model_id)) return;
    const auto now = std::chrono::steady_clock::now();
    // Срок сна — от перехода в сон (slept_at), срок ступени простоя — от
    // последнего запроса; ступени независимы (Д1).
    const IdleAction act = idle_tick_decision(
        s.st == "Loaded", s.st == "Asleep",
        std::chrono::duration_cast<std::chrono::seconds>(now - s.last_used),
        std::chrono::duration_cast<std::chrono::seconds>(now - s.slept_at),
        idle_min, stop_min, &slept_min);
    if (act == IdleAction::Sleep) {
      mid = s.model_id;
      // Сон исполняется вне лока (сам берёт g_slot_mtx).
    } else if (act == IdleAction::Stop) {
      do_stop = true;
      mid = s.model_id;
      stop_locked(s);
      wake_waiters(d);
    } else {
      return;
    }
  }
  if (do_stop) {
    logf("family %s: «%s» спит %d мин — останов (RAM-копия освобождена)",
         d.id.c_str(), mid.c_str(), slept_min);
    sup::save_resident_state();
    return;
  }
  std::string serr;
  if (sleep(d, serr))
    logf("family %s: «%s» простаивает %d мин — сон", d.id.c_str(),
         mid.c_str(), idle_min);
  else
    logf("family %s: «%s» сон не удался: %s", d.id.c_str(), mid.c_str(),
         serr.c_str());
}

nlohmann::json resident_json(const family::FamilyDesc& d) {
  std::lock_guard l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  nlohmann::json j = {{"state", s.st}, {"model", s.model_id},
                      {"port", s.port}, {"gpu", s.gpu},
                      {"bytes", s.bytes}};
  nlohmann::json cards = nlohmann::json::array();
  if (s.cards.empty()) cards.push_back(s.gpu);
  else for (int c : s.cards) cards.push_back(c);
  j["cards"] = std::move(cards);
  if (!s.error.empty()) j["error"] = s.error;
  return j;
}

std::string resident_path(const family::FamilyDesc& d) {
  std::lock_guard l(g_slot_mtx);
  Slot& s = g_slots[d.id];
  return s.st == "Loaded" ? s.model_path : std::string();
}

// --- Метрики -------------------------------------------------------------------

GaugeFacts gauge_facts(const family::FamilyDesc& d, const std::string& text) {
  GaugeFacts out;
  // Гейдж по имени и условию-ярлыкам: «имя{подстрока}» — ярлыки у ребёнка
  // могут идти в другом порядке, матчится имя и вхождение подстроки.
  auto grab_any = [&](const std::string& needle, auto& dst, bool& have) {
    if (needle.empty()) return;
    std::string name = needle, cond;
    size_t brace = needle.find('{');
    if (brace != std::string::npos) {
      name = needle.substr(0, brace);
      cond = needle.substr(brace);
    }
    for (size_t pos = 0; pos < text.size();) {
      size_t eol = text.find('\n', pos);
      if (eol == std::string::npos) eol = text.size();
      std::string line = text.substr(pos, eol - pos);
      pos = eol + 1;
      if (line.rfind(name, 0) != 0) continue;
      size_t sp = 0;
      if (line.size() > name.size() && line[name.size()] == '{') {
        // Ярлыки: имя{условие...} — условие должно встретиться внутри.
        size_t close = line.find('}', name.size());
        if (close == std::string::npos) continue;
        if (!cond.empty() &&
            line.find(cond.substr(1), name.size()) == std::string::npos)
          continue;
        sp = line.find(' ', close);
      } else {
        sp = line.find(' ', name.size()); // без ярлыков
      }
      if (sp == std::string::npos) continue;
      try {
        dst = (long long)std::stod(line.substr(sp + 1));
        have = true;
      } catch (...) {}
      break;
    }
  };
  grab_any(d.metrics.kv_bytes, out.kv_bytes, out.have_kv);
  grab_any(d.metrics.experts_ram, out.experts_ram, out.have_experts);
  grab_any(d.metrics.queue_depth, out.queue, out.have_queue);
  return out;
}

// --- Сухая проба (план без загрузки) -------------------------------------------

bool probe(const family::FamilyDesc& d, const std::string& model_path,
           const ProbeOpts& opts, nlohmann::json& plan, std::string& err) {
  plan = nullptr;
  if (d.probe_arg.empty()) {
    err = "семья «" + d.id + "» не заявляет сухую пробу";
    return false;
  }
  const std::string exe = exe_path(d);
  if (exe.empty()) {
    err = "движок «" + d.id + "» не установлен — установите: lhctl engine install " +
          d.id;
    return false;
  }
  std::error_code ec;
  if (!fs::exists(model_path, ec)) {
    err = "пак не найден: " + model_path;
    return false;
  }
  GateTicket ticket;
  if (!ticket.acquire(GateTicket::Kind::Load, err)) return false;
  const int gpu = gpu_for(d, model_path);
  bool multi_gpu = false;
  const std::set<int> fam_cards = gpu_cards_of(model_path, multi_gpu);
  // Тот же смысл карты, что у загрузки: семья назвала — пин по ней.
  int probe_gpu = !fam_cards.empty() ? (int)*fam_cards.begin() : gpu;
  const long long ov_ctx = sup::override_ctx_for_path(model_path);
  const long long max_ctx = opts.context > 0
                                ? opts.context
                                : (ov_ctx > 0 ? ov_ctx : (long long)d.default_context);
  const int port = lh::free_tcp_port(d.port_lo, d.port_hi);
  if (!port) {
    err = "нет свободного порта для пробы " + d.id;
    return false;
  }
  // Шаблон подставлен весь (порт и ключ пробе не нужны — план печатается до
  // слушателя, — но шаблон требует значений).
  std::map<std::string, std::string> vars = {
      {"model", model_path},
      {"port", std::to_string(port)},
      {"host", "127.0.0.1"},
      {"api_key", lh::random_hex(32)},
      {"max_context", std::to_string(max_ctx)}};
  std::vector<std::string> argv_full;
  if (!family::substitute_spawn(d, vars, argv_full, err)) return false;
  std::vector<std::string> argv(argv_full.begin() + 1, argv_full.end());
  std::map<std::string, std::string> probe_settings = opts.settings;
  // Та же семантика одиночной карты, что у load_pipeline: CVD изолировал —
  // в нумерации ребёнка карта 0, и «--gpu <номер nvidia-smi>» из секции был
  // бы вне диапазона. Карты — этой пробы (fam_cards), не слота: слот пуст
  // до первой загрузки, а сухая проба до скачивания — сцена до всякого
  // резидента.
  if (fam_cards.size() == 1) probe_settings["gpu"] = "-";
  if (!append_setting_flags(d, model_path, probe_settings, argv, err)) return false;
  argv.push_back(d.probe_arg);
  // Поправка на занятость: след ДЕРЕВА своего резидента (фактические байты
  // NVML — у «serve» видеопамять держит дочерний движок, не сам спавнер)
  // считается свободным: загрузка остановит резидента перед спавном, проба
  // судит тот же мир — и видеопамять по картам, и его RAM (RAM-тир плана).
  // Несколько карт (без CVD-пина basalt видит все) — реклайм адресуется
  // по номерам nvidia-smi («1:21400,0:11000»); одна карта (пин CVD) — «0:МиБ»,
  // внутри пробы она видна одна. RAM резидента едет записью «host:МиБ»;
  // прежняя сборка движка её не знает — отказ разбора повторяет пробу без неё.
  std::vector<std::string> argv_no_host;
  if (!d.probe_reclaim_arg.empty()) {
    std::string val, cards;
    {
      std::lock_guard l(g_slot_mtx);
      Slot& s = g_slots[d.id];
      // Свой резидент всегда останавливается загрузкой (любая модель семьи —
      // один слот), так что судим мир без него независимо от его карт.
      if (s.st == "Loaded" && s.child) {
        const std::vector<uint64_t> by_gpu = hw::process_vram_by_gpu(s.child->pid());
        if (!multi_gpu) {
          uint64_t total = 0;
          for (uint64_t b : by_gpu) total += b;
          if (total >> 20) cards = "0:" + std::to_string(total >> 20);
        } else {
          for (size_t i = 0; i < by_gpu.size(); ++i)
            if (by_gpu[i] >> 20)
              cards += (cards.empty() ? "" : ",") + std::to_string(i) + ":" +
                       std::to_string(by_gpu[i] >> 20);
        }
        val = cards;
        const uint64_t ram = hw::process_ram(s.child->pid());
        if (ram >> 20)
          val += (val.empty() ? "" : ",") + std::string("host:") +
                 std::to_string(ram >> 20);
      }
    }
    if (!val.empty()) {
      argv.push_back(d.probe_reclaim_arg), argv.push_back(val);
      if (val != cards) {
        argv_no_host = argv;
        argv_no_host.back() = cards;
        if (cards.empty()) argv_no_host.resize(argv_no_host.size() - 2);
      }
    }
  }
  auto run_probe = [&](const std::vector<std::string>& a) -> bool {
    proc::Child c;
    if (!c.start(exe, a, child_env(d, exe, probe_gpu, multi_gpu))) {
      err = "спавн пробы не удался: " + exe;
      return false;
    }
    for (int i = 0; i < 600; ++i) { // до 120 с: проба открывает контекст CUDA
      int code = 0;
      if (c.exited(code)) {
        const std::string tail = c.log_tail();
        if (parse_plan_output(tail, plan)) {
          // «error» в самом JSON — движок отверг форму при разборе флагов.
          const std::string top = plan.value("error", "");
          if (!top.empty()) {
            err = "движок отверг форму: " + top;
            return false;
          }
          std::string verdict;
          if (plan.contains("memory") && plan["memory"].is_object())
            verdict = plan["memory"].value("verdict", "");
          logf("family %s: проба «%s» ctx %lld: verdict %s", d.id.c_str(),
               fs::path(model_path).stem().string().c_str(), max_ctx,
               verdict.c_str());
          return true;
        }
        err = code == 0
                  ? "проба не выдала план"
                  : "проба умерла (код " + std::to_string(code) + "): " +
                        proc::last_meaningful_line(tail);
        for (auto& l : proc::tail_lines(tail, 4))
          logf("family %s: хвост пробы: %s", d.id.c_str(), l.c_str());
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    c.stop_tree();
    err = "проба не уложилась в 120 с";
    return false;
  };
  const bool ok = run_probe(argv);
  if (!ok && !argv_no_host.empty() &&
      err.find("plan-reclaim-mib") != std::string::npos) {
    logf("family %s: движок реклайм «host:» не знает — проба повторяется без него",
         d.id.c_str());
    return run_probe(argv_no_host);
  }
  return ok;
}

// Удалённая проба: заголовок + служебные секции (tokenizer/*, dense.index,
// experts.layout, meta) диапазонами HF в разреженный пак по реальным
// смещениям; движок сам планирует по ним, весов на диске нет. Разбор
// заголовка — modelfacts::basalt_slots (одна раскладка на проект).
bool probe_remote(const family::FamilyDesc& d, const std::string& repo,
                  const std::string& file, const ProbeOpts& opts,
                  nlohmann::json& plan, std::string& err) {
  plan = nullptr;
  const std::string exe = exe_path(d);
  if (exe.empty()) {
    err = "движок «" + d.id + "» не установлен — установите: lhctl engine install " +
          d.id;
    return false;
  }
  if (file.empty()) {
    err = "удалённой пробе нужен файл пака («file» из каталога вариантов)";
    return false;
  }
  nlohmann::json tree;
  if (!lh::dl::hf_tree(repo, tree, err)) return false;
  uint64_t pack_size = 0;
  bool found = false;
  for (auto& g : tree) {
    if (!g.is_object() || g.value("type", "") != "file") continue;
    if (g.value("path", "") == file) {
      found = true;
      pack_size = g.value("size", (uint64_t)0);
    }
  }
  if (!found) {
    err = "в репозитории нет файла «" + file + "»";
    return false;
  }
  // URL файла: пробелы кодируем, прочие имена паков безопасны.
  std::string url_path = file;
  for (size_t pos = url_path.find(' '); pos != std::string::npos;
       pos = url_path.find(' ', pos + 3))
    url_path.replace(pos, 1, "%20");
  const std::string url =
      "https://huggingface.co/" + repo + "/resolve/main/" + url_path;

  // Заголовок (первый мегабайт) → таблица секций → что качать.
  std::string head;
  if (!lh::dl::get_partial(url, 1 << 20, head, err)) return false;
  std::vector<lh::modelfacts::BasaltSlot> slots;
  if (!lh::modelfacts::basalt_slots(
          reinterpret_cast<const unsigned char*>(head.data()), head.size(),
          slots, err))
    return false;
  uint64_t computed = 0, sections_bytes = 0;
  std::vector<std::pair<uint64_t, uint64_t>> ranges; // смещение, размер
  auto want_section = [](const std::string& name) {
    return name.rfind("tokenizer/", 0) == 0 || name == "dense.index" ||
           name == "experts.layout" || name == "meta";
  };
  for (auto& sl : slots) {
    computed = std::max(computed, sl.offset + sl.size);
    if (want_section(sl.name)) {
      ranges.push_back({sl.offset, sl.size});
      sections_bytes += sl.size;
    }
  }
  if (pack_size == 0) {
    pack_size = (computed + (2u << 20) - 1) & ~((uint64_t)(2 << 20) - 1);
  }

  // Разреженный временный пак: размер настоящий, тело пишется только в
  // диапазонах служебных секций (25 МБ из 32 ГБ на диске).
  auto mkerr = [](const std::string& what) { return what; };
  std::filesystem::path dir = std::filesystem::temp_directory_path() /
                              ("llmhost-plan-" + std::to_string(::getpid()) +
                               "-" + lh::random_hex(6));
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    err = "временный каталог не создался: " + ec.message();
    return false;
  }
  const std::string pack = (dir / std::filesystem::path(file).filename()).string();
  auto cleanup = [&dir]() {
    std::error_code ec2;
    std::filesystem::remove_all(dir, ec2);
  };
  {
    std::ofstream f(pack, std::ios::binary);
    if (!f) {
      cleanup();
      err = "временный пак не открылся: " + pack;
      return false;
    }
    f.seekp((long long)pack_size - 1);
    f.write("\0", 1);
  }
  int fd = ::open(pack.c_str(), O_WRONLY);
  if (fd < 0) {
    cleanup();
    err = "временный пак не открылся для записи секций";
    return false;
  }
  bool ok = true;
  auto write_at = [&](uint64_t off, const std::string& bytes,
                      const char* what) -> bool {
    if (::pwrite(fd, bytes.data(), bytes.size(), (off_t)off) !=
        (ssize_t)bytes.size()) {
      err = mkerr(std::string(what) + " не записалась во временный пак");
      return false;
    }
    return true;
  };
  // Заголовок уже в памяти (get_partial) — без него у пака нет magic.
  const size_t header_len = 64 + slots.size() * 128;
  ok = write_at(0, head.substr(0, header_len), "заголовок");
  for (auto& [off, size] : ranges) {
    if (!ok) break;
    std::string bytes;
    if (!lh::dl::fetch_range(url, off, (size_t)size, bytes, err)) {
      ok = false;
      break;
    }
    ok = write_at(off, bytes, "секция");
  }
  ::close(fd);
  if (!ok) {
    cleanup();
    return false;
  }
  logf("family %s: удалённая проба «%s» — секций %u МБ из пака %u МБ",
       d.id.c_str(), file.c_str(), (unsigned)(sections_bytes >> 20),
       (unsigned)(pack_size >> 20));
  bool good = probe(d, pack, opts, plan, err);
  cleanup();
  return good;
}

std::string latest_version(const family::FamilyDesc& d, std::string& err) {
  static std::mutex cmtx;
  static std::map<std::string, std::pair<std::chrono::steady_clock::time_point,
                                         std::string>> cache;
  std::lock_guard l(cmtx);
  auto it = cache.find(d.id);
  if (it != cache.end() &&
      std::chrono::steady_clock::now() - it->second.first <
          std::chrono::minutes(10))
    return it->second.second;
  std::string raw, e2;
  if (!lh::dl::get_string("https://api.github.com/repos/" + d.upstream_repo +
                              "/releases/latest",
                          raw, e2)) {
    err = "GitHub не отвечает: " + e2;
    return {};
  }
  std::string tag;
  try {
    tag = nlohmann::json::parse(raw).value("tag_name", "");
  } catch (...) {}
  if (tag.size() > 1 && (tag[0] == 'v' || tag[0] == 'V')) tag = tag.substr(1);
  cache[d.id] = {std::chrono::steady_clock::now(), tag};
  return tag;
}

bool uninstall(const family::FamilyDesc& d, std::string& err) {
  // Бронь «загрузка/установка не совпадают» на всю операцию (С3): тот же
  // билет, что у install, — каталог не стирается под спавном загрузки,
  // пробы или promote идущей установки; проверки состояния слота и
  // remove_all едут под бронёй, окно «проверка вне брони» закрыто.
  engine::GateTicket gate;
  if (!gate.acquire(engine::GateTicket::Kind::Install, err)) return false;
  if (busy(d)) {
    err = "идёт установка — дождитесь";
    return false;
  }
  {
    std::lock_guard l(g_slot_mtx);
    Slot& s = g_slots[d.id];
    if (s.st == "Loading") {
      err = "загрузка модели идёт — дождитесь";
      return false;
    }
    // Спящий и будящийся — тоже живой резидент (Д4): процесс движка жив
    // (Asleep — RAM-копия и разговоры, Waking — прямо сейчас восстанавливает
    // VRAM), удаление каталога под ним оставило бы будку на смешанных
    // файлах. Спящего умеет гасить unload — отсылаем туда.
    if (s.st == "Waking") {
      err = "идёт будка модели — дождитесь";
      return false;
    }
    if (s.st == "Asleep") {
      err = "модель «" + s.model_id +
            "» спит — выгрузите: lhctl unload " + s.model_id;
      return false;
    }
    if (s.st == "Loaded") {
      err = "модель «" + s.model_id +
            "» загружена — выгрузите: lhctl unload " + s.model_id;
      return false;
    }
  }
  std::error_code ec;
  const std::string dir = engine_dir(d);
  if (!fs::exists(dir, ec)) {
    err = "движок не установлен";
    return false;
  }
  fs::remove_all(dir, ec);
  if (ec) {
    err = "каталог не удаляется: " + ec.message();
    return false;
  }
  logf("family %s: движок удалён (%s)", d.id.c_str(), dir.c_str());
  return true;
}

void init() {
  std::thread([] {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::seconds(30));
      for (auto& fd : family::all()) {
        if (fd.impl != family::Impl::Descriptor) continue;
        tick_idle(fd);
      }
    }
  }).detach();
}

} // namespace lh::family_rt
