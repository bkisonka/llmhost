#include "engine_sd.h"

#include "download.h"
#include "engine.h"
#include "engine_install.h"
#include "util.h"

#include <nlohmann/json.hpp>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <filesystem>
#include <mutex>
#include <system_error>

namespace lh::sd_engine {

namespace fs = std::filesystem;

namespace {

// Ассет — только с официального релизного пути проекта (как kAssetPrefix у
// llama: правка манифеста рядом с бинарником не должна уметь послать
// скачивание и исполнение бинарника на чужой хост; редирект внутри https —
// curl -L, схема закрыта в dl::download).
const char* const kAssetPrefix = "https://github.com/bkisonka/llmhost/releases/";

struct State {
  std::string state = "idle"; // idle|downloading|extracting|error
  std::string build;
  uint64_t done = 0, total = 0;
  double speed = 0;
  std::string error;
};

State g_state;
std::mutex g_state_mtx;

void set_state(const State& s) { std::lock_guard l(g_state_mtx); g_state = s; }

engine_inst::Manifest manifest() {
  return engine_inst::parse_manifest(lh::exe_dir() + "/manifest-sd.json",
                                     "sd-engine");
}

} // namespace

std::string engine_dir() { return lh::app_dir() + "/engine/sd"; }

bool installed() { return lh::file_exists(engine_dir() + "/" + kSdServerExe); }

std::string installed_pin() {
  // VERSION — одна строка с пином (short-sha sd.cpp из package_sd_asset.sh).
  std::string pin = lh::read_small_file(engine_dir() + "/VERSION");
  while (!pin.empty() && (pin.back() == '\n' || pin.back() == '\r' ||
                          pin.back() == ' '))
    pin.pop_back();
  return pin;
}

bool busy() {
  std::lock_guard l(g_state_mtx);
  return g_state.state == "downloading" || g_state.state == "extracting";
}

std::vector<std::string> manifest_builds() {
  std::vector<std::string> ids;
  for (auto& b : manifest().builds) ids.push_back(b.id);
  return ids;
}

std::string status_json() {
  std::lock_guard l(g_state_mtx);
  nlohmann::json j = {{"state", g_state.state},
                      {"build", g_state.build},
                      {"done", g_state.done},
                      {"total", g_state.total},
                      {"speed", g_state.speed},
                      {"found", installed()},
                      {"path", engine_dir() + "/" + kSdServerExe},
                      {"pin", installed_pin()}};
  engine_inst::Manifest m = manifest();
  j["release"] = m.release;
  if (!g_state.error.empty()) j["error"] = g_state.error;
  return j.dump(2);
}

bool install_from_pkg(const std::string& pkg, const std::string& dest,
                      const std::string& expected_release, std::string& err) {
#ifdef _WIN32
  (void)pkg; (void)dest; (void)expected_release;
  err = "установка sd-движка на эту платформу не собирается (v1 — Linux)";
  return false;
#else
  std::error_code ec;
  const std::string stage = dest + "/_new";
  fs::remove_all(stage, ec); // хвост прошлой неудачной попытки
  // Единая точка отказа: стадия снимается на КАЖДОМ отказном выходе — иначе
  // распакованные сотни МиБ живут в engine/sd/_new до следующей попытки
  // (аудит 01.12, С2; llama снимает стадию безусловно после попытки).
  auto fail = [&](const std::string& why) {
    std::error_code rm;
    fs::remove_all(stage, rm);
    fs::remove_all(dest + "/recipes.hold", rm); // отвод, если уже сделан
    err = why;
    return false;
  };
  std::string uerr;
  if (!engine_inst::unpack_tar(pkg, stage, uerr) ||
      !engine_inst::validate_stage(stage, uerr)) {
    return fail(uerr);
  }
  // Пин против подмены: VERSION из стадии обязан совпасть с манифестом до
  // всякого переноса — прежняя установка при отказе не тронута.
  std::string pin = lh::read_small_file(stage + "/VERSION");
  while (!pin.empty() && (pin.back() == '\n' || pin.back() == '\r')) pin.pop_back();
  if (pin != expected_release) {
    return fail("в пакете VERSION — «" + pin + "», пин манифеста — «" +
                expected_release + "»: SHA256 сходится, ассет чужой");
  }
  // Все проверки содержимого — до первой мутации приёмника: promote и
  // подмена рецептов стартуют только у полностью валидного пакета.
  if (!lh::file_exists(stage + "/" + kSdServerExe)) {
    return fail(std::string("в пакете нет ") + kSdServerExe);
  }
  // Рецепты fail-closed, как при харвесте сборки: набор обязателен целиком —
  // и каталог, и хотя бы один рецепт (image-pull без набора движка честно
  // отказывает — лучше поймать это при установке, чем после первого пулла).
  const bool have_recipes = fs::is_directory(stage + "/recipes", ec);
  int jsons = 0;
  if (have_recipes) {
    for (fs::directory_iterator it(stage + "/recipes", ec), end;
         !ec && it != end; it.increment(ec))
      if (it->path().extension() == ".json") ++jsons;
    if (ec) return fail("обход рецептов пакета: " + ec.message());
  }
  if (!have_recipes || jsons == 0) {
    return fail("в пакете нет рецептов (recipes/*.json) — набор движка обязателен");
  }
  // Рецепты отводим в сторону ДО promote — и обязательно ВНЕ стадии:
  // promote переносит файлы рекурсивно и разнёс бы recipes пофайлово
  // (устаревшие выжили бы, атомарной подмены каталога не получилось бы).
  // Раскладка как у build_sd_server.sh (recipes.new рядом с целью).
  const std::string hold = dest + "/recipes.hold";
  fs::remove_all(hold, ec); // хвост оборванной прошлой попытки
  fs::rename(stage + "/recipes", hold, ec);
  if (ec) return fail("отвод рецептов: " + ec.message());
  // Теперь promote (бинарник, VERSION, LICENSE — поверх, атомарно по файлу,
  // но не транзакцией: отказ посреди переноса может оставить часть файлов
  // нового пина). Рецепты при этом прежние — смеси «новые рецепты + старый
  // бинарник», при которой пин молча врал о ревизии набора, больше нет
  // (аудит 01.12, С3); повтор установки докатывает остальное.
  if (!engine_inst::promote(stage, dest, uerr)) return fail(uerr);
  if (!engine_inst::add_exec_bit(dest + "/" + kSdServerExe, uerr)) return fail(uerr);
  // Рецепты — последняя операция, атомарная подмена каталога
  // (build_sd_server.sh: recipes.new → recipes): устаревшие рецепты прежнего
  // пина обязаны исчезнуть, иначе пулл возьмёт рецепт не той ревизии. Отказ
  // здесь означает «рецептов нет вовсе» — pull откажет честно, повтор
  // установки докатывает (pkg сохранён, отвод пересоберётся).
  fs::remove_all(dest + "/recipes", ec);
  if (ec) return fail("снятие прежних рецептов: " + ec.message());
  fs::rename(hold, dest + "/recipes", ec);
  if (ec) return fail("подмена recipes/: " + ec.message());
  fs::remove_all(stage, ec);
  return true;
#endif
}

bool install(const std::string& build, std::string& err,
             engine::GateTicket gate) {
  {
    std::lock_guard l(g_state_mtx);
    // Второй слой single-flight (первый — бронь гейта): два одновременных
    // POST иначе оба качали бы в одни и те же _pkg/_new.
    if (g_state.state == "downloading" || g_state.state == "extracting") {
      err = "установка уже идёт";
      return false;
    }
    g_state.state = "downloading";
    g_state.build = build;
    g_state.error.clear();
  }
  // Бронь обычно приезжает готовой из обработчика control (он берёт её
  // в HTTP-потоке до проверок занятости — иначе между его проверкой
  // слота и acquire в рабочем потоке загрузка художника проскакивала
  // в окне, и 202 умирал ошибкой гейта в GET). Пустой тикет — прямой
  // вызов в обход HTTP: берём сами. llama-резидентов установка не
  // трогает, но Load-билеты (включая image) гейт придержит.
  if (!gate.held()) {
    std::string gate_err;
    if (!gate.acquire(engine::GateTicket::Kind::Install, gate_err)) {
      set_state({"error", build, 0, 0, 0, gate_err});
      err = gate_err;
      return false;
    }
  }
  auto refuse = [&](const std::string& why) {
    set_state({"error", build, 0, 0, 0, why});
    err = why;
    return false;
  };
  engine_inst::Manifest m = manifest();
  if (m.builds.empty())
    return refuse("manifest-sd.json не содержит сборок — ассет появится с "
                  "релизом (scripts/package_sd_asset.sh)");
  engine_inst::Manifest::Build* b = nullptr;
  for (auto& x : m.builds)
    if (x.id == build) b = &x;
  if (!b)
    return refuse("в manifest-sd.json нет сборки «" + build + "»");
  if (b->files.empty())
    return refuse("сборка «" + build + "» не пинована (нет url и sha256)");
  for (auto& f : b->files) {
    if (f.sha256.size() != 64 ||
        f.sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
      return refuse("запись манифеста для «" + build +
                    "» без корректного sha256 — переустановите приложение");
    if (f.url.rfind(kAssetPrefix, 0) != 0)
      return refuse("манифест ссылается на не-официальный хост: " + f.url);
  }

  std::string dir = engine_dir();
  lh::ensure_dir(dir + "/_pkg");
  State st;
  st.state = "downloading";
  st.build = build;
  for (auto& f : b->files) st.total += f.size;
  set_state(st);
  logf("sd-engine: ставлю «%s» (%llu МиБ, пин %s)", build.c_str(),
       (unsigned long long)(st.total >> 20), m.release.c_str());

  uint64_t done_before = 0;
  std::error_code rm_ec;
  for (auto& f : b->files) {
    std::string name = f.url.substr(f.url.find_last_of('/') + 1);
    std::string pkg = dir + "/_pkg/" + name;
    std::string e2;
    if (!lh::dl::download(
              f.url, pkg, f.sha256,
              [&](const lh::dl::Progress& p) {
                std::lock_guard l(g_state_mtx);
                g_state.done = done_before + p.done;
                g_state.total = st.total;
                g_state.speed = p.speed;
                return true;
              },
              e2)) {
      if (e2 == "остановлено") { set_state({"idle"}); return false; }
      set_state({"error", build, 0, 0, 0, e2});
      err = e2;
      return false;
    }
    done_before += f.size;
    {
      std::lock_guard l2(g_state_mtx);
      g_state.state = "extracting";
    }
    if (!install_from_pkg(pkg, dir, m.release, e2)) {
      set_state({"error", build, 0, 0, 0, e2});
      err = e2;
      return false;
    }
    fs::remove(pkg, rm_ec);
    {
      std::lock_guard l2(g_state_mtx);
      g_state.state = "downloading"; // следующих файлов может не быть
    }
  }
  fs::remove(dir + "/_pkg", rm_ec);
  set_state({"idle"});
  logf("sd-engine: «%s» готов (пин %s)", build.c_str(), installed_pin().c_str());
  return true;
}

} // namespace lh::sd_engine
