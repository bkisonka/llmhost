// Доустановка image-движка (engine_sd.h): стадия → VERSION-пин → атомарная
// подмена recipes/ со снятием устаревшего → promote, fail-closed границы
// (нет бинарника/рецептов, чужой пин), раскладка в <app_dir>/engine/sd.
// Сеть не участвует: install_from_pkg получает готовый архив.
#include "engine_sd.h"

#include "util.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <sys/stat.h>

namespace fs = std::filesystem;
using lh::sd_engine::install_from_pkg;
using lh::sd_engine::kSdServerExe;

static const char* ROOT = "/tmp/lh-sd-engine-test";

#define REQUIRE(cond)                                                        \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::printf("FAIL: %s\n", #cond);                                      \
      assert(false);                                                         \
    }                                                                        \
  } while (0)

static void wipe() {
  std::error_code ec;
  fs::remove_all(ROOT, ec);
  fs::create_directories(ROOT, ec);
}

static void put(const std::string& path, const std::string& body) {
  lh::ensure_dir(path.substr(0, path.find_last_of('/')));
  std::ofstream f(path, std::ios::binary);
  f << body;
}

// Собирает архив со стадией sd-движка (как package_sd_asset.sh) и возвращает
// путь к tar.gz; rootname — имя корневого каталога в архиве.
static std::string make_pkg(const std::string& pin, const std::string& rootname,
                            bool with_bin = true, bool with_recipes = true) {
  const std::string root = std::string(ROOT) + "/pkgroot/" + rootname;
  std::error_code ec;
  fs::remove_all(std::string(ROOT) + "/pkgroot", ec);
  if (with_bin) put(root + "/" + kSdServerExe, "bin-" + pin);
  put(root + "/VERSION", pin);
  put(root + "/LICENSE", "MIT");
  if (with_recipes) {
    put(root + "/recipes/z-image.json", "{}");
    put(root + "/recipes/qwen-image.json", "{}");
  }
  const std::string pkg = std::string(ROOT) + "/pkg.tar.gz";
  std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " + std::string(ROOT) +
                    "/pkgroot " + rootname;
  REQUIRE(std::system(cmd.c_str()) == 0);
  return pkg;
}

int main() {
  wipe();
  // app_dir статически снимает окружение на первом вызове — LH_DATA_DIR
  // раньше любой проверки раскладки.
  setenv("LH_DATA_DIR", (std::string(ROOT) + "/data").c_str(), 1);
#ifndef _WIN32
  // Модуль v1 — Linux-ассеты: фикстуры (tar, ::stat) непереносимы, на
  // Windows install_from_pkg честно отказывает — паритет ограждений с
  // engine_install_test.

  // Установка поверх ручной сборки: устаревший рецепт прежнего пина исчезает,
  // новый набор встаёт целиком, бинарник и VERSION на месте, exec-бит есть.
  {
    const std::string dest = lh::sd_engine::engine_dir();
    put(dest + "/" + kSdServerExe, "старый бинарник");
    put(dest + "/VERSION", "old-pin");
    put(dest + "/recipes/stale.json", "{}"); // пережить не должен
    std::string err;
    REQUIRE(install_from_pkg(make_pkg("new-pin", "sd-server-abc1234"), dest,
                             "new-pin", err));
    REQUIRE(lh::read_small_file(dest + "/VERSION") == "new-pin");
    REQUIRE(!lh::file_exists(dest + "/recipes/stale.json"));
    REQUIRE(lh::file_exists(dest + "/recipes/z-image.json"));
    REQUIRE(lh::file_exists(dest + "/recipes/qwen-image.json"));
    REQUIRE(lh::file_exists(dest + "/LICENSE"));
    struct stat st{};
    REQUIRE(::stat((dest + "/" + kSdServerExe).c_str(), &st) == 0);
    REQUIRE((st.st_mode & S_IXUSR) && (st.st_mode & S_IXGRP));
    // Стадия убрана, повторный вызов поверх себя работает (обновление).
    REQUIRE(install_from_pkg(make_pkg("new-pin", "sd-server-abc1234"), dest,
                             "new-pin", err));
  }

  // Чужой пин: отказ до всякого переноса — прежняя установка не тронута.
  {
    const std::string dest = lh::sd_engine::engine_dir();
    std::string err;
    REQUIRE(!install_from_pkg(make_pkg("other-pin", "sd-server-def5678"), dest,
                              "new-pin", err));
    REQUIRE(err.find("чужой") != std::string::npos);
    REQUIRE(lh::read_small_file(dest + "/VERSION") == "new-pin");
    REQUIRE(lh::file_exists(dest + "/recipes/z-image.json"));
  }

  // Пакет без бинарника, без каталога рецептов и с пустым каталогом —
  // fail-closed; прежняя установка не тронута.
  {
    const std::string dest = lh::sd_engine::engine_dir();
    std::string err;
    REQUIRE(!install_from_pkg(make_pkg("new-pin", "nobin", false, true), dest,
                              "new-pin", err));
    REQUIRE(err.find(kSdServerExe) != std::string::npos);
    REQUIRE(!install_from_pkg(make_pkg("new-pin", "norec", true, false), dest,
                              "new-pin", err));
    REQUIRE(err.find("нет рецептов") != std::string::npos);
    REQUIRE(lh::read_small_file(dest + "/VERSION") == "new-pin");
    REQUIRE(lh::file_exists(dest + "/recipes/z-image.json"));
    // Пустой каталог рецептов (нет ни одного .json) — тот же отказ.
    std::error_code ec;
    fs::remove_all(std::string(ROOT) + "/pkgroot/emptyrec", ec);
    const std::string root = std::string(ROOT) + "/pkgroot/emptyrec";
    put(root + "/" + kSdServerExe, "bin");
    put(root + "/VERSION", "new-pin");
    fs::create_directories(root + "/recipes", ec);
    const std::string pkg = std::string(ROOT) + "/emptyrec.tar.gz";
    REQUIRE(std::system(("/usr/bin/tar -czf " + pkg + " -C " +
                         std::string(ROOT) + "/pkgroot emptyrec")
                            .c_str()) == 0);
    REQUIRE(!install_from_pkg(pkg, dest, "new-pin", err));
    REQUIRE(err.find("нет рецептов") != std::string::npos);
  }

  // Раскладка/статус: installed()/installed_pin() читают <app_dir>/engine/sd.
  {
    REQUIRE(lh::sd_engine::installed());
    REQUIRE(lh::sd_engine::installed_pin() == "new-pin");
    REQUIRE(!lh::sd_engine::busy());
    REQUIRE(lh::sd_engine::manifest_builds().empty()); // рядом с тестом манифеста нет
    std::string st = lh::sd_engine::status_json();
    REQUIRE(st.find("\"found\": true") != std::string::npos);
    REQUIRE(st.find("\"pin\": \"new-pin\"") != std::string::npos);
  }

  // Гейт установки: обработчик control берёт Install-бронь в HTTP-потоке
  // до проверок занятости и передаёт её install'у — иначе между проверкой
  // слота и acquire в рабочем потоке загрузка художника проскакивала в
  // окне, и 202 умирал ошибкой гейта в GET. Здесь — сама механика:
  // (1) Load-билет в полёте блокирует Install; (2) передача уже взятой
  // брони доезжает до отказа по существу (манифест), не до гейта;
  // (3) бронь отпускается с концом install'а.
  {
    std::string e;
    lh::engine::GateTicket load;
    REQUIRE(load.acquire(lh::engine::GateTicket::Kind::Load, e));
    std::string ge;
    lh::engine::GateTicket blocked;
    REQUIRE(!blocked.acquire(lh::engine::GateTicket::Kind::Install, ge));
    REQUIRE(ge.find("загрузка") != std::string::npos);
    load.release();

    lh::engine::GateTicket mine;
    REQUIRE(mine.acquire(lh::engine::GateTicket::Kind::Install, ge));
    REQUIRE(lh::engine::install_in_progress());
    // Сборка «нет-такой» не существует ни в каком манифесте — отказ по
    // существу (манифест), до сети и до гейта.
    std::string ierr;
    REQUIRE(!lh::sd_engine::install("нет-такой", ierr, std::move(mine)));
    REQUIRE(!ierr.empty());
    REQUIRE(ierr.find("загрузка") == std::string::npos);
    REQUIRE(!lh::engine::install_in_progress()); // бронь ушла с install'ом
  }

#else
  {
    std::error_code ec;
    fs::remove_all(ROOT, ec); // в начале прогона wipe() создаёт заново
  }
  std::printf("sd_engine: пропущен (Windows: модуль v1 — Linux-ассеты)\n");
  return 0;
#endif
  {
    std::error_code ec;
    fs::remove_all(ROOT, ec); // в начале прогона wipe() создаёт заново
  }
  std::printf("sd_engine: ок\n");
  return 0;
}
