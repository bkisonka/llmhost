// Общий низ установки движков (engine_install.h): парс релизного манифеста,
// пост-валидация стадии (симлинки наружу/абсолютные), атомарный перенос
// (подкаталоги, симлинк как ссылка, устаревшее в приёмнике выживает),
// распаковка tar.gz с подъёмом единственного корня, право исполнения.
#include "engine_install.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace ei = lh::engine_inst;

static const char* ROOT = "/tmp/lh-engine-install-test";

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

int main() {
  wipe();

  // Парс манифеста: живой, битый, отсутствующий. Пустые сборки = честная
  // пустая структура, fail-closed решает вызывающий.
  {
    const std::string path = std::string(ROOT) + "/manifest.json";
    put(path, R"({"schema":1,"engine":"llama.cpp","release":"b11963","builds":[
      {"id":"vulkan","files":[{"url":"https://x/v.tar.gz","sha256":"ab","size":5}]},
      {"id":"cuda12","files":[{"url":"https://x/a.tar.gz","sha256":"cd","size":6},
                              {"url":"https://x/c.tar.gz","sha256":"ef","size":7}]}]})");
    ei::Manifest m = ei::parse_manifest(path, "engine");
    REQUIRE(m.release == "b11963");
    REQUIRE(m.builds.size() == 2);
    REQUIRE(m.builds[1].id == "cuda12");
    REQUIRE(m.builds[1].files.size() == 2);
    REQUIRE(m.builds[1].files[0].sha256 == "cd");
    REQUIRE(m.builds[1].files[1].size == 7);

    put(path, "{это не json");
    REQUIRE(ei::parse_manifest(path, "engine").builds.empty());
    REQUIRE(ei::parse_manifest(std::string(ROOT) + "/нет-такого.json", "engine")
                .release.empty());
  }

  // Перенос: содержимое подкаталогов доезжает, устаревшие файлы приёмника
  // выживают (promote ничего не удаляет — семейство подчищает само),
  // симлинк переезжает как ссылка, а не как копия цели.
  {
    const std::string from = std::string(ROOT) + "/stage";
    const std::string to = std::string(ROOT) + "/dest";
    put(from + "/bin/tool", "new");
    put(from + "/share/data/x.txt", "x");
    put(to + "/bin/tool", "old");
    put(to + "/stale.txt", "мусор прошлой сборки");
#ifndef _WIN32
    std::error_code ec;
    fs::create_directory(from + "/share/link-dir", ec);
    fs::create_symlink("x.txt", from + "/share/link-dir/alias", ec);
#endif
    std::string err;
    REQUIRE(ei::promote(from, to, err));
    std::ifstream t(to + "/bin/tool");
    char buf[8] = {};
    t.read(buf, sizeof(buf));
    REQUIRE(std::string(buf, (size_t)t.gcount()) == "new");
    REQUIRE(lh::file_exists(to + "/share/data/x.txt"));
    REQUIRE(lh::file_exists(to + "/stale.txt")); // выжившее
#ifndef _WIN32
    REQUIRE(fs::is_symlink(to + "/share/link-dir/alias"));
#endif
  }

#ifndef _WIN32
  // tar.gz: единственный корень поднимается на уровень стадии, содержимое
  // цело; вложенные подкаталоги остаются подкаталогами.
  {
    const std::string root = std::string(ROOT) + "/pkgroot/app";
    put(root + "/bin/tool", "bin");
    put(root + "/recipes/a.json", "{}");
    put(root + "/recipes/b.json", "{}");
    const std::string pkg = std::string(ROOT) + "/pkg.tar.gz";
    std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " +
                      std::string(ROOT) + "/pkgroot app";
    REQUIRE(std::system(cmd.c_str()) == 0);

    const std::string stage = std::string(ROOT) + "/stage-tar";
    std::string err;
    REQUIRE(ei::unpack_tar(pkg, stage, err));
    REQUIRE(ei::validate_stage(stage, err));
    REQUIRE(lh::file_exists(stage + "/bin/tool"));   // корень «app» поднят
    REQUIRE(lh::file_exists(stage + "/recipes/a.json"));
    REQUIRE(fs::is_directory(stage + "/recipes"));

    // Валидация: симлинк наружу стадии — отказ; абсолютный — отказ; годный
    // относительный (без «..» — проверка conservative: любая цель с «..»
    // отклоняется, даже лексически внутренняя) — проходит.
    const std::string guard = std::string(ROOT) + "/stage-guard";
    std::error_code mk;
    fs::create_directories(guard + "/in", mk);
    put(guard + "/in/target", "t");
    std::error_code ec;
    fs::remove(guard + "/evil", ec);
    fs::create_symlink("../../outside", guard + "/evil", ec);
    REQUIRE(!ei::validate_stage(guard, err));
    fs::remove(guard + "/evil", ec);
    fs::create_symlink("/etc/passwd", guard + "/evil", ec);
    REQUIRE(!ei::validate_stage(guard, err));
    fs::remove(guard + "/evil", ec);
    fs::create_symlink("../in/target", guard + "/evil", ec);
    REQUIRE(!ei::validate_stage(guard, err)); // «..» отклоняется и тут
    fs::remove(guard + "/evil", ec);
    fs::create_symlink("in/target", guard + "/evil", ec);
    REQUIRE(ei::validate_stage(guard, err));

    // Право исполнения добавляется поверх существующих прав.
    const std::string plain = std::string(ROOT) + "/plain";
    put(plain, "x");
    ::chmod(plain.c_str(), 0644);
    REQUIRE(ei::add_exec_bit(plain, err));
    struct stat st{};
    REQUIRE(::stat(plain.c_str(), &st) == 0 && (st.st_mode & S_IXUSR));
  }
#endif

  {
    std::error_code ec;
    fs::remove_all(ROOT, ec); // в начале прогона wipe() создаёт заново
  }
  std::printf("engine_install: ок\n");
  return 0;
}
