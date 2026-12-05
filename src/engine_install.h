// Общий низ установки движков из архивов: парс релизного манифеста,
// распаковка (Linux — tar.gz через /usr/bin/tar, Windows — zip через miniz),
// пост-валидация стадии (лимиты от архивных бомб и пути наружу), атомарный
// перенос на место. Едят engine.cpp (llama) и engine_sd.cpp (sd-server) —
// правило «не копия, а общая функция»: семействная специфика (выбор сборки,
// гейты, проверка пина стадии, каталог назначения) остаётся в вызывающих.
#pragma once

#include "proc.h"
#include "util.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <miniz.h>
#include <cctype>
#include <cstdio>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <chrono>
#include <filesystem>
#include <system_error>
#include <thread>
#include <vector>

namespace lh::engine_inst {

namespace fs = std::filesystem;

// Релизный манифест рядом с программой: пин + каталог сборок с разрешёнными
// url/sha256. Формат один для всех семейств (manifest.json / manifest-sd.json).
struct Manifest {
  struct File { std::string url; std::string sha256; uint64_t size = 0; };
  struct Build { std::string id; std::vector<File> files; };
  std::string release;
  std::vector<Build> builds;
};

// Парс манифеста; пусто/битый — лог с тегом семейства и пустая структура
// (вызов обязан отработать fail-closed: без сборок установки не будет).
inline Manifest parse_manifest(const std::string& path, const char* tag) {
  Manifest m;
  std::string raw = lh::read_small_file(path);
  if (raw.empty()) {
    logf("%s: %s не найден рядом с программой", tag,
         path.substr(path.find_last_of('/') + 1).c_str());
    return m;
  }
  try {
    auto j = nlohmann::json::parse(raw);
    m.release = j.value("release", "");
    for (auto& b : j.at("builds")) {
      Manifest::Build nb;
      nb.id = b.at("id").get<std::string>();
      if (b.contains("files"))
        for (auto& f : b.at("files"))
          nb.files.push_back({f.at("url").get<std::string>(),
                              f.value("sha256", ""), f.value("size", (uint64_t)0)});
      m.builds.push_back(std::move(nb));
    }
  } catch (const std::exception& e) {
    logf("%s: manifest не читается: %s", tag, e.what());
  }
  return m;
}

#ifdef _WIN32

// fwrite-колбэк: miniz зовёт его для записи распакованного файла. Счёт
// ФАКТИЧЕСКИ выписанных байтов на весь архив: сумма m_uncomp_size из
// заголовков — лишь заявка злоумышленника, честные мелкие заголовки при
// настоящем раздутии проходят проверку по заголовкам и заполняют диск без
// лимита в колбэке. Превышение — 0, miniz прерывает распаковку.
struct UnpackCtx {
  FILE* f;
  uint64_t* total; // накоплено за весь архив
  uint64_t cap;    // MAX_TOTAL
};
inline size_t mz_write_cb(void* opaque, mz_uint64, const void* buf, size_t n) {
  UnpackCtx* c = (UnpackCtx*)opaque;
  if (*c->total + n > c->cap) return 0;
  size_t put = fwrite(buf, 1, n, c->f);
  *c->total += put;
  return put;
}

// Зарезервированные Windows-имена (базовый сегмент без расширения): fopen
// пустит запись в консольное устройство вместо файла.
inline bool win_reserved_name(const std::string& name) {
  size_t slash = name.find_last_of("/\\");
  std::string base = slash == std::string::npos ? name : name.substr(slash + 1);
  size_t dot = base.find('.');
  std::string stem = dot == std::string::npos ? base : base.substr(0, dot);
  for (auto& ch : stem) ch = (char)toupper((unsigned char)ch);
  if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL") return true;
  if (stem.size() == 4 && (stem.rfind("COM", 0) == 0 || stem.rfind("LPT", 0) == 0) &&
      stem[3] >= '1' && stem[3] <= '9')
    return true;
  return false;
}

// Распаковка zip в папку: только безопасные относительные пути. Лимиты —
// от zip-бомбы: файлов и суммарного объёма.
inline bool unpack(const std::string& zip_path, const std::string& into, std::string& err) {
  constexpr int MAX_FILES = 4096;
  constexpr uint64_t MAX_TOTAL = 16ull << 30; // 16 ГиБ
  FILE* in = fopen(zip_path.c_str(), "rb");
  if (!in) {
    err = "zip не открывается";
    return false;
  }
  mz_zip_archive z{};
  mz_zip_zero_struct(&z);
  if (!mz_zip_reader_init_cfile(&z, in, 0, 0)) {
    fclose(in);
    err = "zip не читается (повреждён?)";
    return false;
  }
  int n = mz_zip_reader_get_num_files(&z);
  if (n > MAX_FILES) {
    mz_zip_reader_end(&z);
    fclose(in);
    err = "в архиве слишком много файлов";
    return false;
  }
  uint64_t total = 0;
  uint64_t written = 0; // фактические байты колбэка на весь архив
  for (int i = 0; i < n; ++i) {
    mz_zip_archive_file_stat st;
    if (!mz_zip_reader_file_stat(&z, i, &st)) continue;
    total += st.m_uncomp_size;
    if (total > MAX_TOTAL) {
      mz_zip_reader_end(&z);
      fclose(in);
      err = "распакованный объём сверх лимита (16 ГиБ)";
      return false;
    }
    std::string name = st.m_filename;
    // Защита: без "..", ":" и абсолютных путей (архив от пинованного сервера,
    // но проверка стоит копейки).
    bool safe = !name.empty() && name[0] != '/' && name[0] != '\\' && name.find(':') == std::string::npos;
    if (safe) {
      size_t pos = 0;
      while (safe) {
        size_t next = name.find_first_of("/\\", pos);
        std::string part = name.substr(pos, next == std::string::npos ? next : next - pos);
        if (part == ".." || part.empty() && next != std::string::npos) safe = false;
        if (next == std::string::npos) break;
        pos = next + 1;
      }
    }
    if (safe && !st.m_is_directory && win_reserved_name(name)) safe = false;
    if (!safe) {
      mz_zip_reader_end(&z);
      fclose(in);
      err = "в архиве небезопасный путь: " + name;
      return false;
    }
    if (st.m_is_directory) continue;
    std::string dest = into + "/" + name;
    lh::ensure_dir(dest.substr(0, dest.find_last_of('/')));
    FILE* out = fopen(dest.c_str(), "wb");
    if (!out) {
      mz_zip_reader_end(&z);
      fclose(in);
      err = "файл не создаётся: " + name;
      return false;
    }
    UnpackCtx uctx{out, &written, MAX_TOTAL};
    mz_bool ok = mz_zip_reader_extract_to_callback(&z, i, mz_write_cb, &uctx, 0);
    fclose(out);
    if (!ok) {
      mz_zip_reader_end(&z);
      fclose(in);
      fs::remove(dest);
      err = written >= MAX_TOTAL ? "распакованный объём сверх лимита (16 ГиБ) — архив остановлен"
                                 : "распаковка не удалась: " + name;
      return false;
    }
  }
  mz_zip_reader_end(&z);
  fclose(in);
  return true;
}

#else

// Распаковка tar.gz в стадийную папку: /usr/bin/tar как ребёнок. Тарболл —
// с пинованного сервера, но tar сам не ограничивает ни объём, ни число файлов,
// ни пути — потому после распаковки обязательна validate_stage() (ниже).
inline bool unpack_tar(const std::string& pkg, const std::string& into, std::string& err) {
  // Превентивная страховка от «бомбы»: validate_stage считает объём ПОСЛЕ
  // распаковки, а до неё тар пишет всё, что влезет, — архив из
  // скомпрометированного релиза заполнил бы диск до отказа раньше отказа.
  // Запас: типичное раздутие tar.gz llama.cpp ~2-3x, берём 4x плюс гига.
  {
    std::error_code sec;
    const uint64_t asz = lh::file_size(pkg);
    const auto sp = fs::space(into, sec);
    if (!sec && asz && sp.available < asz * 4 + (1ull << 30)) {
      char buf[64];
      snprintf(buf, sizeof(buf), "%.1f/%.1f ГиБ",
               (double)(asz * 4 + (1ull << 30)) / 1073741824.0,
               (double)sp.available / 1073741824.0);
      err = "распаковка требует свободного места (нужно/есть: " +
            std::string(buf) + ") — освободите диск";
      return false;
    }
  }
  lh::ensure_dir(into);
  proc::Child tar;
  if (!tar.start("/usr/bin/tar", {"-xzf", pkg, "-C", into, "--no-same-owner"})) {
    err = "tar не запускается (/usr/bin/tar недоступен?)";
    return false;
  }
  int code = 0;
  while (!tar.exited(code)) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (code != 0) {
    std::string line = proc::last_meaningful_line(tar.log_tail());
    err = "tar: код " + std::to_string(code) + (line.empty() ? "" : " — " + line);
    return false;
  }
  // Тарболлы llama.cpp упакованы в один корневой каталог (llama-bNNNNN/,
  // cudart-…/), причём у движка и cudart он РАЗНЫЙ — а RUNPATH библиотек
  // `$ORIGIN`: оставь мы два подкаталога, libggml-cuda.so не нашла бы
  // libcudart.so.12 из соседней папки. Windows-zip'ы тех же сборок плоские —
  // выравниваемся: единственный каталог в корне стадии поднимаем на уровень.
  std::error_code ec;
  fs::directory_iterator it(into, ec), end;
  if (ec) {
    err = "чтение стадии: " + ec.message();
    return false;
  }
  std::string only;
  int entries = 0;
  for (; it != end; it.increment(ec)) {
    if (ec) {
      err = "чтение стадии: " + ec.message();
      return false;
    }
    if (++entries > 1) break;
    only = it->path().string();
  }
  std::error_code ec2;
  if (entries == 1 && fs::is_directory(only, ec2) && !ec2) {
    // Пути собираем до переименований: rename во время итерации по каталогу
    // в POSIX может молча пропускать ещё не прочитанные записи.
    std::vector<fs::path> kids;
    for (fs::directory_iterator c(only, ec2), cend; !ec2 && c != cend; c.increment(ec2))
      kids.push_back(c->path());
    if (ec2) {
      err = "чтение " + only + ": " + ec2.message();
      return false;
    }
    for (const fs::path& k : kids)
      fs::rename(k, into + "/" + k.filename().string(), ec2);
    if (ec2) {
      err = "подъём содержимого " + only + ": " + ec2.message();
      return false;
    }
    fs::remove(only, ec2);
    if (ec2) {
      err = "удаление пустого корня: " + ec2.message();
      return false;
    }
  }
  return true;
}

// Пост-валидация распакованного (замена проверки записей до распаковки у zip):
// лимиты те же, что у zip-ветки — файлов и суммарный объём. Симлинки разрешены
// (официальные тарболлы разводят версии .so цепочками симлинков), но цель
// обязана быть относительной и лексически оставаться внутри стадии; «..» в
// относительных путях записей запрещён. Неразборчивая ошибка файловой
// системы — тоже отказ.
inline bool validate_stage(const std::string& dir, std::string& err) {
  constexpr int MAX_FILES = 4096;
  constexpr uint64_t MAX_TOTAL = 16ull << 30; // 16 ГиБ
  std::error_code ec;
  uint64_t total = 0;
  int files = 0;
  for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code ec2;
    fs::file_status st = it->symlink_status(ec2);
    if (ec2) {
      err = "статус " + it->path().string() + ": " + ec2.message();
      return false;
    }
    for (const fs::path& part : it->path().lexically_relative(dir))
      if (part == "..") {
        err = "в пакете путь наружу: " + it->path().string();
        return false;
      }
    if (fs::is_symlink(st)) {
      std::error_code ec3;
      fs::path target = fs::read_symlink(it->path(), ec3);
      if (ec3 || target.empty()) {
        err = "симлинк " + it->path().string() + ": цель не читается";
        return false;
      }
      if (target.is_absolute()) {
        err = "абсолютный симлинк в пакете: " + it->path().string() + " → " +
              target.string();
        return false;
      }
      fs::path rel = (it->path().parent_path() / target).lexically_normal().lexically_relative(dir);
      if (rel.empty() || *rel.begin() == "..") {
        err = "симлинк наружу: " + it->path().string() + " → " + target.string();
        return false;
      }
      if (++files > MAX_FILES) {
        err = "в пакете слишком много файлов";
        return false;
      }
      continue;
    }
    if (st.type() != fs::file_type::regular) continue;
    uint64_t sz = it->file_size(ec2);
    if (ec2) {
      err = "размер " + it->path().string() + ": " + ec2.message();
      return false;
    }
    total += sz;
    if (++files > MAX_FILES) {
      err = "в пакете слишком много файлов";
      return false;
    }
    if (total > MAX_TOTAL) {
      err = "распакованный объём сверх лимита (16 ГиБ)";
      return false;
    }
  }
  if (ec) {
    err = "обход распакованной папки: " + ec.message();
    return false;
  }
  return true;
}

// tar мог привезти бинарник без права выполнения — добавляем x поверх текущих.
inline bool add_exec_bit(const std::string& path, std::string& err) {
  std::error_code ec;
  fs::permissions(path, fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                  fs::perm_options::add, ec);
  if (ec) {
    err = "chmod +x " + path + ": " + ec.message();
    return false;
  }
  return true;
}

#endif // _WIN32

// Перенос распакованного из стадийной папки на место: файлы по одному,
// поверх старых — fs::rename заменяет атомарно. Отказ — честная ошибка,
// сборка не остаётся наполовину заменённой. Каталог/файл — только через
// lstat (symlink_status): is_directory следует по симлинку, а у нас ссылки
// переименовываются РАНЬШЕ или ПОЗЖЕ своих целей (порядок выдачи каталога
// произвольный) — цель к моменту переноса ссылки уже может уехать, и stat
// даёт ложное ENOENT. Симлинк переносится как есть, цель не трогаем.
// Подкаталоги сами по себе не переносятся (только их содержимое): каталог,
// который семейство хочет заменить ЦЕЛИКОМ со снятием устаревших файлов
// (например recipes/ у sd-server), делает это своей атомарной подменой.
inline bool promote(const std::string& from, const std::string& to, std::string& err) {
  std::error_code ec;
  std::vector<fs::path> entries;
  for (fs::recursive_directory_iterator it(from, ec), end; !ec && it != end;
       it.increment(ec))
    entries.push_back(it->path());
  if (ec) {
    err = "обход распакованной папки: " + ec.message();
    return false;
  }
  for (const fs::path& p : entries) {
    std::error_code ec2;
    fs::file_status st = fs::symlink_status(p, ec2);
    if (ec2) {
      err = "статус " + p.string() + ": " + ec2.message();
      return false;
    }
    if (st.type() == fs::file_type::directory) continue;
    std::string rel = p.lexically_relative(from).string();
    std::string dest = to + "/" + rel;
    lh::ensure_dir(dest.substr(0, dest.find_last_of('/')));
    fs::rename(p, dest, ec2);
    if (ec2) {
      err = "не удалось заменить " + rel + ": " + ec2.message();
      return false;
    }
  }
  return true;
}

} // namespace lh::engine_inst
