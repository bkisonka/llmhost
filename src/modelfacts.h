// Факты модели — общее место «тензорной» сути у разных контейнеров. Стратегия
// (владелец, 20.12.2026): оболочка универсальна, движки и контейнеры разные,
// но у всех есть веса/слои/эксперты/KV — потребители (светофор, журнал,
// карточки) читают факты, не форматы. Хитрая переупаковка gguf в свой формат
// (basalt) — это парсер фактов, а не переделка супервизора.
// Минимум всегда есть: размер файла/группы. Богатство — как парсер отдал:
// gguf даёт всё из заголовка; .basalt — из своей таблицы секций; image —
// сумму слотов.
#pragma once

#include "gguf.h"
#include "modelreg.h"
#include "util.h"

#include <nlohmann/json.hpp>

#include <algorithm>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace lh::modelfacts {

namespace basalt_meta {

// Сбалансированный JSON-объект из буфера: от открывающей скобки до парной
// (строки и экранирование учитываются). npos — объект не закрыт в буфере.
inline size_t balanced_span(const std::string& s, size_t brace) {
  int depth = 0;
  bool in_str = false, esc = false;
  for (size_t i = brace; i < s.size(); ++i) {
    const char ch = s[i];
    if (in_str) {
      if (esc) esc = false;
      else if (ch == '\\') esc = true;
      else if (ch == '"') in_str = false;
      continue;
    }
    if (ch == '"') in_str = true;
    else if (ch == '{') ++depth;
    else if (ch == '}' && --depth == 0) return i + 1;   // конец объекта
  }
  return std::string::npos;
}

}  // namespace basalt_meta

struct Facts {
  std::string container;        // "gguf" | "basalt" | "image"
  std::string id;               // человекочитаемое имя (стем/имя группы)
  uint64_t bytes = 0;           // суммарные байты модели на диске (группа/пак/слоты)
  bool ok = false;              // парсер сработал
  // Тензорные факты; 0/false — знаний нет (контейнер их не дал).
  uint64_t layers = 0;
  bool moe = false;             // есть ли эксперты вообще
  uint64_t experts = 0;         // число экспертов (0 при moe — неизвестно)
  uint64_t expert_used = 0;     // активных экспертов на токен; 0 — неизвестно
  uint64_t expert_bytes = 0;    // суммарные байты экспертных тензоров
  uint64_t ctx_native = 0;      // натуральный контекст контейнера
  uint32_t full_attn_interval = 0;  // каждый N-й слой — полный attention (гибрид); 0 — нет ключа
  bool drafter = false;         // в контейнере есть черновик (MTP/DFlash/секции mtp)
  bool vision = false;          // есть vision-часть (mmproj/проектор)
  std::string arch;             // general.architecture ("qwen4exp"); пусто — не читали
  std::string note;             // компактная человеческая строка для журнала/карточки
};

// --- gguf: адаптер существующего разбора ------------------------------------

inline bool from_gguf(const std::string& path, Facts& out, std::string& err) {
  out = Facts{};
  out.container = "gguf";
  out.id = modelreg::registry_stem(path);
  out.bytes = modelreg::shard_group_bytes(path);
  gguf::Meta m;
  if (!modelreg::model_meta(path, m)) {
    err = "gguf-заголовок не читается: " + path;
    return false;
  }
  out.ok = true;
  out.layers = m.n_layers;
  out.moe = m.n_experts > 0;
  out.experts = m.n_experts;
  out.expert_bytes = m.expert_bytes;
  out.ctx_native = m.n_ctx_train;
  out.drafter = m.nextn_predict_layers > 0;
  if (m.cpu_extra_bytes)
    out.note = "cpu-extra " + std::to_string(m.cpu_extra_bytes >> 20) + " МиБ";
  return true;
}

// --- basalt: заголовок контейнера --------------------------------------------
// Раскладка снята с реального пака 20.12 (docs/plan-family-v1.md): 64-байтный
// префикс (magic «BASALTMF», версия u32@8, число секций u32@12 ≤ 511), слоты
// с шагом 128: имя (null-оканчиванное, зона 64 байта), u64 offset @64,
// u64 size @72, SHA-256 @80. Секции выровнены по 2 МиБ. Пак в частях: часть 1
// несёт полный индекс, факты по частям — по именам NAME-NN рядом на диске.
// Таблица секций .basalt из байтов заголовка (достаточно первого мегабайта:
// префикс 64 + ≤511 слотов × 128 = ~65 КиБ). Удалённая проба плана читает
// только заголовок и служебные секции — их offsets/sizes берутся отсюда.
struct BasaltSlot {
  std::string name;
  uint64_t offset = 0, size = 0;
};
inline bool basalt_slots(const unsigned char* head, size_t got,
                         std::vector<BasaltSlot>& out, std::string& err) {
  out.clear();
  if (got < 64 + 128 || head[0] != 'B' || head[1] != 'A' || head[2] != 'S' ||
      head[3] != 'A' || head[4] != 'L' || head[5] != 'T' || head[6] != 'M' ||
      head[7] != 'F') {
    err = "не .basalt-контейнер (нет BASALTMF)";
    return false;
  }
  uint32_t version = (uint32_t)head[8] | ((uint32_t)head[9] << 8) |
                     ((uint32_t)head[10] << 16) | ((uint32_t)head[11] << 24);
  if (version < 2 || version > 3) {
    err = "версия контейнера " + std::to_string(version) +
          " вне поддержки (2..3)";
    return false;
  }
  uint32_t count = (uint32_t)head[12] | ((uint32_t)head[13] << 8) |
                   ((uint32_t)head[14] << 16) | ((uint32_t)head[15] << 24);
  if (count > 511) {
    err = "число секций " + std::to_string(count) + " против потолка 511";
    return false;
  }
  if (got < 64 + (size_t)count * 128) {
    err = "заголовок короче таблицы секций";
    return false;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const unsigned char* slot = head + 64 + (size_t)i * 128;
    size_t n = 0;
    while (n < 64 && slot[n]) ++n;
    if (n >= 64 || n == 0) {
      err = "секция " + std::to_string(i) + " без имени";
      return false;
    }
    BasaltSlot bs;
    bs.name.assign(reinterpret_cast<const char*>(slot), n);
    for (int k = 0; k < 8; ++k)
      bs.offset |= (uint64_t)slot[64 + k] << (8 * k);
    for (int k = 0; k < 8; ++k) bs.size |= (uint64_t)slot[72 + k] << (8 * k);
    out.push_back(std::move(bs));
  }
  return true;
}

inline bool from_basalt(const std::string& path, Facts& out, std::string& err) {
  out = Facts{};
  out.container = "basalt";
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    err = "пак не открывается: " + path;
    return false;
  }
  unsigned char head[65536];
  size_t got = fread(head, 1, sizeof(head), f);
  fclose(f);
  if (got < 64 + 128 || head[0] != 'B' || head[1] != 'A' || head[2] != 'S' ||
      head[3] != 'A' || head[4] != 'L' || head[5] != 'T' || head[6] != 'M' ||
      head[7] != 'F') {
    err = "не .basalt-контейнер (нет BASALTMF): " + path;
    return false;
  }
  uint32_t version = (uint32_t)head[8] | ((uint32_t)head[9] << 8) |
                     ((uint32_t)head[10] << 16) | ((uint32_t)head[11] << 24);
  if (version < 2 || version > 3) {
    err = "версия контейнера " + std::to_string(version) +
          " вне поддержки (2..3): " + path;
    return false;
  }
  uint32_t count = (uint32_t)head[12] | ((uint32_t)head[13] << 8) |
                   ((uint32_t)head[14] << 16) | ((uint32_t)head[15] << 24);
  if (count > 511) {
    err = "число секций " + std::to_string(count) + " против потолка 511: " + path;
    return false;
  }
  if (got < 64 + (size_t)count * 128) {
    err = "заголовок короче таблицы секций: " + path;
    return false;
  }
  uint64_t gpu_weights = 0, experts_bytes = 0, draft_bytes = 0;
  uint64_t meta_off = 0, meta_size = 0;
  std::string names;
  for (uint32_t i = 0; i < count; ++i) {
    const unsigned char* slot = head + 64 + (size_t)i * 128;
    char name[65];
    size_t n = 0;
    while (n < 64 && slot[n]) ++n;
    if (n >= 64 || n == 0) {
      err = "секция " + std::to_string(i) + " без имени: " + path;
      return false;
    }
    for (size_t k = 0; k < n; ++k) name[k] = (char)slot[k];
    name[n] = 0;
    uint64_t off = 0;
    for (int k = 0; k < 8; ++k) off |= (uint64_t)slot[64 + k] << (8 * k);
    uint64_t size = 0;
    for (int k = 0; k < 8; ++k) size |= (uint64_t)slot[72 + k] << (8 * k);
    std::string sname(name);
    if (sname == "experts") {
      out.moe = true;
      experts_bytes = size;
    }
    if (sname == "dense" || sname == "experts" || sname == "dense_i8" ||
        sname == "head_i8" || sname == "hc_fp8")
      gpu_weights += size;
    if (sname.rfind("mtp/", 0) == 0 || sname == "dflash2") draft_bytes += size;
    if (sname == "vision/mmproj") out.vision = true;
    if (sname == "meta") {
      meta_off = off;
      meta_size = size;
    }
    if (!names.empty()) names += ", ";
    names += sname;
  }
  // Meta-секция — JSON, в нём «gguf_kv»: зеркало ключей gguf (структура
  // модели: слои, контекст, эксперты). Секция бывает тяжёлой: сам объект
  // «gguf_kv» дороже первого окна (PLE-массивы FN — ~650 КиБ), список
  // тензоров — мегабайты в хвосте. Окно читается от начала и растёт, пока
  // объект не замкнётся или секция не кончится. Не нашли или не разобрали —
  // факты остаются по секциям, как и прежде: обогащение не обязанность.
  if (meta_size > 0 && meta_off > 0) {
    for (uint64_t win = std::min<uint64_t>(meta_size, 256 * 1024); win > 0;
         win = win >= meta_size || win >= (64ull << 20)
                   ? 0
                   : std::min<uint64_t>(win * 4, meta_size)) {
      FILE* mf = fopen(path.c_str(), "rb");
      if (!mf) break;
      std::string buf((size_t)win, '\0');
      fseeko(mf, (off_t)meta_off, SEEK_SET);
      const size_t got = fread(buf.data(), 1, buf.size(), mf);
      fclose(mf);
      buf.resize(got);
      const size_t key = buf.find("\"gguf_kv\"");
      size_t brace = key == std::string::npos ? std::string::npos
                                              : buf.find('{', key);
      const size_t end = brace == std::string::npos
                             ? std::string::npos
                             : basalt_meta::balanced_span(buf, brace);
      if (end == std::string::npos) continue;   // объект шире окна — растим
      try {
        const nlohmann::json gg =
            nlohmann::json::parse(buf.substr(brace, end - brace));
        // Ключи архитектуро-префиксованы («qwen4exp.block_count»), матчится
        // суффикс — ровно как gguf::Meta читает «<arch>.ключ».
        for (auto it = gg.begin(); it != gg.end(); ++it) {
          const std::string& k = it.key();
          if (!it.value().is_number_unsigned()) continue;
          const uint64_t v = it.value().get<uint64_t>();
          const auto tail = [&k](const char* s) {
            const size_t n = std::strlen(s);
            return k.size() > n && k.compare(k.size() - n, n, s) == 0;
          };
          if (tail(".block_count")) out.layers = v;
          else if (tail(".context_length")) out.ctx_native = v;
          else if (tail(".expert_count")) {
            out.experts = v;
            out.moe = true;
          } else if (tail(".expert_used_count")) out.expert_used = v;
          else if (tail(".full_attention_interval"))
            out.full_attn_interval = (uint32_t)v;
        }
        if (gg.contains("general.architecture") &&
            gg["general.architecture"].is_string())
          out.arch = gg["general.architecture"].get<std::string>();
      } catch (...) {
        // чужой/битый JSON секции — факты по секциям остаются
      }
      break;
    }
  }
  out.ok = true;
  out.drafter = draft_bytes > 0;
  out.expert_bytes = experts_bytes;
  // Части пака: стем без «-NN», суммы всех NAME-NN рядом. Части сами по себе
  // не модели — движок открывает первую и находит остальные.
  std::string stem = path;
  size_t slash = stem.find_last_of('/');
  if (slash != std::string::npos) stem = stem.substr(slash + 1);
  size_t dot = stem.rfind('.');
  if (dot != std::string::npos) stem = stem.substr(0, dot);
  size_t dash = stem.rfind('-');
  if (dash != std::string::npos && stem.size() - dash - 1 == 2) {
    bool digits = true;
    for (size_t k = dash + 1; k < stem.size(); ++k)
      digits = digits && stem[k] >= '0' && stem[k] <= '9';
    if (digits) stem = stem.substr(0, dash);
  }
  out.id = stem;
  out.bytes = 0;
  {
    std::string dir = path.substr(0, path.find_last_of('/'));
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir.empty() ? "." : dir, ec)) {
      std::string fn = e.path().filename().string();
      if (fn.size() <= stem.size() + 7) continue;
      if (fn.compare(0, stem.size(), stem) != 0) continue;
      if (fn.compare(stem.size(), 1, "-") != 0) continue;
      std::string tail = fn.substr(stem.size() + 1);
      if (tail.size() != 9) continue; // «NN.basalt»: 2 цифры + «.basalt»
      bool digits = true;
      for (int k = 0; k < 2; ++k) digits = digits && tail[k] >= '0' && tail[k] <= '9';
      if (!digits || tail.compare(2, 7, ".basalt") != 0) continue;
      out.bytes += file_size(e.path().string());
    }
  }
  if (out.bytes == 0) out.bytes = file_size(path);
  if (out.moe) out.note = "весы GPU " + std::to_string(gpu_weights >> 20) +
                          " МиБ, эксперты " + std::to_string(experts_bytes >> 30) +
                          "." + std::to_string((experts_bytes >> 20) % 1024) + " ГиБ";
  else if (gpu_weights)
    out.note = "весы GPU " + std::to_string(gpu_weights >> 20) + " МиБ";
  return true;
}

// --- image: сумма слотов -------------------------------------------------------

// Слоты собирает image::scan; факты — сумма размеров файлов слотов. Ставится
// вызывающим (каталог image-моделей живёт в своей зоне).
inline bool from_image(const std::string& id,
                       const std::vector<std::string>& slot_paths, Facts& out) {
  out = Facts{};
  out.container = "image";
  out.id = id;
  for (const auto& p : slot_paths) out.bytes += file_size(p);
  out.ok = true;
  return true;
}

// Диспетчер по расширению. Неизвестное расширение — отказ с объяснением:
// молчаливая «пустая» модель хуже честного отказа.
inline bool facts_for(const std::string& path, Facts& out, std::string& err) {
  size_t dot = path.rfind('.');
  std::string ext = dot == std::string::npos ? "" : path.substr(dot);
  for (auto& c : ext) c = (char)((c >= 'A' && c <= 'Z') ? c + 32 : c);
  if (ext == ".gguf") return from_gguf(path, out, err);
  if (ext == ".basalt") return from_basalt(path, out, err);
  err = "контейнер «" + ext + "» не знает фактов: " + path;
  return false;
}

} // namespace lh::modelfacts
