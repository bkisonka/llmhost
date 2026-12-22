// План llama-пулла без сети — общая функция рабочего скачивания и сметы
// (dry-run). Раньше выбор «квант + спутники» жил в with_companions (склейка
// строки «quant|mtp|mmproj» в рабочей лямбде pull.cpp) и происходил, когда
// качать уже начали; теперь «собрать план» — одна чистая функция: карточка
// каталога и дерево репо передаются параметрами (сеть — снаружи), кандидаты
// размечаются kind (trunk | mtp | mmproj) — построчная смета клиентам.
// Правило конвейеров: для image её роль играет catalog_entry_plan (pull.cpp).
// Header-only без зависимостей от демона — юнит tests/pull_plan_test.cpp.
#pragma once

#include "catalog_alias.h"
#include "catalog_est.h"
#include "fmt.h"
#include "util.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace lh {

// Позиция плана/сметы: путь файла в репо, роль (llm: trunk | mtp | mmproj;
// image: слот рецепта — diffusion_model | llm | llm_vision | tokenizer | vae),
// точный размер (у LFS-файлов — lfs.size, не размер указателя) и SHA256 из
// дерева (пусто — мелочь без хеша).
struct PlanItem {
  std::string path;
  std::string kind;
  std::string sha;
  uint64_t size = 0;
};

// --- грамматика фильтра ------------------------------------------------------

// Фильтр может быть списком альтернатив через «|»: «Base-*|mmproj.gguf».
// «|» в путях HF невозможен (safe_rel_path режет), разделитель безопасен.
inline bool filter_match(const std::string& filter, const std::string& path) {
  size_t start = 0;
  for (;;) {
    size_t bar = filter.find('|', start);
    std::string part =
        filter.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
    if (!part.empty() && lh::wildcard_match(part.c_str(), path.c_str())) return true;
    if (bar == std::string::npos) return false;
    start = bar + 1;
  }
}

// Род альтернативы: сам модуль (MTP/проекция) или квант ствола. Признаки —
// те же, что у карточки каталога (mtp_repo_path в catalog.cpp): имя файла
// «mmproj…»/«mtp-…» или путь в подпапке MTP/. nullptr — не модуль.
inline const char* module_kind_of(const std::string& filter) {
  std::string low = filter;
  for (char& c : low) c = (char)std::tolower((unsigned char)c);
  size_t slash = low.find_last_of("/\\");
  std::string base = slash == std::string::npos ? low : low.substr(slash + 1);
  if (base.rfind("mmproj", 0) == 0) return "mmproj";
  if (base.rfind("mtp-", 0) == 0) return "mtp";
  // Черновик DFlash2: «dflash» в любом месте фильтра — и в имени файла
  // (регистр гуляет: «DFlash2», «Dflash2»), и в компоненте пути
  // («dflash2/*» — репаки). Стволы токена «dflash» не несут.
  if (low.find("dflash") != std::string::npos) return "dflash";
  size_t start = 0;
  while (start < low.size()) {
    size_t bar = low.find_first_of("/\\", start);
    std::string comp =
        low.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
    if (comp == "mtp") return "mtp";
    if (bar == std::string::npos) break;
    start = bar + 1;
  }
  return nullptr;
}

inline bool module_filter(const std::string& filter) { return module_kind_of(filter) != nullptr; }

// kind кандидата по первой альтернативе фильтра, под которую попал путь;
// пустой фильтр (репо с одним .gguf) — всегда ствол.
inline const char* kind_for_path(const std::string& filter, const std::string& path) {
  if (filter.empty()) return "trunk";
  size_t start = 0;
  for (;;) {
    size_t bar = filter.find('|', start);
    std::string part =
        filter.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
    if (!part.empty() && lh::wildcard_match(part.c_str(), path.c_str())) {
      const char* mk = module_kind_of(part);
      return mk ? mk : "trunk";
    }
    if (bar == std::string::npos) return "trunk";
    start = bar + 1;
  }
}

// lfs.oid из элемента дерева: голый 64-hex (принимаем и «sha256:»-префикс —
// в других версиях API бывает). Пусто — хеша нет.
inline std::string oid_of(const nlohmann::json& f) {
  if (!f.contains("lfs") || !f["lfs"].is_object()) return "";
  std::string oid = f["lfs"].value("oid", "");
  if (oid.rfind("sha256:", 0) == 0) oid = oid.substr(7);
  return oid.size() == 64 ? oid : std::string();
}

// Точный размер элемента дерева: у LFS-файла «size» — размер указателя,
// тело живёт в lfs.size (тот же порядок, что в enrich_sha по paths-info).
// Смета обязана совпадать с фактическим total байт в байт.
inline uint64_t size_of(const nlohmann::json& f) {
  uint64_t s = f.value("size", (uint64_t)0);
  if (f.contains("lfs") && f["lfs"].is_object()) s = f["lfs"].value("size", s);
  return s;
}

// --- спутники ----------------------------------------------------------------

// Спутник: фильтр + род (mtp | mmproj).
struct SidePick {
  std::string kind;
  std::string filter;
};

// Выбор «квант + спутники» из карточки каталога — структурой, не склейкой
// строки (смете спутники нужны по отдельности). fill_recommended: короткое
// имя без файла — квант берёт каталог (recommended). companions_on=false —
// спутники не подбираются, квант разрешается как раньше (алиасу это даёт
// recommended, названному фильтру — как назван). Карточка без рекомендаций
// и спутников («голый» org/repo) — квант как назван, sides пуст.
struct CompanionPick {
  std::string quant;           // квантовый фильтр (как назван или recommended)
  std::vector<SidePick> sides; // пуст при module_filter / без карточки / off
};

inline CompanionPick companion_plan(const nlohmann::json* card, std::string filter,
                                    bool fill_recommended, bool companions_on) {
  CompanionPick pick;
  pick.quant = filter;
  if (!filter.empty() && module_filter(filter)) return pick; // модуль качается как есть
  if (filter.empty() && !fill_recommended) return pick;
  if (!card) return pick; // карточки нет (репо не в каталоге) — квант как назван
  if (filter.empty()) filter = card->value("recommended", "");
  if (filter.empty() || module_filter(filter)) {
    pick.quant = filter;
    return pick;
  }
  pick.quant = filter;

  std::string model_quant;
  std::vector<lh::catalog::est::CompanionFile> sides;
  for (auto& f : card->value("files", nlohmann::json::array())) {
    std::string kind = f.value("kind", "quant");
    std::string path = f.value("path", "");
    std::string ff = f.value("filter", path);
    auto covered = [&](const std::string& s) {
      return !s.empty() && (s == filter || lh::wildcard_match(filter.c_str(), s.c_str()));
    };
    if (kind == "quant") {
      if (model_quant.empty() && (covered(ff) || covered(path)))
        model_quant = lh::catalog::est::quant_from_name(path);
      continue;
    }
    if (kind != "mtp" && kind != "mmproj") continue;
    if (ff.empty() || covered(ff) || covered(path)) continue;
    sides.push_back({kind, ff, lh::catalog::est::quant_from_name(path),
                     f.value("size", (uint64_t)0)});
  }
  if (model_quant.empty()) model_quant = lh::catalog::est::quant_from_name(filter);
  if (companions_on) {
    for (auto& p : lh::catalog::est::pick_companion_filters(model_quant, sides)) {
      const char* mk = module_kind_of(p);
      pick.sides.push_back({mk ? mk : "mtp", p});
    }
  }
  return pick;
}

// --- план --------------------------------------------------------------------

// Короткое имя (qwen3) → репозиторий таблицы алиасов; «org/repo» — как есть
// (нормализация на месте). aliased=true — квант выберет каталог. false — err
// называет причину (не «org/repo» и не короткое имя; битая строка таблицы).
inline bool resolve_llm_repo(const std::string& repo_in, std::string& repo, bool& aliased,
                             std::string& err) {
  repo = repo_in;
  aliased = false;
  std::string norm_err;
  if (!lh::normalize_hf_repo(repo, norm_err)) {
    // Не «org/repo» — может, короткое имя (qwen3, gemma-4…): репозиторий
    // известен, квант под карту выберет каталог.
    if (const lh::alias::Entry* a = lh::alias::find(repo_in.c_str())) {
      repo = a->repo;
      aliased = true;
      return lh::normalize_hf_repo(repo, err); // битая строка таблицы — err
    }
    err = norm_err;
    if (repo_in.find('/') == std::string::npos)
      err += " — или короткое имя (список: lhctl pull без аргументов)";
    return false;
  }
  return true;
}

// План llama-пулла: кандидаты .gguf дерева под фильтр с разметкой kind.
// Сеть — снаружи: карточка (detail_json; пустая строка — репо не в каталоге)
// и дерево передаются параметрами. companions_on=false — без доклейки
// спутников; алиас без файла всё равно выбирает квант recommended (иначе
// «в репозитории несколько .gguf»). filter_out — итоговый фильтр (склейка
// на границе), companions_out — склейка одной спутниковой части (пусто —
// спутников нет; для журнала «к кванту добавляю …»). false — err называет
// причину: небезопасное имя файла, пусто под фильтром, несколько .gguf без
// фильтра.
// План descriptor-семьи: «один контейнер + части» по грамматике контейнера
// дескриптора (family.h). Ствол — файл с расширением контейнера, ровно один
// в репозитории (несколько — «уточните file»); части NAME-NN тянутся вместе
// со стволом (kind "packpart"), спутников у таких контейнеров нет. Фильтр —
// точное имя файла или пусто.
inline bool build_family_plan(const std::string& trunk_ext,
                              const nlohmann::json& tree,
                              const std::string& file_filter,
                              std::vector<PlanItem>& items, std::string& filter_out,
                              std::string& err) {
  items.clear();
  filter_out = file_filter;
  const std::string filter = file_filter;
  std::string trunk;
  for (auto& f : tree) {
    if (!f.is_object() || f.value("type", "") != "file") continue;
    std::string path = f.value("path", "");
    if (path.size() <= trunk_ext.size() ||
        strcasecmp(path.c_str() + path.size() - trunk_ext.size(),
                   trunk_ext.c_str()) != 0)
      continue;
    if (!lh::safe_rel_path(path)) {
      err = "в репозитории небезопасное имя файла: " + path;
      return false;
    }
    if (!filter.empty() && !filter_match(filter, path)) continue;
    if (!trunk.empty()) {
      err = "в репозитории несколько " + trunk_ext +
            " — уточните «file»: " + trunk + ", " + path;
      return false;
    }
    trunk = path;
    PlanItem it;
    it.path = path;
    it.kind = "pack";
    it.size = size_of(f);
    it.sha = oid_of(f);
    items.push_back(std::move(it));
    // Части: NAME-NN рядом со стволом (NN ≥ 02) — в план всегда, фильтр им
    // не пересекается (они тянутся вместе со стволом).
    std::string base = trunk.substr(0, trunk.size() - trunk_ext.size());
    if (base.size() > 3 && base.compare(base.size() - 3, 3, "-01") == 0)
      base = base.substr(0, base.size() - 3);
    for (auto& g : tree) {
      if (!g.is_object() || g.value("type", "") != "file") continue;
      std::string p2 = g.value("path", "");
      if (p2 == path) continue;
      if (p2.size() <= trunk_ext.size() + 3 ||
          strcasecmp(p2.c_str() + p2.size() - trunk_ext.size(),
                     trunk_ext.c_str()) != 0)
        continue;
      std::string stem2 = p2.substr(0, p2.size() - trunk_ext.size());
      if (stem2.compare(0, base.size(), base) != 0) continue;
      std::string tail = stem2.substr(base.size());
      if (tail.size() != 3 || tail[0] != '-') continue;
      if (tail[1] == '0' && tail[2] == '1') continue;
      if (tail.find_first_not_of("0123456789", 1) != std::string::npos) continue;
      PlanItem part;
      part.path = p2;
      part.kind = "packpart";
      part.size = size_of(g);
      part.sha = oid_of(g);
      items.push_back(std::move(part));
    }
  }
  if (trunk.empty()) {
    err = filter.empty() ? "в репозитории нет " + trunk_ext + " файлов"
                         : "под фильтр «" + filter + "» файлов нет";
    return false;
  }
  return true;
}

inline bool build_llm_plan(const std::string& repo, bool aliased,
                           const std::string& card_json, const nlohmann::json& tree,
                           const std::string& file_filter, bool companions_on,
                           std::vector<PlanItem>& items, std::string& filter_out,
                           std::string& companions_out, std::string& err) {
  items.clear();
  filter_out.clear();
  companions_out.clear();

  std::string filter = file_filter;
  if (filter.empty() && !aliased) {
    // org/repo без файла: один .gguf качается, несколько — честный отказ
    // «уточните file» ниже; карточка не нужна, спутников нет (как раньше).
  } else {
    nlohmann::json card;
    bool has_card = false;
    if (!card_json.empty()) {
      try {
        card = nlohmann::json::parse(card_json);
        has_card = true;
      } catch (...) {
        has_card = false; // битая карточка = нет карточки
      }
    }
    CompanionPick pick = companion_plan(has_card ? &card : nullptr, filter,
                                        /*fill_recommended=*/filter.empty(), companions_on);
    filter = pick.quant;
    for (auto& s : pick.sides) {
      // Склейка «|» на границе: matching-цикл (filter_match) ест список
      // альтернатив, kind разберётся по альтернативам ниже.
      filter += "|" + s.filter;
      if (!companions_out.empty()) companions_out += "|";
      companions_out += s.filter;
    }
  }
  filter_out = filter;

  std::vector<PlanItem> found;
  for (auto& f : tree) {
    if (!f.is_object() || f.value("type", "") != "file") continue;
    std::string path = f.value("path", "");
    if (path.size() < 5 || strcasecmp(path.c_str() + path.size() - 5, ".gguf") != 0) continue;
    if (!lh::safe_rel_path(path)) {
      // Имя из сети клеится к папке моделей: «..», «:», кавычки и прочее
      // могут вывести запись за её пределы — такой репозиторий не качаем.
      err = "в репозитории небезопасное имя файла: " + path;
      return false;
    }
    if (!filter.empty() && !filter_match(filter, path)) continue;
    PlanItem it;
    it.path = path;
    it.kind = kind_for_path(filter, path);
    it.size = size_of(f);
    it.sha = oid_of(f);
    found.push_back(std::move(it));
  }
  if (found.empty()) {
    err = filter.empty() ? "в репозитории нет .gguf файлов"
                         : "под фильтр «" + filter + "» файлов нет";
    return false;
  }
  if (found.size() > 1 && filter.empty()) {
    std::string list;
    for (size_t i = 0; i < found.size() && i < 8; ++i)
      list += (list.empty() ? "" : ", ") + found[i].path + " — " +
              fmt::human_bytes(found[i].size);
    err = "в репозитории несколько .gguf — уточните «file»: " + list;
    return false;
  }
  items = std::move(found);
  return true;
}

} // namespace lh
