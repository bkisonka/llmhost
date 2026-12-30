// Датасет корректора остатка — planner_pairs.json (рядом с planner.model).
// Контур «planner: auto» (ROADMAP): пара «предсказал/факт» пишется демоном
// при каждой первой загрузке формы (record_profile — честная точность плана
// только там), обучатель читает её же. Отдельный файл, не раздел профилей:
// снос замеров сменой релиза (profiles::note_engine) датасет не хоронит —
// применимость пар решает поле eng при обучении.
//
// Размер ограничен конструкцией, а не обслуживанием: пары в файле не больше
// kMaxPairs, у одной формы (id+форма+контекст) — не больше kPerKeyCap
// (повторы той же формы после сноса замеров вытесняют старейших своих);
// признаки пишутся с 6 значащими цифрами. Потолок файла — ~200 КиБ при
// полном заполнении. Запись атомарна (tmp+rename) и цельна: дописки нет —
// файл не пухнет от частых перезаписей. Нечитаемый файл и чужая версия
// запись не затирают (fail-closed).
#pragma once
#include "util.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

namespace lh::planner_pairs {

constexpr int kVersion = 1;
constexpr size_t kMaxPairs = 512;  // глобальный потолок: старейшие вытесняются
constexpr size_t kPerKeyCap = 4;   // повторов одной формы (id+форма+ctx)

struct Pair {
  long long date = 0;        // unix; 0 — проставит писатель
  std::string id;            // модель
  std::string eng;           // релиз движка, на котором снята пара
  std::string form;          // подпись формы (разнообразие набора — по ней)
  int ctx = 0;               // фактический контекст загрузки
  std::vector<double> x;     // признаки — ровно planner_train::kFeatureNames
  long long analytic_mib = 0;  // аналитический оверхед (база «корректора нет»)
  long long ml_mib = 0;        // прогноз корректора; 0 — корректор молчал
  long long fact_mib = 0;      // факт (NVML-дельта минус статьи плана)
};

inline std::string path() { return lh::app_dir() + "/planner_pairs.json"; }

// Ключ повтора формы: одна модель одной формы на одном контексте.
inline std::string key_of(const Pair& p) {
  return p.id + "|" + p.form + "|" + std::to_string(p.ctx);
}

// Признак с 6 значащими цифрами: точность обучения это переживает,
// файл — вдвое-втрое короче.
inline double compact(double v) {
  if (!std::isfinite(v)) return 0.0;
  char b[32];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return std::strtod(b, nullptr);
}

// Читает пары. Нет файла — пустой вектор без ошибки; нечитаемое или чужая
// версия — err (писатели такой файл не трогают).
inline std::vector<Pair> load(std::string& err) {
  std::vector<Pair> out;
  std::error_code ec;
  if (!std::filesystem::exists(path(), ec)) return out; // файла нет — пусто
  const std::string raw = lh::read_small_file(path());
  if (raw.empty()) {
    err = "planner_pairs.json не читается: " + path();
    return out;
  }
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(raw);
  } catch (const std::exception& e) {
    err = std::string("planner_pairs.json не читается: ") + e.what();
    return out;
  }
  if (!j.is_object() || !j.contains("v") || j["v"] != kVersion) {
    err = "planner_pairs.json: не объект или чужая версия";
    return out;
  }
  // Разбор записи целиком под try: несовпадение типов в поле (строка вместо
  // числа, объект вместо массива) — отказ, а не исключение наружу (демон не
  // падает, файл писателями не затирается).
  try {
    if (auto it = j.find("pairs"); it != j.end() && it->is_array())
      for (auto& r : *it) {
        if (!r.is_object()) continue;
        Pair p;
        p.date = r.value("date", (long long)0);
        p.id = r.value("id", std::string());
        p.eng = r.value("eng", std::string());
        p.form = r.value("form", std::string());
        p.ctx = r.value("ctx", 0);
        p.analytic_mib = r.value("an", (long long)0);
        p.ml_mib = r.value("ml", (long long)0);
        p.fact_mib = r.value("fact", (long long)0);
        if (auto x = r.find("x"); x != r.end() && x->is_array())
          for (auto& v : *x) p.x.push_back(v.is_number() ? v.get<double>() : 0.0);
        if (p.fact_mib > 0 && !p.x.empty()) out.push_back(std::move(p));
      }
  } catch (const std::exception& e) {
    err = std::string("planner_pairs.json: битая запись: ") + e.what();
    out.clear();
  }
  return out;
}

// Пары текущего релиза (обучателю и метрикам; пара без eng — со старой
// записи без пина, не применяется).
inline std::vector<Pair> of_engine(const std::vector<Pair>& all,
                                   const std::string& pin) {
  std::vector<Pair> out;
  for (auto& p : all)
    if (p.eng == pin) out.push_back(p);
  return out;
}

inline bool write_all(const std::vector<Pair>& pairs, std::string& err) {
  nlohmann::json arr = nlohmann::json::array();
  for (auto& p : pairs) {
    nlohmann::json x = nlohmann::json::array();
    for (double v : p.x) x.push_back(compact(v));
    nlohmann::json r = {{"date", p.date},
                        {"id", p.id},
                        {"eng", p.eng},
                        {"form", p.form},
                        {"ctx", p.ctx},
                        {"an", p.analytic_mib},
                        {"fact", p.fact_mib},
                        {"x", std::move(x)}};
    if (p.ml_mib > 0) r["ml"] = p.ml_mib;
    arr.push_back(std::move(r));
  }
  nlohmann::json root = {{"v", kVersion}, {"pairs", std::move(arr)}};
  const std::string tmp = path() + ".tmp";
  if (!lh::write_small_file(tmp, root.dump() + "\n")) {
    err = "не удалось записать " + tmp;
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path(), ec);
  if (ec) {
    err = std::string("замена planner_pairs.json: ") + ec.message();
    return false;
  }
  return true;
}

// Дописывает пару с вытеснением повторов и глобальным потолком. false — err;
// файл при отказе не меняется.
inline bool append(const Pair& rec, std::string& err) {
  static std::mutex mtx;
  std::lock_guard l(mtx);
  std::string rerr;
  std::vector<Pair> pairs = load(rerr);
  if (!rerr.empty()) {
    err = rerr;
    return false;
  }
  Pair p = rec;
  if (p.date == 0) p.date = (long long)std::time(nullptr);
  const std::string key = key_of(p);
  // Повторы той же формы: старейший свой вытесняется (свежий замер той же
  // формы полезнее — данные под текущий пин и текущий движок).
  std::vector<Pair> kept;
  int same = 0;
  for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
    if (key_of(*it) == key && ++same >= (int)kPerKeyCap) continue;
    kept.push_back(*it);
  }
  std::reverse(kept.begin(), kept.end());
  kept.push_back(std::move(p));
  while (kept.size() > kMaxPairs) kept.erase(kept.begin()); // старейшие прочь
  return write_all(kept, err);
}

} // namespace lh::planner_pairs
