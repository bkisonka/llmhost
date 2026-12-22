// Состояние автожизненного цикла корректора — planner_auto.json (рядом с
// planner.model). Ключ [general] planner = auto означает «решает демон»:
// фаза цикла живёт здесь, а не в конфиге — пользовательский ключ остаётся
// нетронутым, решение и его причина — данные. Пишет только обучатель
// (восьмой фоновый поток sup_watch); план (sup_plan) читает на вызове,
// как и planner.model — маленький файл, перечитывание дешевле рассинхрона.
//
// Фазы: collecting — пары копятся, корректор выключен; active — критерии
// выпуска пройдены, корректор включён (переобучения продолжаются);
// rollback — живой MAE деградировал, до смены релиза движка корректор не
// включается (терминальная фаза пина: без неё обучатель качался бы
// включение/откат на тех же парах). Смена релиза сбрасывает состояние в
// collecting — применимость модели по релизу и так гейтится при загрузке.
#pragma once
#include "util.h"

#include <ctime>
#include <filesystem>
#include <string>
#include <system_error>

#include <nlohmann/json.hpp>

namespace lh::planner_auto {

constexpr int kVersion = 1;

struct State {
  std::string phase = "collecting"; // collecting | active | rollback
  std::string eng;                  // релиз, на котором идёт цикл
  std::string reason;               // причина последнего решения (журналу)
  long long date = 0;               // последнее решение (unix)
  long long trained = 0;            // когда обучалась действующая модель
  int pairs = 0;                    // пар релиза на момент решения
  int forms = 0;                    // разных форм на момент решения
  int tried_pairs = 0;              // потолок попыток выпуска (громкость лога)
  int trained_pairs = 0;            // пар действующей модели (порог дообучения)
  double holdout_mae = 0, base_mae = 0;
};

inline std::string path() { return lh::app_dir() + "/planner_auto.json"; }

// Нет файла — collecting с пустым релизом (обучатель проставит свой);
// нечитаемое или чужая версия — err: план считает корректор выключенным,
// обучатель файл не перезаписывает (fail-closed).
inline State load(std::string& err) {
  State st;
  std::error_code fec;
  if (!std::filesystem::exists(path(), fec)) return st; // файла нет — collecting
  const std::string raw = lh::read_small_file(path());
  if (raw.empty()) {
    err = "planner_auto.json не читается: " + path();
    return st;
  }
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(raw);
  } catch (const std::exception& e) {
    err = std::string("planner_auto.json не читается: ") + e.what();
    return st;
  }
  if (!j.is_object() || !j.contains("v") || j["v"] != kVersion) {
    err = "planner_auto.json: не объект или чужая версия";
    return st;
  }
  // Поля — под try: несовпадение типов (строка вместо числа) — отказ
  // загрузки, а не исключение в поток-обучатель или план.
  try {
    st.phase = j.value("phase", std::string("collecting"));
    st.eng = j.value("eng", std::string());
    st.reason = j.value("reason", std::string());
    st.date = j.value("date", (long long)0);
    st.trained = j.value("trained", (long long)0);
    st.pairs = j.value("pairs", 0);
    st.forms = j.value("forms", 0);
    st.tried_pairs = j.value("tried_pairs", 0);
    st.trained_pairs = j.value("trained_pairs", 0);
    st.holdout_mae = j.value("holdout_mae", 0.0);
    st.base_mae = j.value("base_mae", 0.0);
  } catch (const std::exception& e) {
    err = std::string("planner_auto.json: битая запись: ") + e.what();
    st = State{};
  }
  return st;
}

inline bool save(const State& st, std::string& err) {
  nlohmann::json root = {{"v", kVersion},
                         {"phase", st.phase},
                         {"eng", st.eng},
                         {"date", st.date},
                         {"pairs", st.pairs},
                         {"forms", st.forms},
                         {"tried_pairs", st.tried_pairs},
                         {"trained_pairs", st.trained_pairs},
                         {"holdout_mae", st.holdout_mae},
                         {"base_mae", st.base_mae}};
  if (st.trained > 0) root["trained"] = st.trained;
  if (!st.reason.empty()) root["reason"] = st.reason;
  const std::string tmp = path() + ".tmp";
  if (!lh::write_small_file(tmp, root.dump(2) + "\n")) {
    err = "не удалось записать " + tmp;
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path(), ec);
  if (ec) {
    err = std::string("замена planner_auto.json: ") + ec.message();
    return false;
  }
  return true;
}

// Корректор включён в фазе auto: active и ровно на текущем релизе (модель
// чужого релиза и так не загрузится — здесь честная фаза, не надежда).
inline bool corrector_active(const State& st, const std::string& pin) {
  return st.phase == "active" && st.eng == pin;
}

// Итог для клиентов (status_json и /v0/engine — один сборщик): режим ключа
// рядом с фазой файла. heuristic/hybrid состояния не имеют — фаза файла
// рядом лишь след прошлого auto-цикла; битое состояние — режим без фазы.
inline nlohmann::json status_json(const std::string& mode) {
  nlohmann::json j = {{"mode", mode}};
  std::string err;
  const State st = load(err);
  if (!err.empty()) return j;
  j["phase"] = st.phase;
  j["pairs"] = st.pairs;
  if (!st.eng.empty()) j["eng"] = st.eng;
  if (!st.reason.empty()) j["reason"] = st.reason;
  if (st.date > 0) j["date"] = st.date;
  if (st.trained > 0) j["trained"] = st.trained;
  if (st.phase != "collecting") {
    j["forms"] = st.forms;
    j["holdout_mae"] = st.holdout_mae;
    j["base_mae"] = st.base_mae;
  }
  return j;
}

} // namespace lh::planner_auto
