// src/pipe_sampling.h — параметры сэмплинга пайпового запроса: проверка тела и
// хвост строки запроса движка, правила python-оракула дословно.
//
//   проверка    — serve/config.py checked_sampling по SAMPLING_KEYS, для ключей,
//                 которые пайповый путь передаёт движку; порядок оракула — в
//                 отказе называется первый вне правила;
//   хвост строки — serve/engine/process.py sampling_keys: нейтральные значения
//                 не передаются (температура 0 — жадный отбор, как отсутствие;
//                 повтор 1, частота 0, присутствие 0); с любым включённым
//                 штрафом едет окно penalty_last_n — запроса или 64 (окно движка
//                 по умолчанию);
//   n           — serve/api/openai.py checked_n: движок генерирует одну
//                 последовательность, всё кроме 1 — отказ до потока.
//
// Отказ — false и текст оракула в err (клиенту 400). Только заголовок: юнит
// pipe_sampling_test (ожидания в нём напечатаны самим оракулом).
#pragma once

#include "chat_kwargs.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace pipe_sampling {

using Kwargs = std::vector<std::pair<std::string, std::string>>;

// python config._num: bool — не число; целое — число; дробное — число, если конечное.
inline bool py_num(const nlohmann::json& v) {
  if (v.is_boolean()) return false;
  if (v.is_number_integer()) return true;
  return v.is_number_float() && std::isfinite(v.get<double>());
}

// python config._whole: как _num, дробное — только с целым значением.
inline bool py_whole(const nlohmann::json& v) {
  if (v.is_boolean()) return false;
  if (v.is_number_integer()) return true;
  return v.is_number_float() && std::isfinite(v.get<double>()) &&
         v.get<double>() == std::floor(v.get<double>());
}

// float(v)!r — запись дробного числа в тексте оракула и строки запроса;
// nlohmann печатает double кратчайшей верной формой, как repr питона.
inline std::string float_repr(const nlohmann::json& v) {
  return nlohmann::json(v.get<double>()).dump();
}

// Целое значения для top_k, penalty_last_n и seed (оракул: int(v)): целое JSON
// — его цифры; дробное с целым значением — в пределах long long; иное (в Python
// такое целое записать можно, здесь нет) — не едет.
inline bool whole_repr(const nlohmann::json& v, std::string& out) {
  if (v.is_number_integer()) {
    out = v.dump();
    return true;
  }
  if (!v.is_number_float()) return false;
  const double d = v.get<double>();
  if (d < -9223372036854775808.0 || d >= 9223372036854775808.0) return false;
  out = std::to_string((long long)d);
  return true;
}

// checked_sampling: absent или null — умолчание; иначе правило SAMPLING_KEYS.
inline bool checked(const nlohmann::json& j, std::string& err) {
  const nlohmann::json* v = nullptr;
  const auto named = [&](const char* k) -> const nlohmann::json* {
    return j.contains(k) && !j[k].is_null() ? &j[k] : nullptr;
  };
  const auto refuse = [&](const char* key, const char* expected) {
    err = std::string(key) + ": expected " + expected + ", not " + chat_kwargs::py_repr(*v);
    return false;
  };
  // Порядок — SAMPLING_KEYS оракула.
  if ((v = named("temperature")) && !(py_num(*v) && v->get<double>() >= 0))
    return refuse("temperature", "a number >= 0 (0 = greedy)");
  if ((v = named("top_p")) && !(py_num(*v) && v->get<double>() > 0 && v->get<double>() <= 1))
    return refuse("top_p", "0 < top_p <= 1");
  if ((v = named("min_p")) && !(py_num(*v) && v->get<double>() >= 0 && v->get<double>() <= 1))
    return refuse("min_p", "0 <= min_p <= 1");
  if ((v = named("top_k")) && !(py_whole(*v) && v->get<double>() >= -1))
    return refuse("top_k", "an integer >= -1 (0 or -1 = off: every token)");
  if ((v = named("presence_penalty")) && !py_num(*v))
    return refuse("presence_penalty", "a number");
  if ((v = named("frequency_penalty")) && !py_num(*v))
    return refuse("frequency_penalty", "a number");
  if ((v = named("repetition_penalty")) && !(py_num(*v) && v->get<double>() > 0))
    return refuse("repetition_penalty", "a number > 0 (1 = off)");
  // Предел окна — kPenaltyWindowCap движка (src/program/serve/state.hpp)
  if ((v = named("penalty_last_n")) &&
      !(py_whole(*v) && v->get<double>() >= 0 && v->get<double>() <= 4096))
    return refuse("penalty_last_n", "an integer 0..4096 (the engine's penalty window)");
  // -2**63 <= v < 2**64: целое JSON всегда в пределах (сравнение по значению
  // double округлило бы 2**64 - 1 до 2**64 и отвергло его); дробное — по значению
  if ((v = named("seed")) &&
      !(v->is_number_integer() ||
        (py_whole(*v) && v->get<double>() >= -9223372036854775808.0 &&
         v->get<double>() < 18446744073709551616.0)))
    return refuse("seed", "an integer");
  return true;
}

// checked_n: absent или null — одна последовательность; целое 1 — тоже.
inline bool checked_n(const nlohmann::json& j, std::string& err) {
  if (!j.contains("n") || j["n"].is_null()) return true;
  const nlohmann::json& n = j["n"];
  if (n.is_number_integer() && n.get<long long>() == 1) return true;
  err = "n: only 1 choice per request, not " + chat_kwargs::py_repr(n);
  return false;
}

// sampling_keys оракула — те же ключи в его порядке, парами «имя, значение»
// (без ведущего пробела: голову строки собирает драйвер). Значение вне
// правила не проверяется — сначала checked.
inline Kwargs keys(const nlohmann::json& j) {
  Kwargs out;
  const auto get = [&](const char* k) -> const nlohmann::json* {
    return j.contains(k) && !j[k].is_null() ? &j[k] : nullptr;
  };
  const nlohmann::json* v = nullptr;
  if ((v = get("temperature")) && py_num(*v) && v->get<double>() > 0)
    out.push_back({"temperature", float_repr(*v)});
  if ((v = get("top_p")) && py_num(*v)) out.push_back({"top_p", float_repr(*v)});
  std::string whole;
  if ((v = get("top_k")) && py_num(*v) && whole_repr(*v, whole))
    out.push_back({"top_k", whole});
  if ((v = get("min_p")) && py_num(*v)) out.push_back({"min_p", float_repr(*v)});
  const auto on = [&](const char* k, double off) {
    const nlohmann::json* x = get(k);
    return x && py_num(*x) && x->get<double>() != off;
  };
  const bool repeat = on("repetition_penalty", 1.0);
  const bool freq = on("frequency_penalty", 0.0);
  const bool present = on("presence_penalty", 0.0);
  if (repeat) out.push_back({"penalty_repeat", float_repr(j["repetition_penalty"])});
  if (freq) out.push_back({"penalty_freq", float_repr(j["frequency_penalty"])});
  if (present) out.push_back({"penalty_present", float_repr(j["presence_penalty"])});
  if (repeat || freq || present) {
    const nlohmann::json* pln = get("penalty_last_n");
    out.push_back({"penalty_last_n", pln && py_num(*pln) && whole_repr(*pln, whole) ? whole : "64"});
  }
  if ((v = get("seed")) && py_num(*v) && whole_repr(*v, whole))
    out.push_back({"seed", whole});
  return out;
}

} // namespace pipe_sampling
