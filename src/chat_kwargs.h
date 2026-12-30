// src/chat_kwargs.h — настройки думания из тела chat-запроса как kwargs шаблона:
// правила python-оракула (serve/frontend.py, openai_to_messages — блок kwargs), дословно.
// Пайповый путь descriptor-семьи кладёт результат в MSG-kwargs движка (family_pipe_serve
// в proxy.cpp); настройка секции модели (reasoning-effort) подмешивается там же — как
// --reasoning-effort сервера оракула, когда запрос не назвал ни усилия, ни переключателя.
// Отказ — false и текст оракула (клиенту 400).  Только заголовок: юнит chat_kwargs_test.
#pragma once

#include <nlohmann/json.hpp>

#include <cctype>
#include <cmath>
#include <map>
#include <string>

namespace chat_kwargs {

// repr значения JSON по-питоновски — для текстов отказа оракула ('текст',
// True, None, [1, 2]).
inline std::string py_repr(const nlohmann::json& v) {
  if (v.is_string()) return "'" + v.get<std::string>() + "'";
  if (v.is_null()) return "None";
  if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
  if (v.is_array()) {
    std::string out;
    for (const auto& x : v) out += (out.empty() ? "" : ", ") + py_repr(x);
    return "[" + out + "]";
  }
  if (v.is_object()) {
    std::string out;
    for (auto it = v.begin(); it != v.end(); ++it)
      out += (out.empty() ? std::string() : ", ") + "'" + it.key() + "': " + py_repr(it.value());
    return "{" + out + "}";
  }
  return v.dump();
}

// Усилие размышления как kwargs шаблона (оракул: frontend.effort_kwargs):
// None или "" — ничего; false и написания выключения — {"enable_thinking":
// false}; число 1..100 — уровень диалекта; прочее — low/medium/high/max (xhigh
// и maximum — это max).  Неизвестное — false и текст отказа оракула в err.
inline bool effort_kwargs(const nlohmann::json& value, nlohmann::json& out,
                        std::string& err) {
  if (value.is_null() || (value.is_string() && value.get<std::string>().empty()))
    return true;
  if (value.is_boolean() && !value.get<bool>()) {
    out["enable_thinking"] = false;
    return true;
  }
  std::string key = value.is_string() ? value.get<std::string>() : value.dump();
  const auto a = key.find_first_not_of(" \t\r\n\f\v");
  key = a == std::string::npos ? std::string()
                               : key.substr(a, key.find_last_not_of(" \t\r\n\f\v") - a + 1);
  for (auto& c : key) c = (char)tolower((unsigned char)c);
  const bool digits = !key.empty() && key.find_first_not_of("0123456789") == std::string::npos;
  if (digits && key.size() <= 3 && std::stoll(key) >= 1 && std::stoll(key) <= 100) {
    out["reasoning_effort"] = std::stoll(key);
    return true;
  }
  static const std::map<std::string, const char*> kEffort = {
      {"none", nullptr},         {"off", nullptr},      {"minimal", "minimal"},
      {"disabled", nullptr},     {"false", nullptr},    {"no_think", nullptr},
      {"low", "low"},            {"medium", "medium"},  {"high", "high"},
      {"xhigh", "max"},          {"max", "max"},        {"maximum", "max"}};
  const auto it = kEffort.find(key);
  if (it == kEffort.end()) {
    err = "unknown reasoning effort " + py_repr(value) +
          ": use none, low, medium, high or max";
    return false;
  }
  if (!it->second)
    out["enable_thinking"] = false;
  else
    out["reasoning_effort"] = it->second;
  return true;
}

// python: falsy значение JSON (None, False, 0, "", пустой массив или объект)
inline bool py_falsy(const nlohmann::json& v) {
  if (v.is_null()) return true;
  if (v.is_boolean()) return !v.get<bool>();
  if (v.is_number()) return v == 0;
  return v.empty();
}

// Настройки думания из тела запроса — как их собирает оракул (serve/frontend.py,
// openai_to_messages): reasoning_budget (llama.cpp), reasoning_effort или
// reasoning.effort, выключатели (reasoning.enabled=false, enable_thinking=false,
// chat_template_kwargs.enable_thinking/thinking=false), затем
// chat_template_kwargs.reasoning_effort; выключение из любого поля — целиком
// kwargs; chat_template_kwargs.preserve_reasoning переезжает как есть.  False —
// отказ оракула текстом в err (клиенту 400).
inline bool request(const nlohmann::json& j, nlohmann::json& out,
                         std::string& err) {
  out = nlohmann::json::object();
  // llama_budget: 0 — выключено, отрицательное — наивысшее, N — уровень бюджета
  if (j.contains("reasoning_budget") && !j["reasoning_budget"].is_null()) {
    const nlohmann::json& v = j["reasoning_budget"];
    long long n = 0;
    if (v.is_number_float() && v.get<double>() == std::floor(v.get<double>()))
      n = v.get<double>() >= 9.2e18 ? (long long)9.2e18
          : v.get<double>() <= -9.2e18 ? (long long)-9.2e18
                                       : (long long)v.get<double>();
    else if (v.is_number_integer() && !v.is_boolean())
      n = v.get<long long>();
    else {
      err = "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not " +
            py_repr(v);
      return false;
    }
    if (n == 0)
      out["enable_thinking"] = false;
    else
      out["reasoning_effort"] = n < 0 ? "max" : (n <= 2048 ? "low" : n <= 8192 ? "medium" : "high");
  }
  const nlohmann::json reasoning = j.contains("reasoning") && j["reasoning"].is_object()
                                       ? j["reasoning"]
                                       : nlohmann::json::object();
  const nlohmann::json* effort = j.contains("reasoning_effort") && !py_falsy(j["reasoning_effort"])
                                     ? &j["reasoning_effort"]
                                 : reasoning.contains("effort") ? &reasoning["effort"]
                                                                : nullptr;
  if (effort && !effort_kwargs(*effort, out, err)) return false;
  if (reasoning.contains("enabled") && reasoning["enabled"] == false)
    out["enable_thinking"] = false;
  if (j.contains("enable_thinking") && j["enable_thinking"] == false)
    out["enable_thinking"] = false;
  nlohmann::json template_kw = nlohmann::json::object();
  if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null()) {
    if (!j["chat_template_kwargs"].is_object()) {
      err = "chat_template_kwargs must be an object";
      return false;
    }
    template_kw = j["chat_template_kwargs"];
  }
  if (template_kw.contains("reasoning_effort") &&
      !effort_kwargs(template_kw["reasoning_effort"], out, err))
    return false;
  // chat_template_kwargs.thinking — имя enable_thinking у Qwen4 и сильнее его
  if (template_kw.contains("enable_thinking") && !template_kw.contains("thinking") &&
      py_falsy(template_kw["enable_thinking"]))
    out["enable_thinking"] = false;
  else if (template_kw.contains("thinking") && py_falsy(template_kw["thinking"]))
    out["enable_thinking"] = false;
  if (out.contains("enable_thinking") && out["enable_thinking"] == false)
    out = nlohmann::json::object({{"enable_thinking", false}});
  if (template_kw.contains("preserve_reasoning") && !template_kw["preserve_reasoning"].is_null()) {
    if (!template_kw["preserve_reasoning"].is_boolean()) {
      err = "preserve_reasoning: expected true or false, not " +
            py_repr(template_kw["preserve_reasoning"]);
      return false;
    }
    out["preserve_reasoning"] = template_kw["preserve_reasoning"];
  }
  return true;
}

} // namespace chat_kwargs
