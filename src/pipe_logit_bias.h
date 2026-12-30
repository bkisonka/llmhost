// src/pipe_logit_bias.h — OpenAI `logit_bias`: правила python-оракула дословно
// (serve/api/logit_bias.py: normalize, engine_key, checked).
//
//   normalize  — тело поля в {токен: bias}; ключи — строки неотрицательных
//                целых ([0-9]+); токен до 2^31-1 и (при известном словаре)
//                внутри него; bias — число -100..100 (-100 — запрет токена);
//                дубликат токена и запрет всего словаря — отказ;
//   engine_key — значение GEN-строки «id:value,…» по возрастанию id, число
//                в формате %.9g (python: f"{b:.9g}"); пусто без bias;
//   checked    — normalize + требование поддержки движком: размер словаря
//                движок сообщает строкой «INFO logit_bias=N»; у сборки без
//                поддержки ненулевой bias — отказ.
//
// Только заголовок: юнит pipe_logit_bias_test — ожидания напечатаны оракулом.
#pragma once

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace pipe_logit_bias {

using Bias = std::map<long long, double>;

// python: int(key) без границ — длинная строка цифр значит «за пределами»;
// текст ошибки печатает число без ведущих нулей (int-представление).
inline bool token_of(const std::string& key, long long& token,
                     std::string& token_text, std::string& err) {
  if (key.empty() || key.find_first_not_of("0123456789") != std::string::npos) {
    err = "logit_bias: '" + key + "' is not a token id (a non-negative whole number)";
    return false;
  }
  size_t nz = key.find_first_not_of('0');
  token_text = nz == std::string::npos ? "0" : key.substr(nz);
  if (token_text.size() > 10 ||
      (token_text.size() == 10 && token_text > "2147483647")) {
    err = "logit_bias: token id " + token_text +
          " is outside the model's vocabulary";
    return false;
  }
  token = std::stoll(token_text);
  return true;
}

// python normalize: тело поля logit_bias (absent — null) в карту; vocab —
// известный размер словаря движка (0 — неизвестен: проверка диапазона id и
// запрета всего словаря не применяется). Отказ — false и текст оракула.
inline bool normalize(const nlohmann::json& v, long long vocab, Bias& out,
                      std::string& err) {
  out.clear();
  if (v.is_null()) return true;
  if (!v.is_object()) {
    err = "logit_bias: expected an object mapping token ids to biases";
    return false;
  }
  for (auto it = v.begin(); it != v.end(); ++it) {
    long long token = 0;
    std::string token_text;
    if (!token_of(it.key(), token, token_text, err)) return false;
    const nlohmann::json& bias = it.value();
    if (bias.is_boolean() ||
        (!bias.is_number_integer() && !bias.is_number_float()) ||
        !std::isfinite(bias.get<double>()) || bias.get<double>() < -100 ||
        bias.get<double>() > 100) {
      err = "logit_bias: the bias of token " + token_text +
            " must be a number from -100 to 100";
      return false;
    }
    if (out.count(token) > 0) {
      err = "logit_bias: token id " + token_text + " appears twice";
      return false;
    }
    if (vocab > 0 && token >= vocab) {
      err = "logit_bias: token id " + token_text +
            " is outside the model's vocabulary";
      return false;
    }
    out[token] = bias.get<double>();
  }
  if (vocab > 0) {
    size_t banned = 0;
    for (const auto& [t, b] : out) {
      (void)t;
      if (b == -100.0) ++banned;
    }
    if ((long long)banned >= vocab) {
      err = "logit_bias: it bans every token";
      return false;
    }
  }
  return true;
}

// python engine_key: GEN-значение «id:value,…» (значение как %.9g, python
// f"{b:.9g}"); пустая карта — пустая строка.
inline std::string engine_key(const Bias& bias) {
  if (bias.empty()) return "";
  std::string out;
  char num[32];
  for (const auto& [i, b] : bias) {
    if (!out.empty()) out += ",";
    std::snprintf(num, sizeof num, "%.9g", b);
    out += std::to_string(i) + ":" + num;
  }
  return out;
}

// python checked: normalize + поддержка движком. started — INFO контекста
// получен; known — движок сообщил словарь («INFO logit_bias=N», N > 1).
// Отказ — false и текст оракула в err.
inline bool checked(const nlohmann::json& v, bool started, bool known,
                    long long vocab, Bias& out, std::string& err) {
  if (!normalize(v, known ? vocab : 0, out, err)) return false;
  if (!out.empty() && started && !known) {
    err = "logit_bias: this engine build cannot apply token biases";
    return false;
  }
  return true;
}

} // namespace pipe_logit_bias
