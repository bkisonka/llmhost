// pipe_logit_bias_test — порт logit_bias оракула (pipe_logit_bias.h: normalize,
// engine_key, checked) против ожиданий, напечатанных самим оракулом
// (serve/api/logit_bias.py; прогон — из дерева basalt-fork).
#include "pipe_logit_bias.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <iostream>
#include <string>

int main() {
  using nlohmann::json;
  using pipe_logit_bias::Bias;
  using pipe_logit_bias::engine_key;
  using pipe_logit_bias::normalize;
  std::string err;
  Bias b;

  // normalize({'16': -100}) -> {16: -100.0}; key '16:-100'
  assert(normalize(json{{"16", -100}}, 0, b, err) && err.empty());
  assert(b.size() == 1 && b.at(16) == -100.0);
  assert(engine_key(b) == "16:-100");

  // normalize({'42': 0.5}) -> 42:0.5
  assert(normalize(json{{"42", 0.5}}, 0, b, err) && b.at(42) == 0.5);
  assert(engine_key(b) == "42:0.5");

  // normalize({}) -> {}; key ''
  assert(normalize(json::object(), 0, b, err) && b.empty());
  assert(engine_key(b).empty());

  // normalize({'16': -100, '42': 0.5}) -> сортировка по id в значении GEN
  assert(normalize(json{{"42", 0.5}, {"16", -100}}, 0, b, err));
  assert(engine_key(b) == "16:-100,42:0.5");

  // {'abc': 1} -> ERR: logit_bias: 'abc' is not a token id (a non-negative
  // whole number)
  assert(!normalize(json{{"abc", 1}}, 0, b, err));
  assert(err == "logit_bias: 'abc' is not a token id (a non-negative whole number)");

  // {'-5': 1} и {'1.5': 1} — тот же текст
  assert(!normalize(json{{"-5", 1}}, 0, b, err));
  assert(err == "logit_bias: '-5' is not a token id (a non-negative whole number)");
  assert(!normalize(json{{"1.5", 1}}, 0, b, err));
  assert(err == "logit_bias: '1.5' is not a token id (a non-negative whole number)");

  // {'2147483648': 1} -> ERR: token id 2147483648 is outside the model's
  // vocabulary (вне 2^31-1, даже без известного словаря)
  err.clear();
  assert(!normalize(json{{"2147483648", 1}}, 0, b, err));
  assert(err == "logit_bias: token id 2147483648 is outside the model's vocabulary");

  // 20 цифр — тот же отказ, число печатается без ведущих нулей
  err.clear();
  assert(!normalize(json{{"0000000002147483648", 1}}, 0, b, err));
  assert(err == "logit_bias: token id 2147483648 is outside the model's vocabulary");

  // {'1': True}, {'1': 150}, {'1': -100.5} -> ERR: the bias of token 1 must
  // be a number from -100 to 100
  assert(!normalize(json{{"1", true}}, 0, b, err));
  assert(err == "logit_bias: the bias of token 1 must be a number from -100 to 100");
  assert(!normalize(json{{"1", 150}}, 0, b, err));
  assert(err == "logit_bias: the bias of token 1 must be a number from -100 to 100");
  assert(!normalize(json{{"1", -100.5}}, 0, b, err));
  assert(err == "logit_bias: the bias of token 1 must be a number from -100 to 100");

  // {'1': 0.123456789012} -> key '1:0.123456789' (%.9g оракула)
  assert(normalize(json{{"1", 0.123456789012}}, 0, b, err));
  assert(engine_key(b) == "1:0.123456789");

  // {'15': 1} при словаре 10 -> ERR: token id 15 is outside the model's
  // vocabulary
  err.clear();
  assert(!normalize(json{{"15", 1}}, 10, b, err));
  assert(err == "logit_bias: token id 15 is outside the model's vocabulary");

  // {'0': -100, '1': -100} при словаре 2 -> ERR: it bans every token
  err.clear();
  assert(!normalize(json{{"0", -100}, {"1", -100}}, 2, b, err));
  assert(err == "logit_bias: it bans every token");

  // Ведущие нули: int('007') == 7
  assert(normalize(json{{"007", 1}}, 0, b, err) && b.size() == 1 && b.count(7) == 1);
  assert(engine_key(b) == "7:1");

  // checked: сборка без поддержки (started, словарь неизвестен) ненулевой
  // bias отказывает текстом оракула; null-поле — ок и без поддержки.
  assert(!pipe_logit_bias::checked(json{{"logit_bias", json{{"16", -100}}}},
                                   true, false, 0, b, err));
  assert(err == "logit_bias: this engine build cannot apply token biases");
  assert(pipe_logit_bias::checked(json{{"logit_bias", nullptr}}, true, false, 0,
                                  b, err) &&
         b.empty());

  std::cout << "pipe_logit_bias_test: ok\n";
  return 0;
}
