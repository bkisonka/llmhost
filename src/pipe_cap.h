// src/pipe_cap.h — потолок ответа и причина завершения пайпового пути
// (descriptor-семьи, family_pipe_serve в proxy.cpp): правило python-оракула
// (serve/handler_body.py _checked_max_tokens, serve/service_prompt.py _fit,
// serve/api/openai.py finish_reason), дословно.  Только заголовок: юнит
// pipe_cap_test — ожидания напечатаны оракулом.
//
// Потолок. Оракул читает max_completion_tokens / max_tokens (у чата первым —
// новое имя OpenAI, у completions — max_tokens): целое; null, 0 и -1 значат
// «остаток контекста»; меньше -1 и не-целое — отказ 400. Остаток контекста
// считает слой запроса движка. Протокол числа 0 не принимает («ERR bad
// request: max_new»), поэтому «остаток контекста» — контекст движка целиком
// (READY): с clip=1 движок сам укорачивает потолок до места после промпта
// (request_image.cpp prepare_prompt). Там же укорачивается именованный
// потолок выше контекста. Прежде запрос без потолка получал 1024 токена:
// думающая модель тратила их на рассуждение, ответ приходил пустым с finish
// length, и агент-клиент повторял запрос, пока сессию не останавливали (26.12).
//
// Причина завершения — слово DONE движка: «tool_calls», когда все вызовы целы
// и движок кончил сам (stop); иначе «length» только по слову движка (потолок
// или место в контексте), всё прочее читается «stop». Прежде причина
// выводилась сравнением с потолком запроса — ответ, срезанный движком по
// месту в контексте, читался «stop».
#pragma once

#include "chat_kwargs.h" // py_repr — тексты отказа оракула

#include <algorithm>
#include <climits>
#include <string>

namespace pipe_cap {

// Ключи потолка в порядке чтения оракула.
inline constexpr const char* kChatKeys[] = {"max_completion_tokens", "max_tokens"};
inline constexpr const char* kRawKeys[] = {"max_tokens", "max_completion_tokens"};

// Остаток контекста, когда движок не назвал контекст (READY без числа):
// прежний потолок прокси.
inline constexpr long long kUnnamedCtx = 1LL << 20;

// Число оракула: первое ненулевое из ключей (0 — остаток контекста), либо
// false и текст отказа.
inline bool picked(const nlohmann::json& j, bool chat, long long& out,
                   std::string& err) {
  out = 0;
  auto& keys = chat ? kChatKeys : kRawKeys;
  for (const char* key : keys) {
    const nlohmann::json* v = j.contains(key) ? &j[key] : nullptr;
    if (!v || v->is_null()) continue;
    if (v->is_boolean() || !v->is_number_integer()) {
      err = std::string(key) + ": expected an integer, not " + chat_kwargs::py_repr(*v);
      return false;
    }
    const long long n = v->is_number_unsigned() &&
                                v->get<unsigned long long>() > (unsigned long long)LLONG_MAX
                            ? LLONG_MAX
                            : v->get<long long>();
    if (n < -1) {
      err = std::string(key) + ": expected an integer >= -1, not " + chat_kwargs::py_repr(*v);
      return false;
    }
    if (out == 0 && n != 0) out = n;
  }
  return true;
}

// Число для головы «MSG <max_new>». ctx — контекст движка (Engine::ctx).
// Именованный потолок не выше контекста: движку не едет число больше его
// собственного контекста (clip=1 укорачивает и остаток, и излишек имени).
inline bool request(const nlohmann::json& j, bool chat, long long ctx,
                    long long& max_new, std::string& err) {
  long long p = 0;
  if (!picked(j, chat, p, err)) return false;
  max_new = p > 0 ? p : (ctx > 0 ? ctx : kUnnamedCtx);
  if (ctx > 0) max_new = std::min(max_new, ctx);
  return true;
}

// Слово DONE движка как finish_reason OpenAI (api/openai.py finish_reason и
// конец openai_chunks): «tool_calls» — вызовы все целые (насос уже снял
// срезанный хвост) и движок кончил сам.
inline const char* finish_reason(const std::string& engine_finish,
                                 bool whole_calls) {
  if (whole_calls && engine_finish == "stop") return "tool_calls";
  return engine_finish == "length" ? "length" : "stop";
}

} // namespace pipe_cap
