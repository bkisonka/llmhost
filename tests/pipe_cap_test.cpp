// tests/pipe_cap_test.cpp — потолок ответа пайпового пути (src/pipe_cap.h) против
// python-оракула (serve/handler_body.py _checked_max_tokens; serve/api/openai.py
// finish_reason): ожидания ниже напечатаны оракулом — тело запроса и выбранное им
// число (0 — «остаток контекста») или текст отказа, в обоих порядках ключей (чат:
// max_completion_tokens, затем max_tokens; completions: наоборот).
// Второй столбец — число для головы движка при контексте 262144: остаток контекста
// — весь контекст (clip движка укорачивает его до места после промпта),
// именованный — не выше контекста; без известного контекста остаток — 2^20.
#include "pipe_cap.h"

#include <algorithm>
#include <cstdio>
#include <string>

namespace {

int g_failures = 0;
int g_checks = 0;

constexpr long long kCtx = 262144;

struct Case {
  const char* name;
  const char* fields;   // поля запроса (JSON)
  long long chat;       // число оракула в порядке чата; 0 — остаток контекста
  long long raw;        // то же в порядке completions
  const char* refusal;  // текст отказа оракула — или nullptr
};

const Case kCases[] = {
    {"nothing", R"({})", 0, 0, nullptr},
    {"mt_16", R"({"max_tokens": 16})", 16, 16, nullptr},
    {"mt_null", R"({"max_tokens": null})", 0, 0, nullptr},
    {"mt_0", R"({"max_tokens": 0})", 0, 0, nullptr},
    {"mt_neg1", R"({"max_tokens": -1})", -1, -1, nullptr},
    {"mt_neg2_refused", R"({"max_tokens": -2})", 0, 0, R"(max_tokens: expected an integer >= -1, not -2)"},
    {"mt_string_refused", R"({"max_tokens": "16"})", 0, 0, R"(max_tokens: expected an integer, not '16')"},
    {"mt_true_refused", R"({"max_tokens": true})", 0, 0, R"(max_tokens: expected an integer, not True)"},
    {"mt_false_refused", R"({"max_tokens": false})", 0, 0, R"(max_tokens: expected an integer, not False)"},
    {"mt_16_0_refused", R"({"max_tokens": 16.0})", 0, 0, R"(max_tokens: expected an integer, not 16.0)"},
    {"mt_16_5_refused", R"({"max_tokens": 16.5})", 0, 0, R"(max_tokens: expected an integer, not 16.5)"},
    {"mt_1000000", R"({"max_tokens": 1000000})", 1000000, 1000000, nullptr},
    {"mt_5000000", R"({"max_tokens": 5000000})", 5000000, 5000000, nullptr},
    {"mct_32", R"({"max_completion_tokens": 32})", 32, 32, nullptr},
    {"mct_0_mt_50", R"({"max_completion_tokens": 0, "max_tokens": 50})", 50, 50, nullptr},
    {"mct_0_mt_0", R"({"max_completion_tokens": 0, "max_tokens": 0})", 0, 0, nullptr},
    // Порядок ключей решает: -1 в первом прочитанном ключе — уже выбор
    {"mct_neg1_mt_50", R"({"max_completion_tokens": -1, "max_tokens": 50})", -1, 50, nullptr},
    {"mct_null_mt_7", R"({"max_completion_tokens": null, "max_tokens": 7})", 7, 7, nullptr},
    {"mct_5_mt_50", R"({"max_completion_tokens": 5, "max_tokens": 50})", 5, 50, nullptr},
    {"mct_x_mt_5_refused", R"({"max_completion_tokens": "x", "max_tokens": 5})", 0, 0, R"(max_completion_tokens: expected an integer, not 'x')"},
    {"mt_5_mct_x_refused", R"({"max_tokens": 5, "max_completion_tokens": "x"})", 0, 0, R"(max_completion_tokens: expected an integer, not 'x')"},
    {"mt_neg2_mct_50_refused", R"({"max_tokens": -2, "max_completion_tokens": 50})", 0, 0, R"(max_tokens: expected an integer >= -1, not -2)"},
    {"mt_7_mct_null", R"({"max_tokens": 7, "max_completion_tokens": null})", 7, 7, nullptr},
    {"mct_neg5_refused", R"({"max_completion_tokens": -5})", 0, 0, R"(max_completion_tokens: expected an integer >= -1, not -5)"},
    {"mct_1_5_refused", R"({"max_completion_tokens": 1.5})", 0, 0, R"(max_completion_tokens: expected an integer, not 1.5)"},
};

} // namespace

int main() {
  for (bool chat : {true, false}) {
    for (const Case& c : kCases) {
      ++g_checks;
      const nlohmann::json req = nlohmann::json::parse(c.fields);
      long long max_new = -7;
      std::string err;
      const bool ok = pipe_cap::request(req, chat, kCtx, max_new, err);
      if (c.refusal) {
        if (ok) {
          ++g_failures;
          std::fprintf(stderr, "%s (%s): the port gave %lld; the oracle refused «%s»\n",
                       c.name, chat ? "chat" : "completions", max_new, c.refusal);
        } else if (err != c.refusal) {
          ++g_failures;
          std::fprintf(stderr, "%s (%s): the port refused «%s»; the oracle refused «%s»\n",
                       c.name, chat ? "chat" : "completions", err.c_str(), c.refusal);
        }
        continue;
      }
      const long long picked = chat ? c.chat : c.raw;
      const long long want = picked <= 0 ? kCtx : std::min(picked, kCtx);
      if (!ok || max_new != want) {
        ++g_failures;
        std::fprintf(stderr, "%s (%s): the port gave %lld (ok=%d, err «%s»); the oracle %lld → %lld\n",
                     c.name, chat ? "chat" : "completions", max_new, (int)ok, err.c_str(),
                     picked, want);
      }
      // Контекст движку неизвестен (READY без числа): именованный потолок
      // едет как назван, остаток контекста — прежний потолок прокси.
      long long free_ctx = -7;
      const bool ok2 = pipe_cap::request(req, chat, 0, free_ctx, err);
      const long long want2 = picked <= 0 ? pipe_cap::kUnnamedCtx : picked;
      if (!ok2 || free_ctx != want2) {
        ++g_failures;
        std::fprintf(stderr, "%s (%s): без контекста the port gave %lld (ok=%d); wanted %lld\n",
                     c.name, chat ? "chat" : "completions", free_ctx, (int)ok2, want2);
      }
    }
  }

  // Слово DONE движка как finish_reason (api/openai.py: «tool_calls» — только
  // целые вызовы и stop; «length» — только по слову движка).
  struct Fin {
    const char* engine;
    bool whole;
    const char* want;
  };
  for (const Fin& f : {Fin{"stop", true, "tool_calls"}, Fin{"stop", false, "stop"},
                       Fin{"length", true, "length"}, Fin{"length", false, "length"},
                       Fin{"cancel", false, "stop"}, Fin{"cancel", true, "stop"},
                       Fin{"error", false, "stop"}, Fin{"", false, "stop"}}) {
    ++g_checks;
    const char* got = pipe_cap::finish_reason(f.engine, f.whole);
    if (std::string(got) != f.want) {
      ++g_failures;
      std::fprintf(stderr, "finish «%s» whole=%d: the port gave %s; the oracle %s\n",
                   f.engine, (int)f.whole, got, f.want);
    }
  }

  std::fprintf(stderr, "pipe_cap: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
