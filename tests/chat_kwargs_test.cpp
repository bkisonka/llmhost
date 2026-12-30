// tests/chat_kwargs_test.cpp — настройки думания из тела запроса как kwargs шаблона
// (src/chat_kwargs.h) против python-оракула (serve/frontend.py, openai_to_messages —
// его третий элемент): ожидания ниже напечатаны оракулом, каждое — тело запроса и его
// kwargs (или текст отказа).
#include "chat_kwargs.h"

#include <cstdio>
#include <string>

namespace {

int g_failures = 0;
int g_checks = 0;

struct Case {
  const char* name;
  const char* fields;      // поля запроса сверх messages (JSON)
  const char* kwargs;      // kwargs оракула (JSON) — или nullptr при отказе
  const char* refusal;     // текст отказа оракула — или nullptr
};

const Case kCases[] = {
    {"nothing", R"({})", R"({})", nullptr},
    {"effort_low", R"({"reasoning_effort": "low"})", R"({"reasoning_effort": "low"})", nullptr},
    {"effort_high", R"({"reasoning_effort": "high"})", R"({"reasoning_effort": "high"})", nullptr},
    {"effort_xhigh_is_max", R"({"reasoning_effort": "xhigh"})", R"({"reasoning_effort": "max"})", nullptr},
    {"effort_max", R"({"reasoning_effort": "max"})", R"({"reasoning_effort": "max"})", nullptr},
    {"effort_maximum_is_max", R"({"reasoning_effort": "maximum"})", R"({"reasoning_effort": "max"})", nullptr},
    {"effort_medium", R"({"reasoning_effort": "medium"})", R"({"reasoning_effort": "medium"})", nullptr},
    {"effort_minimal", R"({"reasoning_effort": "minimal"})", R"({"reasoning_effort": "minimal"})", nullptr},
    {"effort_none_off", R"({"reasoning_effort": "none"})", R"({"enable_thinking": false})", nullptr},
    {"effort_off", R"({"reasoning_effort": "off"})", R"({"enable_thinking": false})", nullptr},
    {"effort_disabled", R"({"reasoning_effort": "disabled"})", R"({"enable_thinking": false})", nullptr},
    {"effort_no_think", R"({"reasoning_effort": "no_think"})", R"({"enable_thinking": false})", nullptr},
    {"effort_padded_upper", R"({"reasoning_effort": "  HIGH \n"})", R"({"reasoning_effort": "high"})", nullptr},
    {"effort_number_7", R"({"reasoning_effort": "7"})", R"({"reasoning_effort": 7})", nullptr},
    {"effort_number_100", R"({"reasoning_effort": "100"})", R"({"reasoning_effort": 100})", nullptr},
    {"effort_number_101_refused", R"({"reasoning_effort": "101"})", nullptr, R"(unknown reasoning effort '101': use none, low, medium, high or max)"},
    {"effort_number_0_refused", R"({"reasoning_effort": "0"})", nullptr, R"(unknown reasoning effort '0': use none, low, medium, high or max)"},
    {"effort_bogus_refused", R"({"reasoning_effort": "bogus"})", nullptr, R"(unknown reasoning effort 'bogus': use none, low, medium, high or max)"},
    {"effort_empty", R"({"reasoning_effort": ""})", R"({})", nullptr},
    {"effort_null", R"({"reasoning_effort": null})", R"({})", nullptr},
    {"effort_false_falls_through", R"({"reasoning_effort": false})", R"({})", nullptr},
    {"effort_int_5_is_a_number", R"({"reasoning_effort": 5})", R"({"reasoning_effort": 5})", nullptr},
    {"effort_empty_list_falls_through", R"({"reasoning_effort": []})", R"({})", nullptr},
    {"effort_true_refused", R"({"reasoning_effort": true})", nullptr, R"(unknown reasoning effort True: use none, low, medium, high or max)"},
    {"responses_effort", R"({"reasoning": {"effort": "high"}})", R"({"reasoning_effort": "high"})", nullptr},
    {"responses_enabled_false", R"({"reasoning": {"enabled": false}})", R"({"enable_thinking": false})", nullptr},
    {"responses_both_off_wins", R"({"reasoning": {"effort": "low", "enabled": false}})", R"({"enable_thinking": false})", nullptr},
    {"responses_effort_overridden_by_top", R"({"reasoning": {"effort": "high"}, "reasoning_effort": "low"})", R"({"reasoning_effort": "low"})", nullptr},
    {"top_false_responses_effort", R"({"reasoning_effort": false, "reasoning": {"effort": "high"}})", R"({"reasoning_effort": "high"})", nullptr},
    {"enable_thinking_false", R"({"enable_thinking": false})", R"({"enable_thinking": false})", nullptr},
    {"enable_thinking_true", R"({"enable_thinking": true})", R"({})", nullptr},
    {"enable_thinking_false_effort_low", R"({"enable_thinking": false, "reasoning_effort": "low"})", R"({"enable_thinking": false})", nullptr},
    {"budget_0", R"({"reasoning_budget": 0})", R"({"enable_thinking": false})", nullptr},
    {"budget_neg", R"({"reasoning_budget": -1})", R"({"reasoning_effort": "max"})", nullptr},
    {"budget_2048", R"({"reasoning_budget": 2048})", R"({"reasoning_effort": "low"})", nullptr},
    {"budget_8192", R"({"reasoning_budget": 8192})", R"({"reasoning_effort": "medium"})", nullptr},
    {"budget_9000", R"({"reasoning_budget": 9000})", R"({"reasoning_effort": "high"})", nullptr},
    {"budget_float_int", R"({"reasoning_budget": 2048.0})", R"({"reasoning_effort": "low"})", nullptr},
    {"budget_float_frac", R"({"reasoning_budget": 10.5})", nullptr, R"(reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not 10.5)"},
    {"budget_true_refused", R"({"reasoning_budget": true})", nullptr, R"(reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not True)"},
    {"budget_string_refused", R"({"reasoning_budget": "5"})", nullptr, R"(reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not '5')"},
    {"budget_and_effort", R"({"reasoning_budget": 9000, "reasoning_effort": "low"})", R"({"reasoning_effort": "low"})", nullptr},
    {"ctk_effort", R"({"chat_template_kwargs": {"reasoning_effort": "low"}})", R"({"reasoning_effort": "low"})", nullptr},
    {"ctk_effort_overrides_top", R"({"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "low"}})", R"({"reasoning_effort": "low"})", nullptr},
    {"ctk_enable_false", R"({"chat_template_kwargs": {"enable_thinking": false}})", R"({"enable_thinking": false})", nullptr},
    {"ctk_thinking_false", R"({"chat_template_kwargs": {"thinking": false}})", R"({"enable_thinking": false})", nullptr},
    {"ctk_thinking_wins", R"({"chat_template_kwargs": {"thinking": true, "enable_thinking": false}})", R"({})", nullptr},
    {"ctk_thinking_true", R"({"chat_template_kwargs": {"thinking": true}})", R"({})", nullptr},
    {"ctk_effort_with_top_off", R"({"enable_thinking": false, "chat_template_kwargs": {"reasoning_effort": "high"}})", R"({"enable_thinking": false})", nullptr},
    {"ctk_preserve_true", R"({"chat_template_kwargs": {"preserve_reasoning": true}})", R"({"preserve_reasoning": true})", nullptr},
    {"ctk_preserve_false", R"({"chat_template_kwargs": {"preserve_reasoning": false}})", R"({"preserve_reasoning": false})", nullptr},
    {"ctk_preserve_string_refused", R"({"chat_template_kwargs": {"preserve_reasoning": "yes"}})", nullptr, R"(preserve_reasoning: expected true or false, not 'yes')"},
    {"ctk_preserve_null", R"({"chat_template_kwargs": {"preserve_reasoning": null}})", R"({})", nullptr},
    {"ctk_preserve_with_off", R"({"enable_thinking": false, "chat_template_kwargs": {"preserve_reasoning": true}})", R"({"enable_thinking": false, "preserve_reasoning": true})", nullptr},
    {"ctk_not_object_refused", R"({"chat_template_kwargs": "x"})", nullptr, R"(chat_template_kwargs must be an object)"},
    {"ctk_null", R"({"chat_template_kwargs": null})", R"({})", nullptr},
    {"ctk_effort_bogus_refused", R"({"chat_template_kwargs": {"reasoning_effort": "ultra"}})", nullptr, R"(unknown reasoning effort 'ultra': use none, low, medium, high or max)"},
};

} // namespace

int main() {
  for (const Case& c : kCases) {
    ++g_checks;
    nlohmann::json fields = nlohmann::json::parse(c.fields);
    nlohmann::json req = nlohmann::json::object();
    req["messages"] = nlohmann::json::parse(R"([{"role": "user", "content": "hi"}])");
    for (auto it = fields.begin(); it != fields.end(); ++it) req[it.key()] = it.value();
    nlohmann::json out;
    std::string err;
    bool ok = chat_kwargs::request(req, out, err);
    if (c.kwargs) {
      if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "%s: the port refused «%s»; the oracle gave %s\n", c.name, err.c_str(), c.kwargs);
      } else if (out != nlohmann::json::parse(c.kwargs)) {
        ++g_failures;
        std::fprintf(stderr, "%s: the port gave %s; the oracle %s\n", c.name, out.dump().c_str(), c.kwargs);
      }
    } else {
      if (ok) {
        ++g_failures;
        std::fprintf(stderr, "%s: the port gave %s; the oracle refused «%s»\n", c.name, out.dump().c_str(), c.refusal);
      } else if (err != c.refusal) {
        ++g_failures;
        std::fprintf(stderr, "%s: the port refused «%s»; the oracle refused «%s»\n", c.name, err.c_str(), c.refusal);
      }
    }
  }
  std::fprintf(stderr, "chat_kwargs: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
