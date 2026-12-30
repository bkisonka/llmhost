// tests/pipe_sampling_test.cpp — параметры сэмплинга пайпового запроса
// (src/pipe_sampling.h) против python-оракула: ожидания ниже напечатаны
// оракулом — тело запроса, текст отказа checked_sampling (nullptr — значения
// верны), текст отказа checked_n и хвост строки запроса sampling_keys (nullptr —
// отказ; строка оракула с ведущим пробелом перед каждым ключом).
#include "pipe_sampling.h"

#include <cstdio>
#include <string>

namespace {

int g_failures = 0;
int g_checks = 0;

struct Case {
  const char* name;
  const char* fields;   // поля запроса (JSON)
  const char* refusal;  // текст отказа checked_sampling — или nullptr
  const char* n_refusal; // текст отказа checked_n — или nullptr
  const char* keys;     // хвост строки оракула — или nullptr (отказ)
};

const Case kCases[] = {
    {"nothing", R"({})", nullptr, nullptr, R"()"},
    {"temperature_07", R"({"temperature": 0.7})", nullptr, nullptr, R"( temperature=0.7)"},
    {"temperature_0_greedy", R"({"temperature": 0})", nullptr, nullptr, R"()"},
    {"temperature_0_0", R"({"temperature": 0.0})", nullptr, nullptr, R"()"},
    {"temperature_neg", R"({"temperature": -0.1})", R"(temperature: expected a number >= 0 (0 = greedy), not -0.1)", nullptr, nullptr},
    {"temperature_string", R"({"temperature": "0.7"})", R"(temperature: expected a number >= 0 (0 = greedy), not '0.7')", nullptr, nullptr},
    {"temperature_true", R"({"temperature": true})", R"(temperature: expected a number >= 0 (0 = greedy), not True)", nullptr, nullptr},
    {"temperature_null", R"({"temperature": null})", nullptr, nullptr, R"()"},
    {"top_p_09", R"({"top_p": 0.9})", nullptr, nullptr, R"( top_p=0.9)"},
    {"top_p_1", R"({"top_p": 1})", nullptr, nullptr, R"( top_p=1.0)"},
    {"top_p_0", R"({"top_p": 0})", R"(top_p: expected 0 < top_p <= 1, not 0)", nullptr, nullptr},
    {"top_p_gt1", R"({"top_p": 1.5})", R"(top_p: expected 0 < top_p <= 1, not 1.5)", nullptr, nullptr},
    {"min_p_005", R"({"min_p": 0.05})", nullptr, nullptr, R"( min_p=0.05)"},
    {"min_p_0", R"({"min_p": 0})", nullptr, nullptr, R"( min_p=0.0)"},
    {"min_p_neg", R"({"min_p": -0.1})", R"(min_p: expected 0 <= min_p <= 1, not -0.1)", nullptr, nullptr},
    {"top_k_40", R"({"top_k": 40})", nullptr, nullptr, R"( top_k=40)"},
    {"top_k_40_0", R"({"top_k": 40.0})", nullptr, nullptr, R"( top_k=40)"},
    {"top_k_0", R"({"top_k": 0})", nullptr, nullptr, R"( top_k=0)"},
    {"top_k_neg1", R"({"top_k": -1})", nullptr, nullptr, R"( top_k=-1)"},
    {"top_k_neg2", R"({"top_k": -2})", R"(top_k: expected an integer >= -1 (0 or -1 = off: every token), not -2)", nullptr, nullptr},
    {"top_k_frac", R"({"top_k": 39.5})", R"(top_k: expected an integer >= -1 (0 or -1 = off: every token), not 39.5)", nullptr, nullptr},
    {"top_k_string", R"({"top_k": "40"})", R"(top_k: expected an integer >= -1 (0 or -1 = off: every token), not '40')", nullptr, nullptr},
    {"presence_05", R"({"presence_penalty": 0.5})", nullptr, nullptr, R"( penalty_present=0.5 penalty_last_n=64)"},
    {"presence_int_1", R"({"presence_penalty": 1})", nullptr, nullptr, R"( penalty_present=1.0 penalty_last_n=64)"},
    {"presence_neg", R"({"presence_penalty": -0.3})", nullptr, nullptr, R"( penalty_present=-0.3 penalty_last_n=64)"},
    {"presence_0_off", R"({"presence_penalty": 0})", nullptr, nullptr, R"()"},
    {"presence_string", R"({"presence_penalty": "x"})", R"(presence_penalty: expected a number, not 'x')", nullptr, nullptr},
    {"frequency_02", R"({"frequency_penalty": 0.2})", nullptr, nullptr, R"( penalty_freq=0.2 penalty_last_n=64)"},
    {"frequency_neg_05", R"({"frequency_penalty": -0.5})", nullptr, nullptr, R"( penalty_freq=-0.5 penalty_last_n=64)"},
    {"frequency_null", R"({"frequency_penalty": null})", nullptr, nullptr, R"()"},
    {"repeat_11", R"({"repetition_penalty": 1.1})", nullptr, nullptr, R"( penalty_repeat=1.1 penalty_last_n=64)"},
    {"repeat_1_off", R"({"repetition_penalty": 1})", nullptr, nullptr, R"()"},
    {"repeat_0", R"({"repetition_penalty": 0})", R"(repetition_penalty: expected a number > 0 (1 = off), not 0)", nullptr, nullptr},
    {"repeat_neg", R"({"repetition_penalty": -1.5})", R"(repetition_penalty: expected a number > 0 (1 = off), not -1.5)", nullptr, nullptr},
    {"repeat_window_128", R"({"repetition_penalty": 1.1, "penalty_last_n": 128})", nullptr, nullptr, R"( penalty_repeat=1.1 penalty_last_n=128)"},
    {"repeat_window_128_0", R"({"repetition_penalty": 1.1, "penalty_last_n": 128.0})", nullptr, nullptr, R"( penalty_repeat=1.1 penalty_last_n=128)"},
    {"window_without_penalty", R"({"penalty_last_n": 128})", nullptr, nullptr, R"()"},
    {"window_4096", R"({"presence_penalty": 0.1, "penalty_last_n": 4096})", nullptr, nullptr, R"( penalty_present=0.1 penalty_last_n=4096)"},
    {"window_4097", R"({"presence_penalty": 0.1, "penalty_last_n": 4097})", R"(penalty_last_n: expected an integer 0..4096 (the engine's penalty window), not 4097)", nullptr, nullptr},
    {"window_neg", R"({"presence_penalty": 0.1, "penalty_last_n": -1})", R"(penalty_last_n: expected an integer 0..4096 (the engine's penalty window), not -1)", nullptr, nullptr},
    {"window_frac", R"({"presence_penalty": 0.1, "penalty_last_n": 12.5})", R"(penalty_last_n: expected an integer 0..4096 (the engine's penalty window), not 12.5)", nullptr, nullptr},
    {"window_null", R"({"frequency_penalty": 0.3, "penalty_last_n": null})", nullptr, nullptr, R"( penalty_freq=0.3 penalty_last_n=64)"},
    {"all_three", R"({"presence_penalty": 0.1, "frequency_penalty": 0.2, "repetition_penalty": 1.05, "penalty_last_n": 256})", nullptr, nullptr, R"( penalty_repeat=1.05 penalty_freq=0.2 penalty_present=0.1 penalty_last_n=256)"},
    {"all_neutral", R"({"presence_penalty": 0, "frequency_penalty": 0.0, "repetition_penalty": 1.0})", nullptr, nullptr, R"()"},
    {"seed_42", R"({"seed": 42})", nullptr, nullptr, R"( seed=42)"},
    {"seed_42_0", R"({"seed": 42.0})", nullptr, nullptr, R"( seed=42)"},
    {"seed_frac", R"({"seed": 4.2})", R"(seed: expected an integer, not 4.2)", nullptr, nullptr},
    {"seed_neg", R"({"seed": -7})", nullptr, nullptr, R"( seed=-7)"},
    {"seed_big", R"({"seed": 18446744073709551615})", nullptr, nullptr, R"( seed=18446744073709551615)"},
    {"seed_huge", R"({"seed": 1e+300})", R"(seed: expected an integer, not 1e+300)", nullptr, nullptr},
    {"seed_string", R"({"seed": "42"})", R"(seed: expected an integer, not '42')", nullptr, nullptr},
    {"sampling_all", R"({"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "seed": 7})", nullptr, nullptr, R"( temperature=0.8 top_p=0.95 top_k=40 min_p=0.05 seed=7)"},
    {"floats_repr", R"({"temperature": 0.1, "top_p": 0.30000000000000004, "min_p": 1e-05})", nullptr, nullptr, R"( temperature=0.1 top_p=0.30000000000000004 min_p=1e-05)"},
    {"floats_repr_2", R"({"temperature": 1e-07, "top_p": 2.5e-07, "min_p": 1.5e-08})", nullptr, nullptr, R"( temperature=1e-07 top_p=2.5e-07 min_p=1.5e-08)"},
    {"floats_repr_3", R"({"presence_penalty": 0.85, "frequency_penalty": 123456789.123, "repetition_penalty": 1.0000000000000002})", nullptr, nullptr, R"( penalty_repeat=1.0000000000000002 penalty_freq=123456789.123 penalty_present=0.85 penalty_last_n=64)"},
    {"floats_repr_4", R"({"temperature": 1e+16, "min_p": 0.5})", nullptr, nullptr, R"( temperature=1e+16 min_p=0.5)"},
    {"first_bad_top_p_before_n", R"({"top_p": 1.5, "n": 3})", R"(top_p: expected 0 < top_p <= 1, not 1.5)", R"(n: only 1 choice per request, not 3)", nullptr},
    {"first_bad_order_1", R"({"temperature": -1, "top_p": 2})", R"(temperature: expected a number >= 0 (0 = greedy), not -1)", nullptr, nullptr},
    {"first_bad_order_2", R"({"top_p": 2, "top_k": -5})", R"(top_p: expected 0 < top_p <= 1, not 2)", nullptr, nullptr},
    {"first_bad_order_3", R"({"top_k": -5, "presence_penalty": "x"})", R"(top_k: expected an integer >= -1 (0 or -1 = off: every token), not -5)", nullptr, nullptr},
    {"first_bad_order_4", R"({"presence_penalty": "x", "repetition_penalty": 0})", R"(presence_penalty: expected a number, not 'x')", nullptr, nullptr},
    {"first_bad_order_5", R"({"repetition_penalty": 0, "penalty_last_n": 9999})", R"(repetition_penalty: expected a number > 0 (1 = off), not 0)", nullptr, nullptr},
    {"first_bad_order_6", R"({"penalty_last_n": 9999, "seed": 1.5})", R"(penalty_last_n: expected an integer 0..4096 (the engine's penalty window), not 9999)", nullptr, nullptr},
    {"n_1", R"({"n": 1})", nullptr, nullptr, R"()"},
    {"n_1_0", R"({"n": 1.0})", nullptr, R"(n: only 1 choice per request, not 1.0)", R"()"},
    {"n_2", R"({"n": 2})", nullptr, R"(n: only 1 choice per request, not 2)", R"()"},
    {"n_0", R"({"n": 0})", nullptr, R"(n: only 1 choice per request, not 0)", R"()"},
    {"n_neg", R"({"n": -1})", nullptr, R"(n: only 1 choice per request, not -1)", R"()"},
    {"n_true", R"({"n": true})", nullptr, R"(n: only 1 choice per request, not True)", R"()"},
    {"n_string", R"({"n": "1"})", nullptr, R"(n: only 1 choice per request, not '1')", R"()"},
    {"n_null", R"({"n": null})", nullptr, nullptr, R"()"},
    {"n_1_with_sampling", R"({"n": 1, "temperature": 0.7})", nullptr, nullptr, R"( temperature=0.7)"},
};

bool same(const char* want, const std::string& got) {
  return (want == nullptr) == got.empty() && (want == nullptr || want == got);
}

} // namespace

int main() {
  for (const Case& c : kCases) {
    nlohmann::json j = nlohmann::json::parse(c.fields);
    std::string err, nerr;
    const bool ok = pipe_sampling::checked(j, err);
    ++g_checks;
    if (ok != (c.refusal == nullptr) || !same(c.refusal, err)) {
      ++g_failures;
      std::printf("FAIL %s: checked — «%s», у оракула «%s»\n", c.name, err.c_str(),
                  c.refusal ? c.refusal : "");
    }
    const bool nok = pipe_sampling::checked_n(j, nerr);
    ++g_checks;
    if (nok != (c.n_refusal == nullptr) || !same(c.n_refusal, nerr)) {
      ++g_failures;
      std::printf("FAIL %s: checked_n — «%s», у оракула «%s»\n", c.name, nerr.c_str(),
                  c.n_refusal ? c.n_refusal : "");
    }
    std::string keys;
    for (const auto& [k, v] : pipe_sampling::keys(j)) keys += " " + k + "=" + v;
    ++g_checks;
    // При отказе оракула хвост не определён — сверяется только при верных значениях
    if (c.keys != nullptr && keys != std::string(c.keys)) {
      ++g_failures;
      std::printf("FAIL %s: keys — «%s», у оракула «%s»\n", c.name, keys.c_str(), c.keys);
    }
  }
  std::printf("pipe_sampling: %d проверок, %d расхождений с оракулом\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
