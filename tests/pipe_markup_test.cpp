// tests/pipe_markup_test.cpp — разметка вызова инструмента в ответе пайпового
// движка (src/pipe_markup.h) против python-оракула: ожидания ниже напечатаны
// оракулом (serve/markup.py: dead_markup_tail, markup_names, tool_retry_note,
// ToolMarkupHold.push) — что ответ кончается «мёртвой» разметкой и почему,
// имена в открывашках, текст поправки для повтора и выход удержания по кускам.
#include "pipe_markup.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void eq_str(const char* what, const std::string& got, const std::string& want) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL %s:\n  получили: «%s»\n  у оракула: «%s»\n", what, got.c_str(), want.c_str());
  }
}

void eq_bool(const char* what, bool got, bool want) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL %s: получили %d, у оракула %d\n", what, (int)got, (int)want);
  }
}

void eq_size(const char* what, size_t got, size_t want) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL %s: получили %zu, у оракула %zu\n", what, got, want);
  }
}

// dead_markup_tail: текст → (начало хвоста, причина) или нет.
struct DeadCase {
  const char* text;
  bool dead;          // у оракула не None
  size_t start;
  const char* reason;
};

// Позиции — в байтах UTF-8 (оракул печатает в символах питона; для
// кириллицы байт вдвое больше: «Возьму инструмент.\n» — 18 символов,
// 35 байт). Смысл позиции тот же: где начинается мёртвый хвост.
const DeadCase kDead[] = {
    {"Возьму инструмент.\n<tool_call>\n<function=Bash.Bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>", true, 35, "unreadable"},
    {"Возьму.\n<tool_call>\n<function=Bash.Bash>\n</function>\n</tool_call>\nТекст после блока.", false, 0, ""},
    {"<tool_call>\n<function=Bash.Bash>\n<parameter=cmd>\nls", true, 0, "cut_off"},
    {"Пример:\n```python\n<tool_call>\n<function=read_file>\n</function>\n</tool_call>\n", true, 24, "fence"},
    {"<tool_call>\n<function=read_file>\n</function>\n</tool_call>", true, 0, "unreadable"},
    {"", false, 0, ""},
    {"Просто текст без разметки.", false, 0, ""},
    {"А\n<tool_call>\n<function=X>\n</function>\n</tool_call>\n\n<tool_call>\n<function=Y>\n</function>\n</tool_call>", true, 3, "unreadable"},
    {"Конец.   \n\n  ", false, 0, ""},
    {"<function=Bare.Bare>\n<parameter=a>\n1\n</parameter>\n</function>", true, 0, "unreadable"},
    {"Префикс <tool_call> не в начале строки", false, 0, ""},
    {"Открытый фенс до:\n```\n<tool_call>\n<function=Z>\n</function>\n</tool_call>", true, 36, "fence"},
};

// Имена в открывашках.
struct NamesCase {
  const char* text;
  const char* joined;  // через «,»; "" — пусто
};

const NamesCase kNames[] = {
    {"<function=Bash.Bash>", "Bash.Bash"},
    {"<function= a.b >\n<function=c>", "a.b, c"},
    {"<function=x<>y>", ""},
    {"нет", ""},
};

// Поправка для повтора — дословный текст оракула.
struct NoteCase {
  const char* reason;
  const char* names;     // через «,»; "" — пусто
  const char* declared;  // через «,»
  const char* what;      // часть текста с причиной (текст целиком длинный)
};

const NoteCase kNote[] = {
    {"rejected", "Bash.Bash", "read_file,Bash", "it names `Bash.Bash`, which is not one of the tools you can call. The tools you can call are: read_file, Bash."},
    {"fence", "", "read_file", "it was written inside a code fence that was never closed, so it was read as an example. The tools you can call are: read_file."},
    {"cut_off", "", "a,b", "it was cut off before its end. The tools you can call are: a, b."},
    {"unreadable", "", "a", "it is not in a form that can be read. The tools you can call are: a."},
};

std::vector<std::string> split_csv(const char* csv) {
  std::vector<std::string> out;
  std::string s = csv;
  size_t pos = 0;
  while (true) {
    const size_t comma = s.find(',', pos);
    if (comma == std::string::npos) {
      if (!s.substr(pos).empty()) out.push_back(s.substr(pos));
      break;
    }
    out.push_back(s.substr(pos, comma - pos));
    pos = comma + 1;
  }
  return out;
}

// Выход удержания по кускам: последовательность filter() и состояние после.
struct HoldCase {
  const char* label;
  bool armed;
  const char* pieces[4];  // по куску на filter(); nullptr — конец
  const char* emitted;    // всё, что ушло клиенту, склеено
  const char* held;       // удержанное после
};

const HoldCase kHold[] = {
    // Кусок за куском: удержание началось на «<tool», продолжилось, и ответ
    // пошёл дальше («Ещё текст») — всё удержанное ушло клиенту следом.
    {"release-continuation", true, {"Дай.\n", "<tool", "_call>\n<function=X.Bash>\n</function>\n</tool_call>\nЕщё текст\n", nullptr},
     "Дай.\n<tool_call>\n<function=X.Bash>\n</function>\n</tool_call>\nЕщё текст\n", ""},
    {"held-to-end", true, {"Дай.\n<tool_call>\n<function=X>\n</function>\n</tool_call>", nullptr, nullptr, nullptr},
     "Дай.\n", "<tool_call>\n<function=X>\n</function>\n</tool_call>"},
    {"mid-line", true, {"инлайн <tool_call> не держим", nullptr, nullptr, nullptr},
     "инлайн <tool_call> не держим", ""},
    {"inside-fence", true, {"```python\n", "<tool_call>\n", "</tool_call>\n", nullptr},
     "```python\n<tool_call>\n</tool_call>\n", ""},
    {"fence-then-hold", true, {"```\n", "<tool_call>\nx\n</tool_call>\n```", "\n<tool_call>\n<function=Y>\n</function>\n</tool_call>", nullptr},
     "```\n<tool_call>\nx\n</tool_call>\n```\n", "<tool_call>\n<function=Y>\n</function>\n</tool_call>"},
    {"two-phases", true, {"пример:\n<tool_call>\n<function=Q>\n</function>\n</tool_call>\nдальше\n", nullptr, nullptr, nullptr},
     "пример:\n<tool_call>\n<function=Q>\n</function>\n</tool_call>\nдальше\n", ""},
    {"disarmed", false, {"<tool_call>\n<function=X>\n</function>\n</tool_call>", nullptr, nullptr, nullptr},
     "<tool_call>\n<function=X>\n</function>\n</tool_call>", ""},
};

}  // namespace

int main() {
  for (const DeadCase& c : kDead) {
    size_t at = 0;
    std::string why;
    const bool dead = pipe_markup::dead_markup_tail(c.text, &at, &why);
    eq_bool((std::string("dead/") + c.text).substr(0, 40).c_str(), dead, c.dead);
    if (dead && c.dead) {
      eq_size("dead-start", at, c.start);
      eq_str("dead-reason", why, c.reason);
    }
  }
  for (const NamesCase& c : kNames) {
    std::string joined;
    for (const auto& n : pipe_markup::markup_names(c.text)) {
      if (!joined.empty()) joined += ", ";
      joined += n;
    }
    eq_str((std::string("names/") + c.text).substr(0, 40).c_str(), joined, c.joined);
  }
  for (const NoteCase& c : kNote) {
    const std::string note = pipe_markup::retry_note(c.reason, split_csv(c.names), split_csv(c.declared));
    const std::string what = std::string("[Anorthite server] Your last reply ended with a tool call that was not run: ") + c.what;
    eq_bool((std::string("note-prefix/") + c.reason).c_str(),
            note.rfind(what, 0) == 0, true);
    const std::string tail = " Write the call again, on a line of its own and outside any code fence, in this form:\n"
                             "<tool_call>\n<function=TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n</function>\n</tool_call>\n"
                             "or answer in plain text if no tool is needed.";
    eq_size((std::string("note-len/") + c.reason).c_str(), note.size(), what.size() + tail.size());
    eq_bool((std::string("note-tail/") + c.reason).c_str(),
            note.size() >= tail.size() && note.compare(note.size() - tail.size(), tail.size(), tail) == 0, true);
  }
  // дословный текст оракула целиком — один случай под контроль
  eq_str("note-verbatim",
         pipe_markup::retry_note("rejected", {"Bash.Bash"}, {"read_file", "Bash"}),
         "[Anorthite server] Your last reply ended with a tool call that was not run: "
         "it names `Bash.Bash`, which is not one of the tools you can call. "
         "The tools you can call are: read_file, Bash. "
         "Write the call again, on a line of its own and outside any code fence, in this form:\n"
         "<tool_call>\n<function=TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n</function>\n</tool_call>\n"
         "or answer in plain text if no tool is needed.");

  for (const HoldCase& c : kHold) {
    pipe_markup::Hold h(c.armed);
    std::string emitted;
    for (int i = 0; i < 4 && c.pieces[i]; ++i) emitted += h.filter(c.pieces[i]);
    eq_str((std::string("hold-emitted/") + c.label).c_str(), emitted, c.emitted);
    eq_str((std::string("hold-held/") + c.label).c_str(), h.held(), c.held);
  }

  // split: у оракула тот же случай — held кончается разметкой с первого
  // символа (проза ушла в passthrough ещё в filter), split(0) не отдаёт
  // ничего, хвост остаётся удержанным
  {
    pipe_markup::Hold h(true);
    h.filter("Проза.\n<tool_call>\n<function=Bash.Bash>\n</function>\n</tool_call>");
    size_t at = 0;
    std::string why;
    eq_bool("split/dead", pipe_markup::dead_markup_tail(h.held(), &at, &why), true);
    eq_size("split/at", at, 0);
    eq_str("split/prose", h.split(at), "");
    eq_str("split/held-after", h.held(), "<tool_call>\n<function=Bash.Bash>\n</function>\n</tool_call>");
  }
  // split с прозой внутри удержанного: prose до хвоста уходит, хвост держится
  {
    pipe_markup::Hold h(true);
    h.filter("<tool_call>\n<function=A>\n</function>\n</tool_call>\nмежду ними\n<tool_call>\n<function=B>\n</function>\n</tool_call>");
    size_t at = 0;
    std::string why;
    eq_bool("split2/dead", pipe_markup::dead_markup_tail(h.held(), &at, &why), true);
    eq_str("split2/reason", why, "unreadable");
    const std::string prose = h.split(at);
    eq_bool("split2/prose-ends-before-dead", prose.find("<tool_call>\n<function=B>") == std::string::npos, true);
    eq_bool("split2/prose-has-first", prose.find("<function=A>") != std::string::npos, true);
    eq_str("split2/held-after", h.held(), "<tool_call>\n<function=B>\n</function>\n</tool_call>");
  }
  // base/passed: удержание началось на позиции прошедшего текста
  {
    pipe_markup::Hold h(true);
    h.filter("Дай.\n");
    h.filter("<tool_call>\n<function=X>\n</function>\n</tool_call>");
    eq_size("base", h.base(), 8);  // «Дай.\n» — 8 байт UTF-8
    eq_size("passed", h.passed(), 8);
    const size_t held_len = h.held().size();
    h.release();
    eq_size("passed-released", h.passed(), 8 + held_len);
    eq_str("held-released", h.held(), "");
  }

  std::printf("pipe_markup: %d проверок, %d расхождений с оракулом\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
