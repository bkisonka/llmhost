// src/pipe_markup.h — разметка вызова инструмента в ответе пайпового движка:
// удержание и повтор с поправкой, правила python-оракула дословно
// (serve/markup.py; константы — serve/tool_calls.py).
//
//   Ответ может кончиться разметкой `<tool_call>`/`<function=…>`, которую
//   парсер прочёл как текст: имя — не инструмент, блок оборван, блок внутри
//   незакрытого фенса. Клиент получил бы разметку там, где ждал вызов, и
//   агентский цикл на этом месте остановился. Текст от открывающей разметки
//   в начале строки держится до конца ответа; ответ, кончившийся такой
//   разметкой, пишется заново один раз — вместо неё поправка пользователем
//   ходом (tool_retry_note) и повторная попытка в том же запросе.
//
// Отказов и журнала здесь нет: решение о повторе принимает драйвер запроса
// (proxy.cpp), у него и контекст разговора. Юнит — tests/pipe_markup_test.cpp,
// ожидания в нём напечатаны самим оракулом.
#pragma once

#include <cstring>
#include <string>
#include <vector>

namespace pipe_markup {

inline constexpr const char* kCallStart = "<tool_call>";
inline constexpr const char* kCallEnd = "</tool_call>";
inline constexpr const char* kFuncStart = "<function=";
inline constexpr const char* kFuncEnd = "</function>";
// Сколько символов держать в памяти стыка кусков для поиска закрывашки.
inline constexpr size_t kCloseTail = 11;  // len("</tool_call>") - 1
// Токены, которые повтору нужны сверх поправки (оракул: TOOL_RETRY_MIN_ROOM).
inline constexpr long long kRetryMinRoom = 64;

// python str.isspace для хвоста/краёв; разметка ASCII, пробелы тоже.
inline bool py_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// python _line_start(text, at): разметка стоит в начале строки (до неё на
// строке — только пробелы и табы).
inline bool line_start(const std::string& text, size_t at) {
  if (at > text.size()) at = text.size();
  if (at == 0) return true;
  const char prev = text[at - 1];
  if (prev == '\n') return true;
  if (prev != ' ' && prev != '\t') return false;
  const size_t nl = text.rfind('\n', at == 0 ? 0 : at - 1);
  const size_t start = nl == std::string::npos ? 0 : nl + 1;
  if (text[start] != ' ' && text[start] != '\t') return false;
  for (size_t i = start; i < at; ++i)
    if (text[i] != ' ' && text[i] != '\t') return false;
  return true;
}

// python _last_line_start(s, needle, start, end): самый правый needle в
// [start, end) на начале строки (-1 — нет).
inline long last_line_start(const std::string& s, const char* needle, size_t from, size_t to) {
  if (to > s.size()) to = s.size();
  const size_t n = std::strlen(needle);
  if (n == 0 || to < n) return -1;
  size_t hint = to - n;  // самый правый допустимый старт вхождения
  while (true) {
    const size_t at = s.rfind(needle, hint);
    if (at == std::string::npos || at < from) return -1;
    if (line_start(s, at)) return (long)at;
    if (at == 0) return -1;
    hint = at - 1;
  }
}

// python markup_names: имена инструментов в открывашках <function=ИМЯ>.
inline std::vector<std::string> markup_names(const std::string& text) {
  std::vector<std::string> out;
  const size_t n = std::strlen(kFuncStart);
  size_t pos = 0;
  while ((pos = text.find(kFuncStart, pos)) != std::string::npos) {
    const size_t gt = text.find('>', pos + n);
    if (gt != std::string::npos) {
      // [^<>\n]+?: без <, > и перевода строки
      const std::string name = text.substr(pos + n, gt - pos - n);
      if (!name.empty() && name.find_first_of("<>\n") == std::string::npos) {
        // .strip() питона — пробельные с обоих концов
        size_t a = name.find_first_not_of(" \t\r\n\v\f");
        size_t b = name.find_last_not_of(" \t\r\n\v\f");
        if (a != std::string::npos) out.push_back(name.substr(a, b - a + 1));
      }
    }
    pos += n;
  }
  return out;
}

// s[from:to] кончается на lit.
inline bool range_ends_with(const std::string& s, size_t from, size_t to, const char* lit) {
  const size_t n = std::strlen(lit);
  return to >= from + n && to <= s.size() && s.compare(to - n, n, lit) == 0;
}

inline bool ends_with_at(const std::string& s, size_t end, const char* lit) {
  return range_ends_with(s, 0, end, lit);
}

// Число непересекающихся вхождений lit в s[:to] (python s.count(lit, 0, to)).
inline size_t count_between(const std::string& s, const char* lit, size_t to) {
  size_t count = 0, pos = 0;
  const size_t n = std::strlen(lit);
  while (true) {
    const size_t at = s.find(lit, pos);
    if (at == std::string::npos || at + n > to) break;
    ++count;
    pos = at + n;
  }
  return count;
}

// python dead_markup_tail: ответ кончается разметкой вызова, которая не
// стала вызовом — (где начинается хвост, почему) или false. Блок открывается
// <tool_call> (или «голым» <function=) в начале строки; причина — "cut_off"
// (закрывашки нет), "unreadable" (закрылся, но вызовом не прочитался) или
// "fence" (ответ оставил незакрытым фенс вокруг блока). Текст после
// закрывашки значит, что ответ пошёл дальше: это не конец ответа.
inline bool dead_markup_tail(const std::string& text, size_t* start_out, std::string* reason_out) {
  size_t end = text.size();
  while (end > 0 && py_space(text[end - 1])) --end;
  size_t start = end;
  std::string reason;
  bool have = false;
  while (true) {
    if (have && !ends_with_at(text, end, kCallEnd) && !ends_with_at(text, end, kFuncEnd)) break;
    const long iw = last_line_start(text, kCallStart, 0, end);
    const long ib = last_line_start(text, kFuncStart, iw < 0 ? 0 : (size_t)iw + 1, end);
    // python s.find(CALL_END, iw, ib): закрывашка tool_call между iw и ib?
    bool bare = false;
    if (ib >= 0) {
      if (iw < 0) bare = true;
      else {
        const size_t kcc = text.find(kCallEnd, (size_t)iw);
        bare = kcc != std::string::npos && kcc < (size_t)ib;
      }
    }
    const long i = bare ? ib : iw;
    if (i < 0) break;
    const char* closer = bare ? kFuncEnd : kCallEnd;
    const size_t cn = std::strlen(closer);
    size_t k = text.find(closer, (size_t)i);
    if (k != std::string::npos && k >= end) k = std::string::npos;  // вне s[:end] — как «не найдено»
    if (k != std::string::npos && k + cn < end) break;  // блок закрылся и текст после: не конец ответа
    const bool closed = k != std::string::npos;
    if (!have) {
      // оракул: "unreadable", если закрылся или s[i:end] кончается
      // закрывашкой функции; иначе "cut_off"
      reason = (closed || range_ends_with(text, (size_t)i, end, kFuncEnd)) ? "unreadable" : "cut_off";
      have = true;
    } else if (!closed) {
      break;  // незакрытый блок перед последним: хвост начинается после него
    }
    start = (size_t)i;
    end = (size_t)i;
    while (end > 0 && py_space(text[end - 1])) --end;
  }
  if (!have) return false;
  if (count_between(text, "```", start) % 2) {
    *reason_out = "fence";
  } else {
    *reason_out = reason;
  }
  *start_out = start;
  return true;
}

// python tool_retry_note: пользователь ход для одного повтора — почему вызов
// не исполнен, какие инструменты есть, и форма записи.
inline std::string retry_note(const std::string& reason, const std::vector<std::string>& names,
                              const std::vector<std::string>& declared) {
  std::string what;
  if (reason == "rejected") {
    std::string joined;
    for (size_t i = 0; i < names.size(); ++i) {
      if (i) joined += ", ";
      joined += "`" + names[i] + "`";
    }
    what = "it names " + joined + ", which is not one of the tools you can call";
  } else if (reason == "fence") {
    what = "it was written inside a code fence that was never closed, so it was read as an example";
  } else if (reason == "cut_off") {
    what = "it was cut off before its end";
  } else {
    what = "it is not in a form that can be read";
  }
  std::string listed;
  for (size_t i = 0; i < declared.size() && i < 40; ++i) {
    if (i) listed += ", ";
    listed += declared[i];
  }
  if (declared.size() > 40) listed += " and " + std::to_string(declared.size() - 40) + " more";
  const std::string example = std::string(kCallStart) + "\n" + kFuncStart + "TOOL_NAME>\n" +
                              "<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n" + kFuncEnd +
                              "\n" + kCallEnd + "\n";
  return "[Anorthite server] Your last reply ended with a tool call that was not run: " + what +
         ". The tools you can call are: " + listed +
         ". Write the call again, on a line of its own and outside any code fence, in this form:\n" +
         example + "or answer in plain text if no tool is needed.";
}

// python ToolMarkupHold: текст от открывашки в начале строки держится, пока
// ответ не покажет, вызовом ли он стал; разряженный — не держит ничего.
class Hold {
 public:
  explicit Hold(bool armed) : armed_(armed) {}

  bool armed() const { return armed_; }
  void disarm() { armed_ = false; }
  void set_calls() { calls_ = true; }
  bool calls() const { return calls_; }
  bool holding() const { return !held_.empty(); }
  const std::string& held() const { return held_; }
  // Символов контента ушло клиенту (мимо удержания).
  size_t passed() const { return passed_; }
  // Абсолютная позиция held_[0] в полном тексте контента запроса.
  size_t base() const { return passed_; }

  // Сброс состояния между попытками запроса (движок умер — попытка заново).
  void reset() {
    held_.clear();
    closed_ = false;
    // armed_, calls_ и счётчики отправленного остаются: попытка та же
    // (calls_: настоящий вызов уже приехал — повтор с поправкой не нужен)
  }

  // python push для одного content-события: вернуть то, что уходит клиенту.
  std::string filter(const std::string& piece) {
    std::string out;
    std::string held_piece;  // кусок, ушедший в удержание: «пошёл ли ответ
                             // дальше» оракул проверяет по нему
    if (held_.empty()) {
      const long at = armed_ && !piece.empty() ? opener_in(piece) : -1;
      if (at < 0) {
        out = piece;
      } else {
        if (at > 0) out = piece.substr(0, (size_t)at);
        held_piece = piece.substr((size_t)at);
        held_ = held_piece;
      }
    } else {
      held_ += piece;
      held_piece = piece;
    }
    sent(out);
    if (!held_.empty()) {
      // python: закрытость ищется, пока закрывашка не приехала
      if (!closed_) closed_ = held_.find(kCallEnd) != std::string::npos ||
                              held_.find(kFuncEnd) != std::string::npos;
      bool piece_has_visible = false;
      for (char c : held_piece)
        if (!py_space(c)) { piece_has_visible = true; break; }
      if (closed_ && piece_has_visible && !held_ends_dead()) out += release();
    }
    return out;
  }

  // python split(at): отдать удержанное до at (проза перед мёртвым хвостом),
  // остальное оставить удержанным.
  std::string split(size_t at) {
    if (at > held_.size()) at = held_.size();
    std::string out = held_.substr(0, at);
    held_ = held_.substr(at);
    closed_ = held_.find(kCallEnd) != std::string::npos || held_.find(kFuncEnd) != std::string::npos;
    sent(out);
    return out;
  }

  // python release: всё удержанное — клиенту.
  std::string release() {
    std::string out;
    out.swap(held_);
    closed_ = false;
    sent(out);
    return out;
  }

  // python drop: удержанное выброшено — конец ответа пишется заново.
  void drop() {
    held_.clear();
    closed_ = false;
  }

 private:
  // Учёт отправленного: хвост для стыка строк, счётчик фенсов, счётчик
  // прошедших символов.
  void sent(const std::string& text) {
    if (text.empty()) return;
    passed_ += text.size();
    fences_ += count_between(text, "```", text.size());
    const std::string both = sent_tail_ + text;
    sent_tail_ = both.size() > 16 ? both.substr(both.size() - 16) : both;
  }

  // python _opener: открывашка в начале строки и вне незакрытого фенса.
  long opener_in(const std::string& text) const {
    if (text.find('<') == std::string::npos) return -1;
    size_t pos = 0;
    while (true) {
      const size_t a1 = text.find(kCallStart, pos);
      const size_t a2 = text.find(kFuncStart, pos);
      size_t at;
      if (a1 == std::string::npos && a2 == std::string::npos) return -1;
      if (a1 == std::string::npos) at = a2;
      else if (a2 == std::string::npos) at = a1;
      else at = a1 < a2 ? a1 : a2;
      const std::string seen = at ? sent_tail_ + text.substr(0, at) : sent_tail_;
      if (line_start(seen, seen.size()) && (fences_ + count_between(text, "```", at)) % 2 == 0)
        return (long)at;
      pos = at + 1;
    }
  }

  // python: держится и кончается разметкой, которая не вызов.
  bool held_ends_dead() const {
    size_t at;
    std::string why;
    return dead_markup_tail(held_, &at, &why);
  }

  bool armed_;
  bool calls_ = false;
  bool closed_ = false;
  std::string held_;
  std::string sent_tail_;
  size_t fences_ = 0;
  size_t passed_ = 0;
};

}  // namespace pipe_markup
