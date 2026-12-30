// pipe_stop_test — порт stop-механики оракула (pipe_stop.h) против ожиданий,
// напечатанных самим оракулом (serve/util/text.py: stop_strings, StopMatcher;
// прогон — из дерева basalt-fork, случаи в комментариях у каждого блока).
#include "pipe_stop.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using nlohmann::json;
  using pipe_stop::Matcher;
  std::string err;

  // --- checked: правило и тексты отказов оракула ---------------------------
  {
    const json ok_cases[] = {
        json::object(),                        // {} -> []
        json{{"stop", nullptr}},               // null — как отсутствие
        json{{"stop", "END"}},
        json{{"stop", json::array({"a", "b", "c", "d"})}},
    };
    for (const auto& j : ok_cases) {
      err.clear();
      assert(pipe_stop::checked(j, err) && err.empty());
    }
    // {'stop': 5} -> ERR: stop must be a string or a list of strings
    err.clear();
    assert(!pipe_stop::checked(json{{"stop", 5}}, err));
    assert(err == "stop must be a string or a list of strings");
    // {'stop': ['a', 5]} -> тот же текст
    err.clear();
    assert(!pipe_stop::checked(json{{"stop", json::array({"a", 5})}}, err));
    assert(err == "stop must be a string or a list of strings");
    // 5 строк -> ERR: stop takes at most 4 strings
    err.clear();
    assert((!pipe_stop::checked(
         json{{"stop", json::array({"a", "b", "c", "d", "e"})}}, err)));
    assert(err == "stop takes at most 4 strings");
  }

  // --- extract: строка — одна; пустые отброшены; порядок запроса ------------
  {
    assert((pipe_stop::extract(json{{"stop", "END"}}) ==
            std::vector<std::string>{"END"}));
    assert((pipe_stop::extract(json{{"stop", json::array({"a", "", "b"})}}) ==
            std::vector<std::string>{"a", "b"}));
    assert(pipe_stop::extract(json::object()).empty());
    assert((pipe_stop::extract(json{{"stop", nullptr}}).empty()));
  }

  // --- Matcher: ожидания оракула -------------------------------------------
  // case0: ['END'] chunks ['hello END wo'] -> push ['hello ', ''] hit END
  {
    Matcher m({"END"});
    assert(m.push("hello END wo") == "hello ");
    assert(m.hit() && m.hit_text() == "END");
    assert(m.push("что угодно").empty()); // после попадания — ничего
    assert(m.flush().empty());            // hit: придержанного нет
  }
  // case1: ['END'] chunks ['hello EN', 'D world'] — строка через куски
  {
    Matcher m({"END"});
    assert(m.push("hello EN") == "hello "); // «EN» придержано — может начаться
    assert(m.push("D world").empty());      // совпадение в начале буфера
    assert(m.hit() && m.hit_text() == "END");
    assert(m.flush().empty());
  }
  // case2: ['END'] chunks ['abc', 'def'] — совпадения нет, всё уходит
  {
    Matcher m({"END"});
    assert(m.push("abc") == "abc");
    assert(m.push("def") == "def");
    assert(!m.hit());
    assert(m.flush().empty());
  }
  // case3: ['ab','abc'] chunks ['xyza','bcq'] — при равной позиции первая
  // в порядке запроса («ab» бьёт «abc»)
  {
    Matcher m({"ab", "abc"});
    assert(m.push("xyza") == "xyz"); // «a» придержано — префикс обеих
    assert(m.push("bcq").empty());
    assert(m.hit() && m.hit_text() == "ab");
  }
  // case4: ['b','ab'] chunks ['xab'] — левая позиция решает раньше порядка
  {
    Matcher m({"b", "ab"});
    assert(m.push("xab") == "x");
    assert(m.hit() && m.hit_text() == "b");
  }
  // case5: ['END'] chunks ['The EN'] — придержанное не стало стоп-строкой:
  // flush возвращает «EN», hit нет
  {
    Matcher m({"END"});
    assert(m.push("The EN") == "The ");
    assert(!m.hit());
    assert(m.flush() == "EN");
  }
  // case6/7: UTF-8 — байтовое сравнение и через куски
  {
    Matcher m({"стоп"});
    assert(m.push("Раз, два, стоп и дальше") == "Раз, два, ");
    assert(m.hit() && m.hit_text() == "стоп");
  }
  {
    Matcher m({"стоп"});
    assert(m.push("Раз, два, ст") == "Раз, два, ");
    assert(m.push("оп!") == "");
    assert(m.hit() && m.hit_text() == "стоп");
  }

  std::cout << "pipe_stop_test: ok\n";
  return 0;
}
