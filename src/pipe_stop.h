// src/pipe_stop.h — stop-строки запроса и порезка потока: правила python-оракула
// дословно (serve/util/text.py: stop_strings, OPENAI_MAX_STOP и StopMatcher).
//
//   проверка   — openai `stop`: absent/null — без стоп-строк; строка — одна;
//                массив строк — набор; не строка и не массив строк — текст
//                оракула «stop must be a string or a list of strings»; больше
//                четырёх — «stop takes at most 4 strings»; пустые строки
//                отбрасываются на извлечении;
//   matcher    — режет текст на первом вхождении любой stop-строки (при равной
//                позиции побеждает первая в порядке запроса), придерживая самый
//                длинный суффикс буфера, которым stop-строка могла бы начаться;
//                после попадания push отдаёт пусто, а hit — совпавшая строка;
//   flush      — придержанное в конце: отдаётся, только если совпадения не было.
//
// Только заголовок: юнит pipe_stop_test — ожидания в нём напечатаны оракулом.
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>
#include <vector>

namespace pipe_stop {

inline constexpr int kMaxStop = 4;  // OPENAI_MAX_STOP оракула

// checked: absent или null — без стоп-строк. Отказ — false и текст оракула.
inline bool checked(const nlohmann::json& j, std::string& err) {
  if (!j.contains("stop") || j["stop"].is_null()) return true;
  const nlohmann::json& v = j["stop"];
  if (!v.is_string() && !v.is_array()) {
    err = "stop must be a string or a list of strings";
    return false;
  }
  if (v.is_array()) {
    for (const auto& x : v)
      if (!x.is_string()) {
        err = "stop must be a string or a list of strings";
        return false;
      }
    if (v.size() > kMaxStop) {
      err = "stop takes at most 4 strings";
      return false;
    }
  }
  return true;
}

// Извлечение: непустые строки в порядке запроса (пустые оракул отбрасывает).
inline std::vector<std::string> extract(const nlohmann::json& j) {
  std::vector<std::string> out;
  if (!j.contains("stop") || j["stop"].is_null()) return out;
  const nlohmann::json& v = j["stop"];
  if (v.is_string()) {
    if (!v.get<std::string>().empty()) out.push_back(v.get<std::string>());
  } else if (v.is_array()) {
    for (const auto& x : v)
      if (x.is_string() && !x.get<std::string>().empty())
        out.push_back(x.get<std::string>());
  }
  return out;
}

// StopMatcher оракула: строки уникальны в порядке запроса (dict.fromkeys);
// поиск — левое вхождение, при равной позиции побеждает первая в порядке
// запроса; придерживается самый длинный суффикс буфера, являющийся
// собственным префиксом какой-нибудь stop-строки.
class Matcher {
public:
  explicit Matcher(const std::vector<std::string>& stops) {
    for (const auto& s : stops)
      if (std::find(stops_.begin(), stops_.end(), s) == stops_.end())
        stops_.push_back(s);
  }

  // Текст, безопасный к отправке; после попадания — пусто (hit — стоп-строка).
  std::string push(const std::string& text) {
    if (!hit_.empty()) return "";
    std::string buf = held_.empty() ? text : held_ + text;
    if (stops_.empty()) {
      held_.clear();
      return buf;
    }
    for (size_t pos = 0; pos < buf.size(); ++pos)
      for (const auto& s : stops_)
        if (buf.compare(pos, s.size(), s) == 0) {
          hit_ = s;
          held_.clear();
          return buf.substr(0, pos);
        }
    // Самый длинный суффикс буфера — собственный префикс stop-строки
    // (оракул: префиксы по бакетам последнего символа, длинные первыми).
    size_t best = 0;
    for (const auto& s : stops_) {
      const size_t maxp = std::min(s.size() - 1, buf.size());
      for (size_t len = maxp; len > best; --len)
        if (buf.compare(buf.size() - len, len, s, 0, len) == 0) {
          best = len;
          break;
        }
    }
    if (best > 0) {
      held_ = buf.substr(buf.size() - best);
      return buf.substr(0, buf.size() - best);
    }
    held_.clear();
    return buf;
  }

  bool hit() const { return !hit_.empty(); }
  const std::string& hit_text() const { return hit_; }

  // Придержанное в конце потока: отдаётся, только если совпадения не было
  // (решение на вызывающем — оракул отдаёт flush по stops.hit is None).
  std::string flush() {
    std::string h = std::move(held_);
    held_.clear();
    return h;
  }

private:
  std::vector<std::string> stops_;  // уникальные, в порядке запроса
  std::string held_;                // суффикс, ждущий продолжения
  std::string hit_;                 // пусто — совпадения не было
};

} // namespace pipe_stop
