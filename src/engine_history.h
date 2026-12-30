// История пинов движка и записи проверки живости набора — engine-history.json
// в LH_DATA_DIR (рядом с model_profiles.json). Отдельный файл, не раздел
// профилей: установка другого релиза сносит замеры целиком
// (profiles::note_engine) — история умерла бы вместе с цифрами, к которым
// прилагается. Писатель один — этот заголовок; запись атомарна (tmp+rename),
// чужие ключи файла сохраняются, нечитаемый файл и чужая версия запись не
// затирают (fail-closed).
//
// Что здесь живёт:
//   pins    — каждый успешный пин: старый и новый тег, дата, кто двинул
//             (source: api | tui | lhctl) и зачем (reason — например
//             «#33626: словарь qwen4»). Ответ «зачем бампили» — половина
//             ценности записи: пин двигают ради новых архитектур.
//   etalons — функциональная проверка набора на пине ([general]
//             pin-etalon-models): каждая модель набора загрузилась и
//             декодирует (warmup ≥128 токенов) — пин парк не сломал. Ток/с —
//             справка рядом с записью, не гейт: пин ничем не блокируется,
//             сравнения со старыми замерами нет — проверка отвечает на
//             вопрос «работает ли парк на релизе», а не «верны ли старые
//             замеры»; держаться за замеры старых моделей на новом пине —
//             саморегресс).
#pragma once

#include "util.h"

#include <cctype>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

namespace lh::engine_history {

constexpr int kVersion = 1;
constexpr size_t kPinsCap = 64;    // пины редки; потолок — от тестовых пачек
constexpr size_t kEtalonsCap = 8;  // справка по последним проверенным пинам

struct PinRecord {
  long long date = 0; // unix; 0 — проставит писатель
  std::string old_pin, new_pin;
  std::string source; // api | tui | lhctl | … (clean_source)
  std::string reason; // свободный текст (clean_reason), пусто — без причины
};

struct EtalonModel {
  std::string id;
  bool ok = false;        // загрузилась и декодирует (warmup ≥128 токенов)
  double tps = 0;         // справка: ток/с прогрева; 0 у отказа и без замера
  std::string error;      // причина отказа (ok = false)
};

struct Etalon {
  std::string pin;        // на каком пине снят
  long long date = 0;
  std::vector<EtalonModel> models;
};

struct History {
  std::vector<PinRecord> pins;
  std::vector<Etalon> etalons;
};

inline std::string path() { return lh::app_dir() + "/engine-history.json"; }

// source — короткая метка клиента ([alnum._-], потолок 24), пустое — «api»;
// reason — свободный текст без управляющих символов (в одну строку), потолок
// 300 байт по границе символа UTF-8. Гигиена одного места: и API-вызовы, и
// TUI, и lhctl едут через писатель.
inline std::string clean_source(const std::string& raw) {
  std::string s;
  for (char c : raw)
    if (std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.')
      s += c;
  if (s.size() > 24) s.resize(24);
  return s.empty() ? "api" : s;
}

inline std::string clean_reason(const std::string& raw) {
  std::string s;
  for (char c : raw) {
    unsigned char u = (unsigned char)c;
    s += (u >= 0x20 && u != 0x7f) ? c : ' '; // управляющие — в пробел;
  }                                          // байты ≥ 0x80 (UTF-8) живут
  if (s.size() > 300) {
    size_t cut = 300;
    while (cut > 0 && cut < s.size() && (s[cut] & 0xC0) == 0x80) --cut;
    s.resize(cut);
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

// Читает корень файла. Нет файла — пустой объект без ошибки (начинаем с
// чистого листа). Нечитаемое или чужая версия — err: писатели такой файл не
// трогают, иначе один битый байт стёр бы всю историю.
inline nlohmann::json read_root(const std::string& file, std::string& err) {
  const std::string raw = lh::read_small_file(file);
  if (raw.empty()) return nlohmann::json::object();
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(raw);
  } catch (const std::exception& e) {
    err = std::string("engine-history.json не читается: ") + e.what();
    return {};
  }
  if (!j.is_object()) {
    err = "engine-history.json — не объект";
    return {};
  }
  if (j.contains("v") && !j["v"].is_number_integer()) {
    err = "engine-history.json: поле v не число";
    return {};
  }
  if (j.contains("v") && j["v"].get<int>() != kVersion) {
    err = "engine-history.json: чужая версия " + j["v"].dump();
    return {};
  }
  return j;
}

inline bool write_root(const std::string& file, const nlohmann::json& root,
                       std::string& err) {
  const std::string tmp = file + ".tmp";
  if (!lh::write_small_file(tmp, root.dump(2) + "\n")) {
    err = "не удалось записать " + tmp;
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, file, ec);
  if (ec) {
    err = std::string("замена engine-history.json: ") + ec.message();
    return false;
  }
  return true;
}

inline nlohmann::json pin_to_json(const PinRecord& r) {
  nlohmann::json j = {{"date", r.date},
                      {"old", r.old_pin},
                      {"new", r.new_pin},
                      {"source", r.source}};
  if (!r.reason.empty()) j["reason"] = r.reason;
  return j;
}

inline nlohmann::json etalon_to_json(const Etalon& e) {
  nlohmann::json models = nlohmann::json::array();
  for (auto& m : e.models) {
    nlohmann::json j = {{"id", m.id}, {"ok", m.ok}};
    if (m.ok && m.tps > 0) j["tps"] = m.tps;
    if (!m.ok && !m.error.empty()) j["error"] = m.error;
    models.push_back(std::move(j));
  }
  return {{"pin", e.pin}, {"date", e.date}, {"models", std::move(models)}};
}

// Читает историю целиком (справка клиентам: старые числа живут тут, а не в
// живом контуре). err не пуст — содержимое не читалось (или чужая версия).
inline History load(std::string& err) {
  History h;
  nlohmann::json root = read_root(path(), err);
  if (!err.empty()) return h;
  if (auto it = root.find("pins"); it != root.end() && it->is_array())
    for (auto& p : *it) {
      PinRecord r;
      r.date = p.value("date", (long long)0);
      r.old_pin = p.value("old", std::string());
      r.new_pin = p.value("new", std::string());
      r.source = p.value("source", std::string());
      r.reason = p.value("reason", std::string());
      h.pins.push_back(std::move(r));
    }
  if (auto it = root.find("etalons"); it != root.end() && it->is_array())
    for (auto& e : *it) {
      Etalon et;
      et.pin = e.value("pin", std::string());
      et.date = e.value("date", (long long)0);
      if (auto m = e.find("models"); m != e.end() && m->is_array())
        for (auto& x : *m) {
          EtalonModel em;
          em.id = x.value("id", std::string());
          em.ok = x.value("ok", false);
          em.tps = x.value("tps", 0.0);
          em.error = x.value("error", std::string());
          et.models.push_back(std::move(em));
        }
      h.etalons.push_back(std::move(et));
    }
  return h;
}

// Дописывает пин в историю. false — err; файл при отказе не меняется.
inline bool record_pin(const PinRecord& rec, std::string& err) {
  static std::mutex mtx;
  std::lock_guard l(mtx);
  nlohmann::json root = read_root(path(), err);
  if (!err.empty()) return false;
  PinRecord r = rec;
  if (r.date == 0) r.date = (long long)std::time(nullptr);
  r.source = clean_source(r.source);
  r.reason = clean_reason(r.reason);
  nlohmann::json pins = root.contains("pins") && root["pins"].is_array()
                            ? root["pins"]
                            : nlohmann::json::array();
  pins.push_back(pin_to_json(r));
  while (pins.size() > kPinsCap) pins.erase(pins.begin());
  root["v"] = kVersion;
  root["pins"] = std::move(pins);
  if (!root.contains("etalons") || !root["etalons"].is_array())
    root["etalons"] = nlohmann::json::array();
  return write_root(path(), root, err);
}

// Записывает проверку набора: запись с тем же пином заменяется (проверка
// пина — один факт; повторный прогон обновляет её), новая — дописывается в
// хвост (справка старых пинов — kEtalonsCap последних).
inline bool record_etalon(const Etalon& et, std::string& err) {
  static std::mutex mtx;
  std::lock_guard l(mtx);
  if (et.pin.empty()) {
    err = "etalon без пина не записывается";
    return false;
  }
  nlohmann::json root = read_root(path(), err);
  if (!err.empty()) return false;
  nlohmann::json etalons = root.contains("etalons") && root["etalons"].is_array()
                               ? root["etalons"]
                               : nlohmann::json::array();
  Etalon e = et;
  if (e.date == 0) e.date = (long long)std::time(nullptr);
  nlohmann::json nj = etalon_to_json(e);
  size_t found = etalons.size();
  for (size_t i = 0; i < etalons.size(); ++i)
    if (etalons[i].value("pin", std::string()) == e.pin) found = i;
  if (found < etalons.size())
    etalons[found] = std::move(nj);
  else
    etalons.push_back(std::move(nj));
  while (etalons.size() > kEtalonsCap) etalons.erase(etalons.begin());
  root["v"] = kVersion;
  root["etalons"] = std::move(etalons);
  if (!root.contains("pins") || !root["pins"].is_array())
    root["pins"] = nlohmann::json::array();
  return write_root(path(), root, err);
}

// Итог проверки для показа (status_json и /v0/engine — один сборщик):
// запись именно этого пина, последняя по времени; нет проверки на этот пин
// (не назначена, набор пуст, демон перезапускался до прогона) — null.
inline nlohmann::json etalon_json(const std::string& pin) {
  if (pin.empty()) return nlohmann::json();
  std::string err;
  nlohmann::json root = read_root(path(), err);
  if (!err.empty()) return nlohmann::json();
  if (!root.contains("etalons") || !root["etalons"].is_array())
    return nlohmann::json();
  const nlohmann::json* best = nullptr;
  for (auto& e : root["etalons"])
    if (e.value("pin", std::string()) == pin) best = &e;
  if (!best) return nlohmann::json();
  int ok = 0, failed = 0;
  nlohmann::json models = nlohmann::json::array();
  if (auto m = best->find("models"); m != best->end() && m->is_array())
    for (auto& x : *m) {
      x.value("ok", false) ? ++ok : ++failed;
      models.push_back(x);
    }
  return {{"pin", best->value("pin", std::string())},
          {"date", best->value("date", (long long)0)},
          {"ok", ok},
          {"failed", failed},
          {"models", std::move(models)}};
}

} // namespace lh::engine_history
