#include "config.h"

#include <nlohmann/json.hpp>
#include "i18n.h"
#include "util.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>

namespace lh::config {

namespace fs = std::filesystem;

std::string conf_path() { return app_dir() + "/llmhost.conf"; }
std::string planner_model_path() { return app_dir() + "/planner.model"; }
std::string state_path() { return app_dir() + "/state.json"; }
std::string token_path() { return app_dir() + "/token.txt"; }

std::string default_models_dir() { return app_dir() + "/models"; }

std::string resolve_path(const std::string& stored) {
  if (stored.size() < 2) return stored;                     // пустое/одиночный символ
  if (stored[0] == '$') return stored;                      // $переменные
  if (stored[0] == '/') return stored;                      // абсолютный
  return exe_dir() + "/" + stored;                          // относительный — от папки exe
}

std::string store_path(const std::string& absolute) {
  std::string base = exe_dir();
  if (absolute.rfind(base + "/", 0) == 0)
    return absolute.substr(base.size() + 1); // внутри папки программы — храним относительно
  return absolute;
}

std::string models_dir_resolved(const Config& c) {
  return c.models_dir.empty() ? default_models_dir() : resolve_path(c.models_dir);
}

bool is_local_bind(const std::string& bind) {
  return bind == "127.0.0.1" || bind == "localhost" || bind == "::1" ||
         bind == "[::1]";
}

// --- мелкие парсеры значений ------------------------------------------------

static std::string trim(const std::string& s) {
  size_t b = s.find_first_not_of(" \t\r");
  if (b == std::string::npos) return {};
  size_t e = s.find_last_not_of(" \t\r");
  return s.substr(b, e - b + 1);
}

// Целое целиком (со знаком): «12» да, «12x», «», «1 2» — нет.
static bool whole_int(const std::string& s, long long& out) {
  if (s.empty()) return false;
  size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
  if (i >= s.size()) return false;
  if (s.size() - i > 18) return false; // длиннее — atoll насыщается до LLONG_MAX,
  // и «валидное» значение уезжает в atoi-потребителей обрезком
  for (size_t j = i; j < s.size(); ++j)
    if (!isdigit((unsigned char)s[j])) return false;
  out = std::atoll(s.c_str());
  return true;
}

// Логическое в широкой записи (писатель пишет true/false, человек может всякое).
static bool parse_bool(const std::string& s, bool& out) {
  static const char* yes[] = {"true", "1", "yes", "on"};
  static const char* no[] = {"false", "0", "no", "off"};
  for (const char* y : yes) if (s == y) { out = true; return true; }
  for (const char* n : no) if (s == n) { out = false; return true; }
  return false;
}

// Печатные символы без управляющих: значения едут в argv и в журнал.
static bool printable(const std::string& s) {
  for (unsigned char c : s)
    if (iscntrl(c)) return false;
  return true;
}

static std::string bool_str(bool v) { return v ? "true" : "false"; }

static std::string join_cors(const std::vector<std::string>& v) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += ",";
    out += v[i];
  }
  return out;
}

static std::vector<std::string> split_cors(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t comma = s.find(',', pos);
    std::string part =
        trim(s.substr(pos, comma == std::string::npos ? std::string::npos
                                                      : comma - pos));
    if (!part.empty()) out.push_back(part);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

// --- канонический список ключей [general] -----------------------------------
// Порядок = порядок в файле при создании и в выдаче /v0/settings.

// ---- правила ключей [general]: одна таблица на проверку, запись и значения --
// Кодировщики ПРАВИЛ (диапазоны, перечисления), а не дубликаты списка ключей:
// settings_table, check_setting и set_field выводятся из дескрипторов, новый
// механический ключ — одна строка таблицы. Спецслучаи с динамическими
// правилами (списки id, cors, engine-build со списком сборок манифеста) —
// явными ветками рядом: косвенность не выхолащивает правило.
namespace {

constexpr long long kUnbounded = 1LL << 62;

struct SettingRule {
  const char* key;
  char kind;                 // 'i' int, 'f' float, 'b' bool, 'e' enum, 's' string
  int Config::* i = nullptr;
  double Config::* f = nullptr;
  bool Config::* b = nullptr;
  std::string Config::* s = nullptr;
  long long lo = 0, hi = kUnbounded;
  bool zero_ok = false;      // int: 0 разрешён вне диапазона («0 или ≥ lo»)
  double flo = 0, fhi = 0;
  const char* const* vals = nullptr; // enum: nullptr-терминированный список
  const char* hint = nullptr;        // текст ошибки вместо автодиапазона
  bool restart = false;              // правка требует рестарта демона
  bool path = false;                 // показ через store_path (portable-пути)
};

const char* const kMtpModes[] = {"auto", "on", "off", nullptr};
const char* const kPlannerModes[] = {"heuristic", "auto", "hybrid", nullptr};
const char* const kLangs[] = {"auto", "ru", "en", nullptr};

const SettingRule kRules[] = {
    {.key = "openai-port", .kind = 'i', .i = &Config::openai_port, .lo = 1,
     .hi = 65535, .hint = "целое 1…65535", .restart = true},
    {.key = "control-port", .kind = 'i', .i = &Config::control_port, .lo = 1,
     .hi = 65535, .hint = "целое 1…65535", .restart = true},
    {.key = "openai-auth", .kind = 'b', .b = &Config::openai_auth, .restart = true},
    {.key = "openai-bind", .kind = 's', .s = &Config::openai_bind, .restart = true},
    {.key = "models-max", .kind = 'i', .i = &Config::models_max, .lo = 0, .hi = 16,
     .hint = "целое 0…16"},
    {.key = "parallel", .kind = 'i', .i = &Config::parallel, .lo = 1, .hi = 8,
     .hint = "целое 1…8"},
    {.key = "moe-cache-mib", .kind = 'i', .i = &Config::moe_cache_mib, .lo = -1,
     .hi = 65536, .hint = "целое -1…65536 (-1 — авто, 0 — выключить, N МиБ)"},
    {.key = "moe-cpu-share", .kind = 'f', .f = &Config::moe_cpu_share, .flo = 0.0,
     .fhi = 0.9, .hint = "дробь 0…0.9"},
    {.key = "queue-ttl", .kind = 'i', .i = &Config::queue_ttl, .lo = 0, .hi = 3600,
     .hint = "целое 0…3600 (секунды, 0 — выключить)"},
    {.key = "queue-depth", .kind = 'i', .i = &Config::queue_depth, .lo = 1,
     .hi = 256, .hint = "целое 1…256"},
    {.key = "slot-park", .kind = 'b', .b = &Config::slot_park},
    {.key = "slot-park-min-tokens", .kind = 'i', .i = &Config::slot_park_min_tokens,
     .lo = 0, .hi = 2097152, .hint = "целое 0…2097152 (0 — порог от фактов движка)"},
    {.key = "slot-park-gib", .kind = 'i', .i = &Config::slot_park_gib, .lo = 0,
     .hi = 4096, .hint = "целое 0…4096 ГиБ (0 — без предела)"},
    {.key = "unload-after-min", .kind = 'i', .i = &Config::unload_after_min, .lo = 0,
     .hint = "целое ≥ 0"},
    {.key = "auto-params", .kind = 'b', .b = &Config::auto_params},
    {.key = "ctx", .kind = 'i', .i = &Config::ctx, .lo = 256, .hi = 2097152,
     .hint = "целое в пределах 256..2097152"},
    {.key = "ngl", .kind = 'i', .i = &Config::ngl, .lo = 0, .hint = "целое ≥ 0"},
    {.key = "ubatch", .kind = 'i', .i = &Config::ubatch, .lo = 32, .zero_ok = true,
     .hint = "0 (дефолт движка) или ≥ 32"},
    {.key = "threads", .kind = 'i', .i = &Config::threads, .lo = 1, .hi = 256,
     .zero_ok = true, .hint = "0 (дефолт движка) или 1…256"},
    {.key = "gpu-pin", .kind = 'b', .b = &Config::gpu_pin},
    {.key = "auto-draft", .kind = 'b', .b = &Config::auto_draft},
    {.key = "mtp-mode", .kind = 'e', .s = &Config::mtp_mode, .vals = kMtpModes,
     .hint = "auto|on|off"},
    {.key = "draft-n-max", .kind = 'i', .i = &Config::draft_n_max, .lo = 0,
     .hi = 64, .hint = "целое 0…64"},
    {.key = "draft-accept-floor", .kind = 'f', .f = &Config::draft_accept_floor,
     .flo = 0.0, .fhi = 1.0, .hint = "дробь 0…1"},
    {.key = "draft-accept-min-tokens", .kind = 'i',
     .i = &Config::draft_accept_min_tokens, .lo = 100, .hi = 1000000,
     .hint = "целое 100…1000000"},
    {.key = "models-dir", .kind = 's', .s = &Config::models_dir, .path = true},
    {.key = "llama-server", .kind = 's', .s = &Config::llama_server, .path = true},
    {.key = "extra-args", .kind = 's', .s = &Config::extra_args},
    {.key = "image-engine", .kind = 's', .s = &Config::image_engine, .path = true},
    {.key = "image-models-dir", .kind = 's', .s = &Config::image_models_dir,
     .path = true},
    {.key = "image-gpu", .kind = 'i', .i = &Config::image_gpu, .lo = 0, .hi = 15,
     .hint = "целое 0…15 (индекс карты)"},
    {.key = "image-model", .kind = 's', .s = &Config::image_model},
    {.key = "image-idle-min", .kind = 'i', .i = &Config::image_idle_min, .lo = 0,
     .hi = 10080, .hint = "целое 0…10080 (минуты, 0 — никогда)"},
    {.key = "image-extra-args", .kind = 's', .s = &Config::image_extra_args},
    {.key = "anorthite-pipes", .kind = 'b', .b = &Config::anorthite_pipes},
    {.key = "anorthite-cublas", .kind = 's', .s = &Config::anorthite_cublas, .path = true},
    {.key = "anorthite-idle-min", .kind = 'i', .i = &Config::anorthite_idle_min, .lo = 0,
     .hi = 10080, .hint = "целое 0…10080 (минуты простоя до сна, 0 — никогда)"},
    {.key = "anorthite-idle-stop-min", .kind = 'i', .i = &Config::anorthite_idle_stop_min,
     .lo = 0, .hi = 10080,
     .hint = "целое 0…10080 (минуты сна до останова, 0 — никогда)"},
    {.key = "quality-verifier", .kind = 's', .s = &Config::quality_verifier},
    {.key = "pin-etalon-models", .kind = 's', .s = &Config::pin_etalon_models},
    {.key = "engine-build", .kind = 's', .s = &Config::engine_build},
    {.key = "engine-release", .kind = 's', .s = &Config::engine_release},
    {.key = "lang", .kind = 'e', .s = &Config::lang, .vals = kLangs,
     .hint = "auto|ru|en"},
    {.key = "planner", .kind = 'e', .s = &Config::planner,
     .vals = kPlannerModes, .hint = "heuristic|auto|hybrid"},
};

const SettingRule* find_rule(const std::string& key) {
  for (auto& r : kRules)
    if (key == r.key) return &r;
  return nullptr;
}

std::string fmt_float(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.2f", v);
  return std::string(b);
}

// Ключи с правилами, которые таблица не выражает: динамические списки,
// составные значения. Канонический список известных ключей — kRules + эти.
const char* const kSpecialKeys[] = {"cors-origins", nullptr};

} // namespace

std::vector<std::pair<std::string, std::string>> settings_table(const Config& c) {
  std::vector<std::pair<std::string, std::string>> out;
  for (auto& r : kRules) {
    std::string v;
    switch (r.kind) {
      case 'i': v = std::to_string(c.*r.i); break;
      case 'f': v = fmt_float(c.*r.f); break;
      case 'b': v = bool_str(c.*r.b); break;
      case 'e':
      case 's': v = c.*r.s; break;
    }
    if (r.path) v = store_path(v);
    out.emplace_back(r.key, std::move(v));
  }
  // Спецключ (составное значение) — из своего поля.
  out.emplace_back("cors-origins", join_cors(c.cors_origins));
  return out;
}

bool is_general_key(const std::string& key); // ниже, используется validate_conf

bool needs_daemon_restart(const std::string& key) {
  for (auto& r : kRules)
    if (key == r.key) return r.restart;
  return key == "cors-origins";
}

bool check_setting(const std::string& key, const std::string& value,
                   const std::vector<std::string>& allowed_builds,
                   std::string& norm, std::string& err) {
  long long n = 0;
  bool b = false;
  // ---- спецключи: правила, которые дескриптор не выражает -----------------
  if (key == "quality-verifier") {
    // id модели-верификатора; пусто — метрика согласия «нет». Живость id
    // проверяется в момент прогона (реестр меняется свободно). Ключ —
    // та же таблица символов, что у id моделей ([alnum._-]).
    if (value.empty()) {
      norm.clear();
      return true;
    }
    for (unsigned char c : value)
      if (!isalnum(c) && c != '.' && c != '-' && c != '_') {
        err = "id модели — [A-Za-z0-9._-], а не «" + value + "»";
        return false;
      }
    norm = value;
    return true;
  }
  if (key == "pin-etalon-models") {
    // Список id моделей набора через запятую; пусто — проверка выключена.
    // Пробелы по краям токенов снимаются, пустой токен — ошибка («a,,b» —
    // опечатка, которую надо увидеть, а не проглотить); символы внутри —
        // та же таблица id моделей, что у quality-verifier ([alnum._-]).
        // Состав набора выбирает пользователь, из кода не выводится.
    std::string list;
    if (!value.empty()) {
      size_t pos = 0;
      while (pos != std::string::npos) {
        size_t comma = value.find(',', pos);
        std::string tok = value.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t bpos = tok.find_first_not_of(" \t");
        if (bpos == std::string::npos) {
          err = "пустой элемент в списке (id моделей через запятую)";
          return false;
        }
        size_t e = tok.find_last_not_of(" \t");
        tok = tok.substr(bpos, e - bpos + 1);
        for (unsigned char c : tok)
          if (!isalnum(c) && c != '.' && c != '-' && c != '_') {
            err = "id модели — [A-Za-z0-9._-], а не «" + tok + "»";
            return false;
          }
        if (!list.empty()) list += ",";
        list += tok;
        pos = comma == std::string::npos ? std::string::npos : comma + 1;
      }
    }
    norm = list;
    return true;
  }
  if (key == "engine-build") {
    // Строгий набор: значение едет в build_dir() = путь каталога движка —
    // «..», «/» и прочее туда попадать не должны.
    for (unsigned char c : value)
      if (!isalnum(c) && c != '_' && c != '-') {
        err = "имя сборки — [a-z0-9_-] («cuda12»/«vulkan»)";
        return false;
      }
    if (!value.empty() && !allowed_builds.empty() &&
        std::find(allowed_builds.begin(), allowed_builds.end(), value) ==
            allowed_builds.end()) {
      err = "в manifest.json нет сборки «" + value + "»";
      return false;
    }
    norm = value;
    return true;
  }
  if (key == "engine-release") {
    if (!value.empty()) {
      bool ok = value.size() >= 2 && value[0] == 'b';
      for (size_t i = 1; ok && i < value.size(); ++i)
        ok = isdigit((unsigned char)value[i]);
      if (!ok) { err = "тег вида «b11429» или пусто"; return false; }
    }
    norm = value;
    return true;
  }
  if (key == "cors-origins") {
    if (!printable(value)) { err = "управляющие символы в значении"; return false; }
    for (auto& o : split_cors(value))
      if (o.find_first_of(" \t") != std::string::npos) {
        err = "источник «" + o + "» — без пробелов";
        return false;
      }
    norm = value;
    return true;
  }
  if (key == "openai-bind" && value.empty()) {
    err = "адрес привязки не может быть пуст";
    return false;
  }

  // ---- механические ключи: правило из таблицы ------------------------------
  if (const SettingRule* r = find_rule(key)) {
    switch (r->kind) {
      case 'i':
        if (!whole_int(value, n) ||
            (n != 0 || !r->zero_ok) && (n < r->lo || n > r->hi)) {
          err = std::string(r->hint ? r->hint : "целое вне диапазона") +
                ", а не «" + value + "»";
          return false;
        }
        norm = std::to_string(n);
        return true;
      case 'f': {
        size_t end = 0;
        double d;
        try {
          d = std::stod(value, &end);
        } catch (...) {
          err = std::string(r->hint) + ", а не «" + value + "»";
          return false;
        }
        if (end != value.size() || d < r->flo || d > r->fhi) {
          err = std::string(r->hint) + ", а не «" + value + "»";
          return false;
        }
        norm = fmt_float(d);
        return true;
      }
      case 'b':
        if (!parse_bool(value, b)) {
          err = "true/false, а не «" + value + "»";
          return false;
        }
        norm = bool_str(b);
        return true;
      case 'e': {
        for (const char* const* v = r->vals; *v; ++v)
          if (value == *v) {
            norm = value;
            return true;
          }
        std::string allowed;
        for (const char* const* v = r->vals; *v; ++v) {
          if (!allowed.empty()) allowed += "|";
          allowed += *v;
        }
        err = allowed + ", а не «" + value + "»";
        return false;
      }
      case 's':
        if (!printable(value)) { err = "управляющие символы в значении"; return false; }
        norm = value;
        return true;
    }
  }
  err = "не знаю ключ «" + key + "»";
  return false;
}

// Известные ключи [general] — канонический список из kRules + спецключей
// (раньше здесь лежала рукописная копия: новый ключ требовал правки в двух
// местах, и рассинхрон ловился только дрейф-гвардом config_test).
bool is_general_key(const std::string& key) {
  if (find_rule(key)) return true;
  for (const char* const* k = kSpecialKeys; *k; ++k)
    if (key == *k) return true;
  return false;
}

bool set_field(Config& c, const std::string& key, const std::string& norm) {
  if (key == "cors-origins") { c.cors_origins = split_cors(norm); return true; }
  if (const SettingRule* r = find_rule(key)) {
    switch (r->kind) {
      case 'i': c.*r->i = std::atoi(norm.c_str()); return true;
      case 'f': c.*r->f = std::atof(norm.c_str()); return true;
      case 'b': c.*r->b = norm == "true"; return true;
      case 'e':
      case 's': c.*r->s = norm; return true;
    }
  }
  return false;
}

// --- разбор/запись INI -------------------------------------------------------

// Строка внутри [general]: «ключ = значение»? Выдаёт ключ (может быть пусто).
static std::string key_of(const std::string& line, size_t eq) {
  return trim(line.substr(0, eq));
}

Config load_from(const std::string& path) {
  Config c;
  std::string raw = read_small_file(path);
  if (raw.empty()) return c;
  bool in_general = false;
  lh::for_each_ini_line(raw, [&](const lh::IniLine& l) {
    if (l.section) {
      in_general = l.closed && trim(l.name) == "general";
      return;
    }
    if (!l.has_eq) {
      logf("config: %s:%d: не «ключ = значение» — пропускаю", path.c_str(), l.lineno);
      return;
    }
    if (!in_general) return; // per-model секции — не наши
    std::string norm, err;
    if (!check_setting(l.key, l.value, {}, norm, err)) {
      if (err.find("не знаю") == std::string::npos)
        logf("config: %s:%d: %s — беру умолчание", path.c_str(), l.lineno, err.c_str());
      return; // неизвестный ключ — молча (за будущими версиями), битый — warn+дефолт
    }
    set_field(c, l.key, norm);
  });
  return c;
}

std::mutex& conf_writers_mtx() {
  static std::mutex m;
  return m;
}

void save_to(const std::string& path, const Config& c) {
  // Один писатель за раз: контроль API, вотчер, bench и пер-модельные секции
  // (sup_overrides) пишут один файл — под общим conf_writers_mtx (config.h).
  std::lock_guard l(conf_writers_mtx());
  auto want = settings_table(c);

  std::string raw = read_small_file(path);
  std::vector<std::string> lines;
  if (!raw.empty()) {
    size_t pos = 0;
    while (pos <= raw.size()) {
      size_t eol = raw.find('\n', pos);
      lines.push_back(raw.substr(pos, eol == std::string::npos ? std::string::npos
                                                               : eol - pos));
      if (eol == std::string::npos) break;
      pos = eol + 1;
    }
    while (!lines.empty() && lines.back().empty()) lines.pop_back(); // хвостовые \n
  }

  // Границы [general]: gi — заголовок, gend — следующая секция/конец.
  int gi = -1, gend = (int)lines.size();
  for (int i = 0; i < (int)lines.size(); ++i) {
    std::string t = trim(lines[i]);
    if (t.size() >= 2 && t[0] == '[') {
      if (gi < 0) {
        size_t close = t.find(']');
        if (close != std::string::npos && trim(t.substr(1, close - 1)) == "general")
          gi = i;
      } else {
        gend = i;
        break;
      }
    }
  }

  if (gi >= 0) {
    // Обновить существующие ключи, собрать недостающие.
    std::vector<std::string> missing;
    for (auto& [k, v] : want) {
      bool found = false;
      for (int i = gi + 1; i < gend && !found; ++i) {
        size_t eq = lines[i].find('=');
        if (eq == std::string::npos) continue;
        if (key_of(lines[i], eq) == k) {
          lines[i] = k + " = " + v;
          found = true;
        }
      }
      if (!found) missing.push_back(k + " = " + v);
    }
    if (!missing.empty())
      lines.insert(lines.begin() + gi + 1, missing.begin(), missing.end());
  } else {
    // Секции нет — создаём блоком в начале файла (перед возможными
    // комментариями/секциями).
    std::vector<std::string> head;
    if (raw.empty())
      head = {"# Настройки llmhost. Правится вручную или через lhctl set;",
              "# [general] применяется демоном на лету (порты — после рестарта),",
              "# остальные секции — per-model переопределения."};
    head.push_back("[general]");
    for (auto& [k, v] : want) head.push_back(k + " = " + v);
    head.push_back("");
    lines.insert(lines.begin(), head.begin(), head.end());
  }

  std::string out;
  for (auto& l : lines) out += l + "\n";
  // Уникальный tmp (идиом profiles.cpp): имя «конф.tmp» — предсказуемая
  // мишень симлинка и место, где осколки чужой прерванной записи
  // перетираются следующим писателем.
  std::string tmp = path + ".tmp." + lh::random_hex(6);
  std::error_code ec;
  if (!lh::write_small_file(tmp, out) || (fs::rename(tmp, path, ec), ec)) {
    logf("config: не записался %s", path.c_str());
    fs::remove(tmp, ec);
  }
}

// --- state.json (рантайм-состояние, НЕ настройки) ----------------------------

static State load_state_from(const std::string& path) {
  State s;
  std::string raw = lh::read_small_file(path);
  if (raw.empty()) return s;
  try {
    auto j = nlohmann::json::parse(raw);
    s.last_model = j.value("last_model", "");
    s.mtp_choices = j.value("mtp_choices", std::map<std::string, bool>{});
    s.resident = j.value("resident", std::vector<std::string>{});
    s.onboarded = j.value("onboarded", "");
  } catch (const std::exception& e) {
    logf("state: %s не читается — работаем с пустым (%s)", path.c_str(), e.what());
  }
  return s;
}

static void save_state_to(const std::string& path, const State& s) {
  std::string out = nlohmann::json{
      {"last_model", s.last_model},
      {"mtp_choices", s.mtp_choices},
      {"resident", s.resident},
      {"onboarded", s.onboarded},
  }.dump(2) + "\n";
  // Писатели из разных потоков (note_model_used у прокси/супервизора и
  // mtp::after_load): без замка они писали бы один .tmp вперемешку — битый
  // файл уехал бы в rename. Мьютекс один на процесс.
  static std::mutex g_state_write_mtx;
  std::lock_guard l(g_state_write_mtx);
  // Атомарно, как conf: обрыв питания не должен терять last_model.
  std::string tmp = path + ".tmp";
  std::error_code ec;
  if (lh::write_small_file(tmp, out) && (fs::rename(tmp, path, ec), !ec)) return;
  if (!lh::write_small_file(path, out))
    logf("state: не записался %s", path.c_str());
}

State load_state() { return load_state_from(state_path()); }
void save_state(const State& s) {
  ensure_dir(app_dir());
  save_state_to(state_path(), s);
}

// --- миграция config.json → llmhost.conf + state.json ------------------------

void migrate_legacy() { migrate_legacy_at(conf_path(), app_dir() + "/config.json", state_path()); }

// Переименование ключей descriptor-семьи anorthite (basalt-* → anorthite-*);
// basalt-uv снимается вместе с python-путём (uv/serve убраны). Однократно и
// идемпотентно: после прохода ключей basalt-* в [general] не остаётся.
void migrate_anorthite_keys() { migrate_anorthite_keys_at(conf_path()); }

void migrate_anorthite_keys_at(const std::string& path) {
  std::ifstream in(path);
  if (!in) return;
  std::vector<std::string> out;
  bool changed = false;
  std::string line;
  const std::pair<const char*, const char*> ren[] = {
      {"basalt-pipes", "anorthite-pipes"},
      {"basalt-cublas", "anorthite-cublas"},
      {"basalt-idle-min", "anorthite-idle-min"},
      {"basalt-idle-stop-min", "anorthite-idle-stop-min"}};
  while (std::getline(in, line)) {
    const auto eq = line.find('=');
    std::string key = eq == std::string::npos ? line : line.substr(0, eq);
    const auto is_sp = [](char c) { return c == ' ' || c == '\t'; };
    while (!key.empty() && is_sp(key.front())) key.erase(key.begin());
    while (!key.empty() && is_sp(key.back())) key.pop_back();
    if (key == "basalt-uv") { changed = true; continue; }   // python-путь убран
    std::string t = line;
    for (const auto& [from, to] : ren)
      if (key == from) {
        std::string val = t.substr(eq + 1);                  // после «=»
        while (!val.empty() && is_sp(val.front())) val.erase(val.begin());
        t = std::string(to) + " = " + val;
        changed = true;
        break;
      }
    out.push_back(t);
  }
  in.close();
  if (!changed) return;
  std::ofstream o(path, std::ios::trunc);
  for (const auto& l : out) o << l << '\n';
  logf("config: ключи basalt-* переименованы в anorthite-* (basalt-uv снят)");
}

bool migrate_legacy_at(const std::string& conf_file, const std::string& json_file,
                       const std::string& state_file) {
  std::string raw = lh::read_small_file(json_file);
  if (raw.empty()) return false; // нет legacy — нечего делать
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(raw);
    if (!j.is_object()) throw std::runtime_error("не объект");
  } catch (const std::exception& e) {
    logf("config: config.json не читается (%s) — переезда нет, файл оставлен как есть",
         e.what());
    return false;
  }

  // Старые поля (формат config.json) → Config.
  Config old;
  old.openai_port = j.value("openai_port", old.openai_port);
  old.control_port = j.value("control_port", old.control_port);
  old.openai_bind = j.value("openai_bind", old.openai_bind);
  old.unload_after_min = j.value("unload_after_min", old.unload_after_min);
  old.ctx = j.value("ctx", old.ctx);
  old.ngl = j.value("ngl", old.ngl);
  old.openai_auth = j.value("openai_auth", old.openai_auth);
  old.auto_params = j.value("auto_params", old.auto_params);
  old.models_max = j.value("models_max", old.models_max);
  old.parallel = j.value("parallel", old.parallel);
  old.gpu_pin = j.value("gpu_pin", old.gpu_pin);
  old.auto_draft = j.value("auto_draft", old.auto_draft);
  old.mtp_mode = j.value("mtp_mode", old.mtp_mode);
  old.ubatch = j.value("ubatch", old.ubatch);
  old.threads = j.value("threads", old.threads);
  old.models_dir = j.value("models_dir", "");
  old.llama_server = j.value("llama_server", "");
  old.engine_build = j.value("engine_build", "");
  old.engine_release = j.value("engine_release", "");
  old.cors_origins = j.value("cors_origins", std::vector<std::string>{});

  // conf уже с [general]? Ключи, уже записанные там (инсталлером или юзером),
  // не перетираем — переносим только недостающее.
  Config merged = load_from(conf_file);
  std::vector<std::string> present;
  {
    std::string conf_raw = lh::read_small_file(conf_file);
    bool in_general = false;
    lh::for_each_ini_line(conf_raw, [&](const lh::IniLine& l) {
      if (l.section) {
        // «[» без «]» — не заголовок секции: «[general» без скобки выдавал
        // себя за general (npos-1 съедал остаток строки).
        in_general = l.closed && trim(l.name) == "general";
        return;
      }
      if (!in_general || !l.has_eq) return;
      present.push_back(l.key);
    });
  }
  auto has = [&](const std::string& k) {
    return std::find(present.begin(), present.end(), k) != present.end();
  };
  for (auto& [k, v] : settings_table(old))
    if (!has(k)) {
      std::string norm, err;
      if (check_setting(k, v, {}, norm, err)) set_field(merged, k, norm);
    }
  ensure_dir(app_dir());
  save_to(conf_file, merged);

  // Рантайм-состояние — в state.json (не настройки).
  if (!lh::file_exists(state_file)) {
    State st;
    st.last_model = j.value("last_model", "");
    st.mtp_choices = j.value("mtp_choices", std::map<std::string, bool>{});
    save_state_to(state_file, st);
  }

  // Legacy убираем с дороги (как model_overrides.json при его переезде):
  // иначе он «вечный» и врёт, что ещё источник.
  std::error_code ec;
  fs::rename(json_file, json_file + ".migrated", ec);
  logf("config: МИГРАЦИЯ config.json → llmhost.conf%s",
       ec ? " (legacy-файл не переименован)" : " + state.json");
  return true;
}

// --- валидация (гейт перед рискованными записями, например пином движка) ----

// Известные ключи per-model секций: то, что знает set_override_field.
// Неизвестные ключи секций не наша забота (за будущими версиями).
static std::string check_override_value(const std::string& key, const std::string& value) {
  long long n = 0;
  auto digits_or = [&](const char* extra) {
    for (unsigned char c : value)
      if (!isdigit(c) && !strchr(extra, c)) return false;
    return true;
  };
  if (key == "ctx-size" || key == "n-gpu-layers" || key == "main-gpu")
    return whole_int(value, n) ? std::string() : key + ": целое, а не «" + value + "»";
  if (key == "tensor-split")
    return digits_or(",.") ? std::string() : key + ": цифры и запятые, а не «" + value + "»";
  if (key == "mtp-mode") {
    std::string low = value;
    for (char& ch : low)
      if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    if (low != "auto" && low != "on" && low != "off")
      return "mtp-mode: значение — auto, on или off, а не «" + value + "»";
    return "";
  }
  if (key == "draft-n-max") {
    // Ручная глубина черновика MTP: 0 — флага ребёнку нет (умолчание
    // движка), подбор для модели выключен.
    return whole_int(value, n) && n >= 0 && n <= 64
               ? std::string()
               : key + ": значение — целое число 0…64, а не «" + value + "»";
  }
  if (key == "cache-type") {
    if (value == "f16" || value == "q8_0" || value == "q4_0" || value.empty())
      return {};
    return key + ": f16|q8_0|q4_0, а не «" + value + "»";
  }
  if (key == "spec-type") {
    for (unsigned char c : value)
      if (!isalnum(c) && c != '_' && c != '-')
        return key + ": латиница/цифры/_/-, а не «" + value + "»";
    return {};
  }
  if (key == "model-draft" || key == "system")
    return printable(value) ? std::string() : key + ": управляющие символы";
  return {}; // неизвестный ключ секции — не наша забота
}

std::vector<std::string> validate_conf(const std::vector<std::string>& allowed_builds) {
  return validate_conf_at(conf_path(), allowed_builds);
}

std::vector<std::string> validate_conf_at(
    const std::string& path, const std::vector<std::string>& allowed_builds) {
  std::vector<std::string> errs;
  std::string raw = read_small_file(path);
  if (raw.empty()) return errs; // нет файла — всё умолчания, валидно
  std::string section;
  bool in_section = false;
  lh::for_each_ini_line(raw, [&](const lh::IniLine& l) {
    if (l.section) {
      if (!l.closed || l.name.empty()) {
        errs.push_back("строка " + std::to_string(l.lineno) + ": секция без имени/скобки");
        return;
      }
      section = trim(l.name);
      in_section = true;
      return;
    }
    if (!l.has_eq) {
      errs.push_back("строка " + std::to_string(l.lineno) + ": не «ключ = значение»");
      return;
    }
    if (!in_section) {
      errs.push_back("строка " + std::to_string(l.lineno) + ": ключ вне секции");
      return;
    }
    if (section == "general") {
      if (!is_general_key(l.key)) return; // неизвестное — за будущими версиями
      std::string norm, err;
      if (!check_setting(l.key, l.value, allowed_builds, norm, err))
        errs.push_back("строка " + std::to_string(l.lineno) + ": " + l.key + ": " + err);
    } else {
      std::string err = check_override_value(l.key, l.value);
      if (!err.empty()) errs.push_back("строка " + std::to_string(l.lineno) + ": " + err);
    }
  });
  return errs;
}

// --- приложение -------------------------------------------------------------

Config load() { return load_from(conf_path()); }

void save(const Config& c) {
  ensure_dir(app_dir());
  save_to(conf_path(), c);
}

namespace {

std::mutex g_cfg_mtx;
Config g_cfg;

} // namespace

void set_current(const Config& c) {
  { std::lock_guard l(g_cfg_mtx); g_cfg = c; }
  // Язык интерфейса — на лету: старт демона и hot-правка lang вотчером
  // проходят через эту единственную точку применения хинта.
  lh::i18n::set_lang_hint(c.lang.c_str());
}
Config current() { std::lock_guard l(g_cfg_mtx); return g_cfg; }

// Один статик на процесс (раньше proxy и control держали по своему — на
// первом запуске гонка давала два разных токена и вечный 401).
std::string client_token() {
  static const std::string t = [] {
    ensure_dir(app_dir());
    std::string cur = read_small_file(token_path());
    if (cur.size() >= 32) {
      // Токен мог быть создан до сужения прав — подтягиваем при каждом старте.
      restrict_file_permissions(token_path());
      return cur;
    }
    std::string fresh = random_hex(32);
    if (fresh.size() < 32) {
      logf("token: генератор недоступен (getrandom) — API закрыт (fail-closed)");
      return fresh;
    }
    // Сразу 0600 на создании: ofstream-вариант оставлял окно с правами по
    // umask (0644) между записью и chmod'ом.
    int fd = ::open(token_path().c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    bool written = false;
    if (fd >= 0) {
      ssize_t put = ::write(fd, fresh.data(), fresh.size());
      written = put == (ssize_t)fresh.size();
      ::close(fd);
    }
    if (!written)
      logf("token: не записался токен — авторизация действует до перезапуска");
    else if (!restrict_file_permissions(token_path()))
      logf("token: права файла не сужены до 0600");
    return fresh;
  }();
  return t;
}

// Сравнение за постоянное время: длина не секрет (фиксированный префикс и
// hex-токен), а побайтовый XOR не даёт таймингового оракула по содержимому.
bool secure_equal(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  const volatile unsigned char* x = reinterpret_cast<const volatile unsigned char*>(a.data());
  const volatile unsigned char* y = reinterpret_cast<const volatile unsigned char*>(b.data());
  unsigned char acc = 0;
  for (size_t i = 0; i < a.size(); ++i) acc |= x[i] ^ y[i];
  return acc == 0;
}

BearerVerdict check_bearer(const std::string& auth_header) {
  const std::string t = client_token();
  if (t.empty()) return BearerVerdict::NoToken;
  return secure_equal("Bearer " + t, auth_header) ? BearerVerdict::Ok
                                                  : BearerVerdict::Wrong;
}

} // namespace lh::config
