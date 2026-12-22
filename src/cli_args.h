// Разбор командной строки lhctl — единственное место, где решается, что в
// аргументах ключ, что позиционный аргумент, а что ошибка. Header-only: юнит
// tests/cli_args_test.cpp гоняет разбор без демона, без сети и без termui.
//
// Почему строго. Прежде любой незнакомый токен молча становился позиционным
// аргументом: `lhctl engine update --help` уезжал в run_engine как цель
// установки, а POST /v0/engine/pin выполнялся раньше проверки целей — пин
// рабочего сервера переписывался справкой (инцидент 03.12: b12608 → b12957,
// возврат вручную). Правила разбора:
//   - -h/--help в любой позиции — справка, разбор остановлен, сеть не нужна;
//   - ключ без значения (`--port` последним) — ошибка, а не позиционный токен;
//   - незнакомый токен с ведущего дефиса — ошибка «неизвестный ключ».
// Исключения осознанные: отрицательные числа (`-1` — значение переопределения)
// и свободный текст команд chat (вопрос) и set (значение ключа) — там дефис в
// начале законен.
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>

namespace lh::cli {

// Результат разбора. err — printf-шаблон (ключ таблицы переводов, печатается
// через tr()), err_arg — его единственная подстановка.
struct Args {
  int port = 7331;
  std::string token;
  std::string cmd, arg, arg2, release_tag, reason, context;
  bool raw = false;           // models/pull: список построчно — автодополнение
  bool yes = false;           // rm/pull: без вопроса
  bool pin_only = false;      // engine update: перепинить манифест без установки
  bool all_builds = false;    // engine update: все пиннутые сборки
  bool no_companions = false; // pull: без спутников (MTP/проекция)
  bool force = false;         // unload: снять занятую принудительно
  bool json = false;          // машинный вывод даже в терминале
  bool watch = false;         // status/metrics: живая панель
  bool help = false;          // -h/--help: справка и выход 0
  const char* err = nullptr;  // ошибка разбора (код 4), сеть не трогается
  std::string err_arg;

  bool failed() const { return err != nullptr; }
};

// Отрицательное число: «-1», «-0.5» — значение, а не ключ.
inline bool is_number_token(const std::string& s) {
  if (s.size() < 2 || s[0] != '-') return false;
  for (size_t i = 1; i < s.size(); ++i)
    if (!std::isdigit((unsigned char)s[i]) && s[i] != '.') return false;
  return true;
}

// Свободный текст на месте третьего позиционного аргумента: вопрос chat
// (`lhctl chat модель -что?`) и значение set (`lhctl set extra-args "-m 1"`).
// Дефис в начале там законен, и отказ сломал бы рабочую команду.
inline bool accepts_text_positional(const Args& a) {
  return (a.cmd == "chat" || a.cmd == "set") && !a.arg.empty() && a.arg2.empty();
}

// port_env/token_env — значения LHCTL_PORT/LHCTL_TOKEN (nullptr — не задано).
inline Args parse_cli_args(int argc, char** argv, const char* port_env,
                           const char* token_env) {
  Args a;
  // Значения по умолчанию из окружения: скрипты автодополнения и сам lhctl
  // разделяют одни и те же LHCTL_PORT / LHCTL_TOKEN.
  if (port_env && *port_env) {
    const int p = std::atoi(port_env);
    if (p > 0 && p < 65536) a.port = p;
  }
  if (token_env && *token_env) a.token = token_env;

  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "-h" || s == "--help") {
      a.help = true; // разбор остановлен: аргументы после справки не значат
      return a;      // ничего, а справка печатается до любого запроса
    }
    // Ключи со значением: без следующего токена — ошибка, а не позиционный.
    if (s == "--port" || s == "--token" || s == "--release" || s == "--reason" ||
        s == "--context") {
      if (i + 1 >= argc) {
        a.err = "%s: нет значения\n";
        a.err_arg = s;
        return a;
      }
      const std::string v = argv[++i];
      if (s == "--port") a.port = std::atoi(v.c_str());
      else if (s == "--token") a.token = v;
      else if (s == "--release") a.release_tag = v; // engine update: конкретный релиз
      else if (s == "--context") a.context = v;     // probe: контекст пробы
      else a.reason = v; // engine update: зачем пин (история пинов)
      continue;
    }
    // Ключи-флаги.
    if (s == "--pin-only") a.pin_only = true;
    else if (s == "--all") a.all_builds = true;
    else if (s == "--raw") a.raw = true;
    else if (s == "--json") a.json = true;
    else if (s == "-w" || s == "--watch") a.watch = true;
    else if (s == "--yes") a.yes = true;
    else if (s == "--no-companions") a.no_companions = true;
    else if (s == "--force") a.force = true;
    else {
      if (!s.empty() && s[0] == '-' && !is_number_token(s) &&
          !accepts_text_positional(a)) {
        a.err = "неизвестный ключ: %s\n";
        a.err_arg = s;
        return a;
      }
      if (a.cmd.empty()) a.cmd = s;
      else if (a.arg.empty()) a.arg = s;
      else if (a.arg2.empty()) a.arg2 = s;
      else {
        a.err = "лишний аргумент: %s\n";
        a.err_arg = s;
        return a;
      }
    }
  }
  return a;
}

} // namespace lh::cli
