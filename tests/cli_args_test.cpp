// Разбор аргументов lhctl (cli_args.h): справка и незнакомые ключи не
// становятся позиционными аргументами — класс инцидента 03.12, когда
// `engine update --help` выполнил обновление и сдвинул пин рабочего сервера.
#include "cli_args.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using lh::cli::parse_cli_args;
using lh::cli::Args;

// argv из вектора строк: parse_cli_args ждёт char**, тесту удобнее строки.
static Args parse(const std::vector<std::string>& v, const char* port_env = nullptr,
                  const char* token_env = nullptr) {
  std::vector<char*> av;
  av.reserve(v.size() + 1);
  for (auto& s : v) av.push_back(const_cast<char*>(s.c_str()));
  return parse_cli_args((int)av.size(), av.data(), port_env, token_env);
}

int main() {
  // Справка во второй позиции: позиционных аргументов нет вовсе — «help»
  // не может оказаться целью установки.
  {
    Args a = parse({"lhctl", "engine", "--help"});
    assert(a.help && !a.failed());
    assert(a.cmd == "engine" && a.arg.empty() && a.arg2.empty());
  }
  // И в третьей — там, где раньше жила цель установки (инцидент 03.12).
  {
    Args a = parse({"lhctl", "engine", "update", "--help"});
    assert(a.help && !a.failed());
    assert(a.cmd == "engine" && a.arg == "update" && a.arg2.empty());
  }
  // -h — тот же смысл; аргументы после справки разбор не трогает.
  {
    Args a = parse({"lhctl", "status", "-h", "--bogus"});
    assert(a.help && !a.failed() && a.cmd == "status");
  }
  // Опечатка в ключе — ошибка разбора (код 4), а не позиционный аргумент.
  {
    Args a = parse({"lhctl", "engine", "update", "--relase", "b1"});
    assert(a.failed());
    assert(std::string(a.err) == "неизвестный ключ: %s\n");
    assert(a.err_arg == "--relase");
    assert(a.arg2.empty()); // «--relase» не стало целью установки
  }
  // Ключ без значения — своя ошибка: прежде токен проваливался в позиционные.
  {
    Args a = parse({"lhctl", "status", "--port"});
    assert(a.failed());
    assert(std::string(a.err) == "%s: нет значения\n");
    assert(a.err_arg == "--port");
    assert(a.arg.empty());
  }
  // Отрицательные числа — значения, а не ключи.
  {
    Args a = parse({"lhctl", "ctx", "m", "-1"});
    assert(!a.failed() && !a.help);
    assert(a.cmd == "ctx" && a.arg == "m" && a.arg2 == "-1");
  }
  // --release несёт тег пина.
  {
    Args a = parse({"lhctl", "engine", "update", "--release", "b123"});
    assert(!a.failed() && a.release_tag == "b123");
    assert(a.cmd == "engine" && a.arg == "update");
  }
  // --reason несёт причину пина (свободный текст со пробелами и дефисами).
  {
    Args a = parse({"lhctl", "engine", "update", "--reason", "#33626 — словарь qwen4"});
    assert(!a.failed() && a.reason == "#33626 — словарь qwen4");
    assert(a.cmd == "engine" && a.arg == "update" && a.release_tag.empty());
  }
  // Ключ без значения — ошибка разбора, а не позиционный аргумент.
  {
    Args a = parse({"lhctl", "engine", "update", "--reason"});
    assert(a.failed() && std::string(a.err) == "%s: нет значения\n" &&
           a.err_arg == "--reason");
  }
  // Свободный текст команд chat (вопрос) и set (значение) бывает с дефиса.
  {
    Args a = parse({"lhctl", "chat", "qwen", "-что нового?"});
    assert(!a.failed() && a.arg2 == "-что нового?");
    Args b = parse({"lhctl", "set", "extra-args", "-m 1"});
    assert(!b.failed() && b.arg2 == "-m 1");
  }
  // У прочих команд свободного текста на этом месте нет: дефис — ошибка.
  {
    Args a = parse({"lhctl", "load", "m", "-x"});
    assert(a.failed() && a.err_arg == "-x");
  }
  // Четвёртый позиционный — лишний аргумент.
  {
    Args a = parse({"lhctl", "chat", "a", "b", "c"});
    assert(a.failed());
    assert(std::string(a.err) == "лишний аргумент: %s\n");
    assert(a.err_arg == "c");
  }
  // Флаги собираются все вместе, в любом порядке.
  {
    Args a = parse({"lhctl", "--json", "pull", "org/repo",
                    "--yes", "--no-companions", "--raw", "-w", "--force",
                    "--pin-only", "--all", "--token", "t", "--port", "8000"});
    assert(!a.failed());
    assert(a.json && a.yes && a.no_companions && a.raw && a.watch && a.force);
    assert(a.pin_only && a.all_builds);
    assert(a.token == "t" && a.port == 8000);
    assert(a.cmd == "pull" && a.arg == "org/repo" && a.arg2.empty());
  }
  // Окружение даёт умолчания; аргументы его перекрывают.
  {
    Args a = parse({"lhctl", "status"}, "8001", "env-token");
    assert(a.port == 8001 && a.token == "env-token");
    Args b = parse({"lhctl", "--port", "8002", "status"}, "8001", "env-token");
    assert(b.port == 8002 && b.token == "env-token");
    // Мусор в окружении игнорируется (порт вне диапазона — умолчание).
    Args c = parse({"lhctl"}, "0", "");
    assert(c.port == 7331 && c.token.empty());
  }

  std::puts("cli_args_test: ok");
  return 0;
}
