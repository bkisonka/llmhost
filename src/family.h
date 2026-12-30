// Дескриптор семьи движков — универсальная приёмка по декларации. Стратегия
// (владелец, 20.12.2026): llmhost — универсальная оболочка для любых движков
// и моделей; llama.cpp — первый частный случай. Семья описывается данными:
// манифест, грамматика контейнера, шаблон спавна, готовность, карта метрик,
// диапазон портов, режим установки. Два режима исполнения:
//   native     — существующий код семьи (llama, sd) привязывается дескриптором,
//                не переписывается: планер и лестница — их зона;
//   descriptor — исполняется общим рантаймом family_runtime: движок №4,
//                вписывающийся в контракт, добавляется JSON-файлом семьи без
//                единой строки C++.
// Встроенные дескрипторы — llama/sd/anorthite; файлы <app_dir>/families/*.json
// добавляют descriptor-семьи поверх. Валидация fail-closed: битый или неполный
// файл — отказ с причиной, семья не регистрируется; файл не может объявить
// impl: native (нативные пути — только встроенные).
#pragma once

#include "ports.h"
#include "util.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace lh::family {

namespace fs = std::filesystem;

enum class Impl { Native, Descriptor };
enum class Placement { Planned, Self }; // Planned — планер/лестница; Self — движок сам
enum class ApiFlavor { OpenAI, Images };
enum class VersionMode { Interrogate, File }; // допрос бинарника | файл VERSION в стадии

// Грамматика контейнера модели. part_style: "" — частей нет; "gguf" —
// llama.cpp «base-00001-of-00003»; "dash2" — «NAME-01.basalt», двухзначный
// хвост после дефиса. facts_parser: "" | "gguf" | "basalt" | "image" —
// кто даёт факты (modelfacts.h).
struct Container {
  std::string trunk_ext;   // ".gguf", ".basalt"; пусто — раскладка не файловая (image)
  std::string part_style;
  std::string facts_parser;
  bool companions = false; // есть ли спутники ствола (llama: mtp/mmproj/dflash)
};

// Шаблон argv спавна: элементы с подстановками {model}, {port}, {host},
// {api_key}, {max_context} заменяются точно; без подстановок — копируются.
// Карта ({gpu}) в шаблон не входит: закрепление карты — окружением
// CUDA_VISIBLE_DEVICES, которое рантайм ставит сам.
struct SpawnTpl {
  std::vector<std::string> argv;
};

// Карта метрик ребёнка: префикс серий Prometheus и имена гейджей (с ярлыками —
// совпадение по началу строки) для фактов формы. Пустой префикс — метрик нет.
struct MetricsMap {
  std::string path = "/metrics"; // путь опроса (basalt: «/metrics?format=prometheus»)
  std::string prefix;
  std::string kv_bytes;
  std::string experts_ram;
  std::string queue_depth;
};

// Пак официального каталога семьи: репозиторий на Hugging Face и человеческий
// лейбл. Данные для каталога клиента: выбор движка → выбор пака → смета →
// загрузка (kind = id семьи). Пустой каталог — семье нечего предлагать.
struct CatalogEntry {
  std::string repo;  // "org/repo"
  std::string label; // «Qwen4-35B-A3B»
};

// Проверка значения по правилу настройки (одна на проект: маршрут
// family-setting и рантайм спавна судят одинаково). Правило: «enum:a,b,c»,
// «int:lo..hi», «float:lo..hi», «str» — непустая строка, «switch» —
// «on»/«off» (флаг без значения: «on» ставит флаг, «off»/пусто — нет).
static bool setting_value_ok(const std::string& rule,
                             const std::string& value) {
  // «-» — маркер подавления: секция модели просит флаг НЕ передавать,
  // даже когда у дескриптора есть умолчание (модели семьи с разными
  // наборами флагов: gemma4 не знает --kv-resident qwen4exp-формы)
  if (value == "-") return true;
  if (rule == "switch")
    return value == "on" || value == "off" || value.empty() ||
           value == "dynamic";   // унаследованное значение эпохи питона
  if (rule.rfind("enum:", 0) == 0) {
    std::string list = rule.substr(5);
    for (size_t p = 0; p <= list.size();) {
      size_t comma = list.find(',', p);
      std::string one = list.substr(p, comma == std::string::npos
                                           ? std::string::npos
                                           : comma - p);
      if (one == value) return true;
      if (comma == std::string::npos) break;
      p = comma + 1;
    }
    return false;
  }
  if (rule.rfind("int:", 0) == 0) {
    try {
      long long v = std::stoll(value);
      const std::string rng = rule.substr(4);
      size_t dots = rng.find("..");
      return v >= std::stoll(rng.substr(0, dots)) &&
             v <= std::stoll(rng.substr(dots + 2));
    } catch (...) {
      return false;
    }
  }
  if (rule.rfind("float:", 0) == 0) {
    try {
      double v = std::stod(value);
      const std::string rng = rule.substr(6);
      size_t dots = rng.find("..");
      return v >= std::stod(rng.substr(0, dots)) &&
             v <= std::stod(rng.substr(dots + 2));
    } catch (...) {
      return false;
    }
  }
  if (rule == "str") {
    if (value.empty()) return false;
    for (char c : value)
      if ((unsigned char)c < 0x20) return false;
    return true;
  }
  return false;
}

struct FamilyDesc {
  std::string id;                // "llama" | "sd" | "anorthite" | …
  Impl impl = Impl::Descriptor;
  std::string manifest_name;     // "manifest.json" | "manifest-sd.json" | …
  std::string dir_name;          // "" — каталог engine/<id>; непустой — имя каталога
                                 // движка-артефакта исходного проекта (anorthite: "basalt")
  std::string id_prefix;         // "", "img-", "b-" — префикс id моделей в /v1
  Container container;
  SpawnTpl spawn;
  std::string health_path;       // "/health", "/" — путь готовности
  std::string health_ready_field; // поле JSON готовности; пусто — «200 = готов»
  std::string health_ready_value; // "" — поле истинно (boolean); иначе сравнение строки
  MetricsMap metrics;
  ApiFlavor api = ApiFlavor::OpenAI;
  Placement placement = Placement::Self;
  int port_lo = 0, port_hi = 0;
  VersionMode version_mode = VersionMode::Interrogate;
  // Контекст без значения в карточке модели: 0 — флага нет, действует
  // умолчание движка (как у оракула basalt); у семьи — только измеренная
  // форма, не «удобное» число.
  uint64_t default_context = 32768;
  std::string upstream_repo;       // «org/repo» на GitHub — автодетект свежей версии
  // Настройки семьи, живущие в карточке модели (секция llmhost.conf): имя →
  // спецификация {флаг спавна, правило значения, умолчание}. Правило:
  // «enum:a,b,c» или «int:lo..hi» или «float:lo..hi». Рантайм при спавне
  // добавляет «флаг значение» для каждой настройки: из запроса или карточки,
  // пусто — умолчание, нет умолчания — флага нет (умолчание движка).
  // Умолчание — общая настройка: пак, чья архитектура флага не знает, его не
  // получает; значение карточки — настройка самого пака: чужой флаг — отказ
  // до старта движка (правило оракула, append_setting_flags). Валидация — по
  // правилу.
  struct SettingSpec {
    std::string flag;
    std::string rule;
    std::string def;
    // Настройка доходит до движка; false — настройка серверной обёртки
    // (basalt: «--reasoning-effort», «--reasoning-budget-tokens» — их ведёт
    // питоновский сервер, движок их не знает): нативная проба их не посылает.
    bool engine = true;
  };
  std::map<std::string, SettingSpec> settings;

  std::string version_arg;       // аргумент допроса версии ("--version")
  // Сухая проба: флаг, которым движок печатает план размещения без загрузки
  // (basalt: «--gpu-plan»); пусто — проб у семьи нет, маршрут отвечает 404.
  // probe_reclaim — флаг учёта занятой памяти как свободной (basalt:
  // «--plan-reclaim-mib» со значением «0:<МиБ>»: внутри пробы карта видна
  // одна, номер 0); пусто — проба отвечает на вопрос «влезет сейчас» без
  // поправки на своего резидента.
  std::string probe_arg;
  std::string probe_reclaim_arg;
  // Проба — нативный CLI самого бинаря движка («--model X … --gpu-plan»), а
  // не серверная обёртка: шаблон спавна ведёт в обёртку (basalt: «serve»
  // exec'ает питоновский сервер), план печатается до всякого слушателя —
  // порт и ключ пробе не нужны. Настройки идут с фильтром engine (см.
  // SettingSpec). false — argv пробы строится из шаблона спавна, как спавн.
  bool probe_native = false;
  // Флаг ветки сервинга в нативной пробе (basalt: «--serve»): без него
  // движок планирует чистый dry-run — резидентные эксперты пакета и частичный
  // KV пропадают из раскладки, вердикт судит не тот мир, что получит ребёнок.
  // Питоновский путь ставил его сам («--serve» в print_gpu_plan); в нативной
  // пробе флаг заявляет дескриптор. Пусто — флага нет.
  std::string probe_serve_arg;
  // Официальные паки семьи (каталог клиента): репозиторий + лейбл.
  std::vector<CatalogEntry> catalog;
  // Допустимые префиксы адресов ассетов — урок llama-манифеста: правка
  // манифеста рядом с бинарником не должна уметь послать скачивание+исполнение
  // бинарника на чужой хост. URL ассета обязан начинаться с одного из них.
  // Пусто — установка descriptor-семьи запрещена. У basalt их два: релизы
  // исходного проекта (сток) и релизы llmhost (производный ассет).
  std::vector<std::string> asset_prefixes;
};

// --- Встроенные дескрипторы -------------------------------------------------

inline FamilyDesc llama_desc() {
  FamilyDesc f;
  f.id = "llama";
  f.impl = Impl::Native;
  f.manifest_name = "manifest.json";
  f.id_prefix = "";
  f.container.trunk_ext = ".gguf";
  f.container.part_style = "gguf";
  f.container.facts_parser = "gguf";
  f.container.companions = true;
  f.spawn.argv = {"llama-server"};
  f.health_path = "/health";
  f.health_ready_field = "status";
  f.health_ready_value = "ok";
  f.metrics.prefix = "llamacpp:";
  f.api = ApiFlavor::OpenAI;
  f.placement = Placement::Planned;
  f.port_lo = ports::kLlamaLo;
  f.port_hi = ports::kLlamaHi;
  f.version_mode = VersionMode::Interrogate;
  f.version_arg = "--version";
  return f;
}

inline FamilyDesc sd_desc() {
  FamilyDesc f;
  f.id = "sd";
  f.impl = Impl::Native;
  f.manifest_name = "manifest-sd.json";
  f.id_prefix = "img-";
  f.container.trunk_ext = ""; // раскладка слотами, не стволом
  f.container.facts_parser = "image";
  f.spawn.argv = {"sd-server"};
  f.health_path = "/";
  f.health_ready_field = ""; // 200 = готов
  f.metrics.prefix = "";
  f.api = ApiFlavor::Images;
  f.placement = Placement::Self;
  f.port_lo = ports::kImageLo;
  f.port_hi = ports::kImageHi;
  f.version_mode = VersionMode::File;
  return f;
}

inline FamilyDesc anorthite_desc() {
  FamilyDesc f;
  f.id = "anorthite";
  f.impl = Impl::Descriptor;
  f.manifest_name = "manifest-anorthite.json";
  f.dir_name = "basalt";   // каталог engine/basalt и бинарь — артефакты исходного проекта
  f.id_prefix = "b-";              // модели basalt — префикс моделей не переименовывается
  f.container.trunk_ext = ".basalt";   // формат контейнера исходного проекта — имя артефакта
  f.container.part_style = "dash2";
  f.container.facts_parser = "basalt"; // парсер формата контейнера .basalt — имя формата
  f.container.companions = false;
  // Контекст в шаблоне не задан: флаг --max-context собирает рантайм в одном
  // месте для обеих веток спавна — только когда его назвала карточка модели
  // или умолчание семьи; иначе действует умолчание движка.
  f.spawn.argv = {"basalt", "serve",
                  "--model", "{model}",
                  "--host", "{host}",
                  "--port", "{port}",
                  "--api-key", "{api_key}",
                  "--idle-unload", "0"};
  f.health_path = "/health";
  f.health_ready_field = "loaded";
  f.health_ready_value = "true";
  f.metrics.path = "/metrics?format=prometheus";
  f.metrics.prefix = "basalt:";
  f.metrics.kv_bytes = "basalt_gpu_memory_part_bytes{part=\"kv\"}";
  f.metrics.experts_ram = "basalt_ram_experts_bytes";
  f.metrics.queue_depth = "basalt_requests_running";
  f.api = ApiFlavor::OpenAI;
  f.placement = Placement::Self;
  f.port_lo = ports::kDescriptorLo;
  f.port_hi = ports::kDescriptorHi;
  f.version_mode = VersionMode::Interrogate;
  f.version_arg = "--version";
  f.probe_arg = "--gpu-plan";
  f.probe_reclaim_arg = "--plan-reclaim-mib";
  // План — нативный режим бинаря («--gpu-plan» печатает JSON без слушателя):
  // проба в бинарь напрямую, мимо питоновской обёртки «serve»; «--serve» —
  // план в ветке сервинга (раскладка ребёнка), без него dry-run судит другой
  // мир (резидентов экспертов нет).
  f.probe_native = true;
  f.probe_serve_arg = "--serve";
  // D4: пайповый транспорт — питон из пути загрузки; uv sync не нужен
  // (в ассете serve/ остаётся для апстрим-UX и golden-оракула, демон его
  // не запускает). true возвращает обёртку (fallback-путь).
  // Три хоста ассетов: сток — релизы исходного проекта; производный ассет
  // (порт старых карт и линия v0.12.0) — релизы репозитория anorthite;
  // релизы llmhost — сборки прошлых выпусков (0.9.0-beta).
  f.asset_prefixes = {"https://github.com/jesdga95/basalt/releases/",
                      "https://github.com/bkisonka/anorthite/releases/",
                      "https://github.com/bkisonka/llmhost/releases/"};
  f.upstream_repo = "jesdga95/basalt";
  // Per-model настройки basalt (docs/configuration: per-model keys). Умолчаний
  // у семейства нет — умолчания движка, как у оракула: «форма 1M» Qwen4-35B-A3B
  // (--kv nvfp4, --kv-resident 0, контекст 1M) — измерение одного пака и живёт
  // в его карточке, не в дескрипторе; с семейным умолчанием она ломала каждый
  // пак иной архитектуры (--kv-resident знают только qwen4exp, qwen35, qwen35moe;
  // у Gemma-4 и Muse-Glimmer кэш в видеопамяти, и 1M не помещается).
  // Флаги у движка объявлены по архитектурам (data/flags.toml движка): значение
  // карточки, которого архитектура пака не знает, — отказ до старта движка;
  // умолчание дескриптора (если появится) паку-«незнайке» не едет.
  // Настройки серверной обёртки (движок их не знает) — в нативную пробу
  // не едут (engine = false); думание ведёт питоновский сервер, у движка
  // свои кнопки think_temp/think_close.
  f.settings["reasoning-effort"] = {"--reasoning-effort",
                                    "enum:none,low,medium,high,xhigh,max", "",
                                    false};
  // Верификация контейнера при загрузке: auto — sidecar-вердикт (хеш один
  // раз на версию пака, «.verified» рядом), full — хешировать несмотря на
  // вердикт (перестроить его), skip — этот запуск без хеша (на доверии
  // whole-file SHA загрузчика). Пусто — флага нет (движок сам в auto);
  // явный флаг сломал бы движки строки lh1, которые его не знают.
  f.settings["verification"] = {"--digest-check", "enum:auto,full,skip",
                                ""};
  // Форматы KV — объединение форматов всех архитектур движка (документация
  // --kv): k8v4 есть только у Qwen4-35B-A3B/Flash-Next, fp8 — у Gemma 4,
  // DeepSeek, Mistral и других, f32 — у Hy4-flash. Значение для конкретного
  // пака судит движок при загрузке (проба флагов видит только имя).
  f.settings["kv"] = {"--kv", "enum:fp16,fp8,int8,nvfp4,k8v4,k8v5,f32", ""};
  f.settings["kv-resident"] = {"--kv-resident", "int:0..2097152", ""};
  f.settings["spec"] = {"--spec", "int:0..32", ""};
  f.settings["drafter"] = {"--drafter", "enum:dmtp,dflash2", ""};
  f.settings["resident-budget-gib"] = {"--resident-budget-gib", "int:0..512", ""};
  f.settings["expert-cache"] = {"--expert-cache", "int:0..1048576", ""};
  f.settings["vram-reserve-mib"] = {"--vram-reserve-mib", "int:0..65536", ""};
  f.settings["mtp-max-t"] = {"--mtp-max-t", "int:0..64", ""};
  f.settings["reasoning-budget-tokens"] = {"--reasoning-budget-tokens",
                                           "int:0..1000000", "", false};
  f.settings["thinking-temperature"] = {"--thinking-temperature",
                                        "float:0..2", ""};
  // Мульти-GPU: список карт («1,0» — main первым) или «all». Списком больше
  // одной карты рантайм НЕ ставит CUDA_VISIBLE_DEVICES — basalt видит все
  // карты в нумерации nvidia-smi и раскладывает сам (peer/split/pool через
  // gpu-mode). Одна карта — прежняя изоляция CVD по UUID.
  f.settings["gpu"] = {"--gpu", "str", ""};
  f.settings["gpu-mode"] = {"--gpu-mode", "enum:peer,split,pool", ""};
  f.settings["gpu-share"] = {"--gpu-share", "str", ""};
  // Lending VRAM: сегментированный кэш экспертов, POST /v1/vram жмёт его
  // под заданный резерв (переключатель — флаг без значения; сегмент —
  // обычная настройка МиБ).
  f.settings["vram-elastic"] = {"--vram-elastic", "switch", ""};
  f.settings["vram-segment-mib"] = {"--vram-segment-mib", "int:64..65536", ""};
  // Vision: веса лежат в контейнере пака (vision/mmproj) — движок читает их
  // на месте, отдельного проектора, как у llama (--mmproj), нет. Режим один:
  // динамическое кодирование в движке. Панель настроек и клавиша V
  // показывают настройку только пакам с vision-фактами (modelfacts) —
  // невизионному паку флага не обещаем.
  // --vision движка беззначный (режим один, кодирование в движке); секции
  // эпохи питона несут «dynamic» — переключатель принимает его как «on»
  // (setting_value_ok и append_setting_flags).
  f.settings["vision"] = {"--vision", "switch", ""};
  // Контекста по умолчанию у семьи нет: без значения в карточке модели движок
  // грузится со своим умолчанием (8192). Форма 1M (KV nvfp4, кэш в pinned
  // RAM) — карточка Qwen4-35B-A3B: у паков с кэшем в видеопамяти она не
  // помещается.
  f.default_context = 0;
  // Официальные паки — репозитории исходного проекта на Hugging Face
  // (docs/models basalt 0.10.0); лейбл — имя модели без хвоста «-Basalt».
  for (const char* name : {"Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Qwen3.8-27B",
                           "Qwen3.6-35B-A3B", "Gemma-4", "Hy4-flash",
                           "Inkling-2-Mini", "Mistral-5-Nano", "Muse-Glimmer-1.5",
                           "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1017"})
    f.catalog.push_back({"jesdga/" + std::string(name) + "-Basalt", name});
  return f;
}

// --- Валидация --------------------------------------------------------------

// Проверка дескриптора: возвращает false и пишет err при нарушении контракта.
// Общая для встроенных (самопроверка) и файловых (fail-closed приёмка).
inline bool validate(const FamilyDesc& f, std::string& err) {
  auto bad = [&](const std::string& why) { err = "семья «" + f.id + "»: " + why; return false; };
  if (f.id.empty()) return bad("пустой id");
  for (char c : f.id)
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'))
      return bad("id допускает [a-z0-9_]");
  if (f.manifest_name.empty()) return bad("пустое имя манифеста");
  for (char c : f.dir_name)
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'))
      return bad("dir_name допускает [a-z0-9_]");
  if (f.id_prefix.size() > 16) return bad("префикс id длиннее 16");
  for (char c : f.id_prefix)
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'))
      return bad("префикс id допускает [a-z0-9-]");
  if (!f.id_prefix.empty() && f.id_prefix.back() != '-')
    return bad("префикс id обязан кончаться «-»");
  if (f.spawn.argv.empty()) return bad("пустой шаблон спавна");
  if (f.health_path.empty() || f.health_path[0] != '/')
    return bad("путь готовности обязан начинаться с «/»");
  if (!f.health_ready_field.empty() && f.health_ready_value.size() > 64)
    return bad("ожидаемое значение готовности длиннее 64");
  if (f.port_lo <= 0 || f.port_hi <= f.port_lo || f.port_hi > 65535)
    return bad("диапазон портов не заполнен или неверен");
  if (f.version_mode == VersionMode::Interrogate && f.version_arg.empty())
    return bad("режим допроса версии без аргумента");
  if (f.impl == Impl::Descriptor) {
    if (f.asset_prefixes.empty())
      return bad("пустой asset_prefix — установка запрещена (fail-closed)");
    for (const std::string& p : f.asset_prefixes)
      if (p.rfind("https://", 0) != 0)
        return bad("asset_prefix обязан начинаться с https://");
  }
  return true;
}

// --- Подстановка шаблона спавна ----------------------------------------------

// Точная замена элементов с подстановками {model}, {port}, {host}, {api_key},
// {max_context}. Переменная без значения — отказ (шаблон недоопределён).
inline bool substitute_spawn(const FamilyDesc& f,
                             const std::map<std::string, std::string>& vars,
                             std::vector<std::string>& out, std::string& err) {
  static const char* kVars[] = {"model", "port", "host", "api_key", "max_context"};
  for (const std::string& raw : f.spawn.argv) {
    std::string item = raw;
    bool substituted = false;
    for (const char* v : kVars) {
      std::string key = std::string("{") + v + "}";
      if (item.find(key) == std::string::npos) continue;
      auto it = vars.find(v);
      if (it == vars.end() || it->second.empty()) {
        err = "семья «" + f.id + "»: шаблон спавна требует «" + v +
              "», значение не задано";
        return false;
      }
      item = replace_all(item, key, it->second);
      substituted = true;
    }
    (void)substituted;
    out.push_back(std::move(item));
  }
  return true;
}

// --- Файловые дескрипторы ----------------------------------------------------

// Ключи файлового дескриптора (families/*.json) — единый источник для
// парсера (load_file отвергает неизвестные поля), схемы
// docs/family.schema.json и её дрейф-гварда в family_test. Меняется
// список — правится и схема, тем же коммитом. «$schema» — мета-ключ
// редактора (стандартная привязка JSON-схемы); парсер значение игнорирует.
inline constexpr const char* kFileTopKeys[] = {
    "id", "impl", "manifest", "dir_name", "id_prefix", "container", "spawn", "health_path",
    "health_ready_field", "health_ready_value", "metrics", "api", "placement",
    "port_lo", "port_hi", "version_mode", "version_arg", "probe_arg",
    "probe_reclaim_arg", "probe_native", "probe_serve_arg",
    "asset_prefix",
    "asset_prefixes", "default_context", "settings", "upstream_repo",
    "catalog", "$schema"};
inline constexpr const char* kFileContainerKeys[] = {
    "trunk_ext", "part_style", "facts_parser", "companions"};
inline constexpr const char* kFileSpawnKeys[] = {"argv"};
inline constexpr const char* kFileMetricsKeys[] = {
    "path", "prefix", "kv_bytes", "experts_ram", "queue_depth"};

// Разбор JSON-файла семьи. Разрешены только поля дескриптора; impl обязан
// быть "descriptor" (native — только встроенные); контейнер обязателен.
inline bool load_file(const std::string& path, FamilyDesc& out, std::string& err) {
  std::string raw = read_small_file(path);
  if (raw.empty()) {
    err = "файл семьи не читается: " + path;
    return false;
  }
  FamilyDesc f;
  try {
    auto j = nlohmann::json::parse(raw);
    // Fail-closed по полям: неизвестный ключ — опечатка, которая иначе молча
    // ничего бы не делала (дескриптор задаёт поведение рантайма).
    auto reject_unknown = [&](const nlohmann::json& obj, const char* const* known,
                              size_t n, const char* zone) {
      for (auto it = obj.begin(); it != obj.end(); ++it) {
        bool ok = false;
        for (size_t k = 0; k < n; ++k)
          if (it.key() == known[k]) { ok = true; break; }
        if (!ok) {
          err = std::string("файл семьи: неизвестное поле «") + it.key() +
                "» в " + zone;
          return false;
        }
      }
      return true;
    };
    if (!reject_unknown(j, kFileTopKeys, sizeof(kFileTopKeys) / sizeof(*kFileTopKeys),
                        "корне")) return false;
    f.id = j.value("id", "");
    std::string impl = j.value("impl", "descriptor");
    if (impl != "descriptor") {
      err = "файл семьи «" + f.id + "»: impl «" + impl +
            "» запрещён — файл декларирует только descriptor-семьи";
      return false;
    }
    f.impl = Impl::Descriptor;
    f.manifest_name = j.value("manifest", "");
    f.id_prefix = j.value("id_prefix", "");
    f.dir_name = j.value("dir_name", "");
    if (j.contains("container")) {
      auto c = j.at("container");
      if (!reject_unknown(c, kFileContainerKeys,
                          sizeof(kFileContainerKeys) / sizeof(*kFileContainerKeys),
                          "container"))
        return false;
      f.container.trunk_ext = c.value("trunk_ext", "");
      f.container.part_style = c.value("part_style", "");
      f.container.facts_parser = c.value("facts_parser", "");
      f.container.companions = c.value("companions", false);
    }
    if (j.contains("spawn")) {
      auto s = j.at("spawn");
      if (!reject_unknown(s, kFileSpawnKeys,
                          sizeof(kFileSpawnKeys) / sizeof(*kFileSpawnKeys), "spawn"))
        return false;
      if (s.contains("argv"))
        for (auto& a : s.at("argv")) f.spawn.argv.push_back(a.get<std::string>());
    }
    f.health_path = j.value("health_path", "");
    f.health_ready_field = j.value("health_ready_field", "");
    f.health_ready_value = j.value("health_ready_value", "");
    if (j.contains("metrics")) {
      auto m = j.at("metrics");
      if (!reject_unknown(m, kFileMetricsKeys,
                          sizeof(kFileMetricsKeys) / sizeof(*kFileMetricsKeys),
                          "metrics"))
        return false;
      f.metrics.path = m.value("path", "/metrics");
      f.metrics.prefix = m.value("prefix", "");
      f.metrics.kv_bytes = m.value("kv_bytes", "");
      f.metrics.experts_ram = m.value("experts_ram", "");
      f.metrics.queue_depth = m.value("queue_depth", "");
    }
    std::string api = j.value("api", "openai");
    f.api = api == "images" ? ApiFlavor::Images : ApiFlavor::OpenAI;
    std::string placement = j.value("placement", "self");
    f.placement = placement == "planned" ? Placement::Planned : Placement::Self;
    f.port_lo = j.value("port_lo", 0);
    f.port_hi = j.value("port_hi", 0);
    std::string vm = j.value("version_mode", "interrogate");
    f.version_mode = vm == "file" ? VersionMode::File : VersionMode::Interrogate;
    f.version_arg = j.value("version_arg", "--version");
    f.probe_arg = j.value("probe_arg", "");
    f.probe_reclaim_arg = j.value("probe_reclaim_arg", "");
    f.probe_native = j.value("probe_native", false);
    f.probe_serve_arg = j.value("probe_serve_arg", "");
    // Префиксы хоста: массив «asset_prefixes» или одна строка
    // «asset_prefix» (старый вид файловых JSON).
    if (j.contains("asset_prefixes") && j["asset_prefixes"].is_array()) {
      for (auto& p : j["asset_prefixes"])
        if (p.is_string()) f.asset_prefixes.push_back(p.get<std::string>());
    } else if (j.contains("asset_prefix") && j["asset_prefix"].is_string())
      f.asset_prefixes.push_back(j["asset_prefix"].get<std::string>());
    f.upstream_repo = j.value("upstream_repo", "");
    f.default_context = j.value("default_context", (uint64_t)32768);
    if (j.contains("catalog") && j["catalog"].is_array())
      for (auto& e : j["catalog"]) {
        if (!e.is_object()) continue;
        CatalogEntry ce;
        ce.repo = e.value("repo", "");
        ce.label = e.value("label", "");
        if (!ce.repo.empty()) f.catalog.push_back(std::move(ce));
      }
    if (j.contains("settings") && j["settings"].is_object())
      for (auto it = j["settings"].begin(); it != j["settings"].end(); ++it)
        if (it.value().is_array() && it.value().size() >= 2) {
          FamilyDesc::SettingSpec s{it.value()[0].get<std::string>(),
                                    it.value()[1].get<std::string>(),
                                    it.value().size() > 2
                                        ? it.value()[2].get<std::string>()
                                        : std::string()};
          // Четвёртый элемент — «настройка движка»: false для настроек
          // серверной обёртки (нативная проба их не посылает).
          if (it.value().size() > 3 && it.value()[3].is_boolean())
            s.engine = it.value()[3].get<bool>();
          f.settings[it.key()] = std::move(s);
        }
  } catch (const std::exception& e) {
    err = "файл семьи «" + path + "» не разбирается: " + e.what();
    return false;
  }
  if (!validate(f, err)) return false;
  // Контейнер descriptor-семьи обязан быть файловым: без trunk_ext пуллу и
  // скану нечего искать, а «image-раскладка» — native-зона sd.
  if (f.container.trunk_ext.empty()) {
    err = "семья «" + f.id + "»: container.trunk_ext обязателен";
    return false;
  }
  out = std::move(f);
  return true;
}

// Все зарегистрированные семьи: встроенные + файловые из <app_dir>/families/.
// Битые файлы пропускаются с diag в журнал (молчаливое отсутствие хуже честного
// отказа, но одна битая семья не должна ронять остальные).
inline std::vector<FamilyDesc> all() {
  std::vector<FamilyDesc> out;
  out.push_back(llama_desc());
  out.push_back(sd_desc());
  out.push_back(anorthite_desc());
  std::string dir = (fs::path(app_dir()) / "families").string();
  std::error_code ec;
  if (!fs::exists(dir, ec)) return out;
  for (auto& e : fs::directory_iterator(dir, ec)) {
    if (!e.is_regular_file()) continue;
    std::string p = e.path().string();
    if (p.size() < 5 || p.substr(p.size() - 5) != ".json") continue;
    FamilyDesc f;
    std::string err;
    if (load_file(p, f, err)) {
      bool dup = false;
      for (auto& ex : out) dup = dup || ex.id == f.id;
      if (dup) {
        logf("family: файл «%s» дублирует id «%s» — пропущен", p.c_str(),
             f.id.c_str());
        continue;
      }
      // Пересечение диапазонов портов — коллизия спавнов на живой машине:
      // одна семья забрала бы порты другой.
      bool clash = false;
      for (auto& ex : out)
        clash = clash || (f.port_lo <= ex.port_hi && ex.port_lo <= f.port_hi);
      if (clash) {
        logf("family: файл «%s» пересекает диапазон портов занятой семьи — "
             "пропущен",
             p.c_str());
        continue;
      }
      out.push_back(std::move(f));
    } else {
      logf("family: файл «%s» отвергнут: %s", p.c_str(), err.c_str());
    }
  }
  return out;
}

// Семья по id (nullptr — не найдена). Файловые переопределяют встроенных
// не могут: дубликат id в файле пропускается на загрузке.
inline const FamilyDesc* find(const std::vector<FamilyDesc>& list,
                              const std::string& id) {
  for (const auto& f : list)
    if (f.id == id) return &f;
  return nullptr;
}

} // namespace lh::family
