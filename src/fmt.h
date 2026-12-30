// fmt.h — человекочитаемые величины и общие карточки для lhctl (CLI, watch
// и полноэкранный интерфейс). Header-only: разделяются между единицами
// трансляции lhctl.cpp и tui.cpp.
#pragma once

#include "i18n.h"
#include "termui.h"
#include "version.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <map>
#include <string>
#include <vector>
#include <vector>

namespace lh::fmt {

using lh::i18n::tr;

inline std::string human_bytes(uint64_t b) {
  char buf[32];
  if (b >= 1073741824ull)
    std::snprintf(buf, sizeof(buf), tr("%.1f ГБ"), b / 1073741824.0);
  else if (b >= 1048576ull)
    std::snprintf(buf, sizeof(buf), tr("%.0f МБ"), b / 1048576.0);
  else
    std::snprintf(buf, sizeof(buf), tr("%llu КБ"), (unsigned long long)(b / 1024));
  return buf;
}

inline std::string human_ctx(uint64_t ctx) {
  char buf[32];
  if (ctx >= 1024)
    std::snprintf(buf, sizeof(buf), tr("%lluК"), (unsigned long long)(ctx / 1024));
  else
    std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long)ctx);
  return buf;
}

inline std::string human_count(uint64_t n) {
  char buf[32];
  if (n >= 1000000)
    std::snprintf(buf, sizeof(buf), tr("%.1fМ"), n / 1000000.0);
  else if (n >= 1000)
    std::snprintf(buf, sizeof(buf), tr("%.0fК"), n / 1000.0);
  else
    std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long)n);
  return buf;
}

// Метка позиции сметы скачивания по kind из dry-run /v0/pull (llm: trunk |
// mtp | dflash | mmproj; image — слоты рецепта из таблицы kSlots image.h).
// Одна на клиентов (lhctl, TUI): смета печатается одним словарём.
inline std::string pull_kind_label(const std::string& kind) {
  if (kind == "pack") return tr("пак движка");
  if (kind == "packpart") return tr("часть пака");
  if (kind == "trunk") return tr("ствол");
  if (kind == "mtp") return tr("MTP-модуль");
  if (kind == "dflash") return tr("черновик DFlash2");
  if (kind == "mmproj" || kind == "llm_vision") return tr("проектор");
  if (kind == "diffusion_model") return tr("диффузия");
  if (kind == "llm") return tr("энкодер");
  if (kind == "tokenizer") return tr("токенизатор");
  if (kind == "vae") return "VAE";
  return kind;
}

// Дата замера «дд.мм» для карточек (год опускаем — карточка живёт в
// настоящем); 0/отрицательное — «нет замера», пустая строка.
inline std::string date_dm(double ts) {
  if (ts <= 0) return {};
  const std::time_t t = (std::time_t)ts;
  std::tm tmv{};
#ifdef _WIN32
  localtime_s(&tmv, &t);
#else
  localtime_r(&t, &tmv);
#endif
  char buf[32]; // %d не ограничен сверху — fortify требует худший случай
  std::snprintf(buf, sizeof(buf), "%02d.%02d", tmv.tm_mday, tmv.tm_mon + 1);
  return buf;
}

// Состояние модели одним цветным словом.
// «Модель в памяти» по записи /v0/models: router/harness дают state,
// классика — флаг loaded (state пуст). Канон одного предиката — раньше жил
// в пяти копиях tui.
inline bool state_loaded(const std::string& st, bool classic_loaded) {
  return st == "loaded" || (st.empty() && classic_loaded);
}

inline std::string state_cell(const std::string& st, bool failed, bool classic_loaded) {
  // Формулировки — как в меню трея Windows-версии.
  using namespace lh::ui;
  if (failed) return c::err(tr("(не загрузилась)"));
  if (st == "loaded" || (st.empty() && classic_loaded)) return c::ok(tr("(в памяти)"));
  if (st == "loading") return c::warn(tr("(грузится…)"));
  if (st == "error") return c::err(tr("(ошибка)"));
  if (st == "unloaded") return c::dim("—");
  if (st.empty()) return c::dim("—");
  return c::dim(st);
}

// Вложить таблицу в панель: рендер уже в ширину внутреннего поля рамки.
inline void panel_table(lh::ui::Panel& p, const lh::ui::Table& t) {
  std::string s = t.render(lh::ui::width() - 6);
  for (size_t pos = 0; pos < s.size();) {
    size_t nl = s.find('\n', pos);
    if (nl == std::string::npos) nl = s.size();
    std::string row = s.substr(pos, nl - pos);
    if (!row.empty()) p.line("  " + row);
    pos = nl + 1;
  }
}

// Карточка модели (show и интерфейс управления).
// Человекочитаемые пары из аргументов спавна ребёнка (/v0/status models[]
// .args): то, что планировщик решил, — в том виде, в каком поехало движку.
inline std::vector<std::pair<std::string, std::string>> slot_args_pairs(
    const nlohmann::json& args) {
  std::map<std::string, std::string> m;
  if (!args.is_array()) return {}; // не-массив в «args» — пусто, не type_error
  for (size_t i = 0; i + 1 < args.size(); ++i) {
    // get<std::string> на числе/null бросает type_error вне try — terminate
    // тула. Источник формально наш демон, но контракт JSON есть контракт.
    if (!args[i].is_string() || !args[i + 1].is_string()) continue;
    std::string k = args[i].get<std::string>();
    if (!k.empty() && k[0] == '-') m[k] = args[i + 1].get<std::string>();
  }
  const char* names[][2] = {
      {"-c", tr("контекст")}, {"-ngl", tr("слоёв на GPU")}, {"--n-cpu-moe", tr("блоков экспертов в RAM")},
      {"-ot", tr("тензоры вне GPU")}, {"-ctk", "KV K"}, {"-ctv", "KV V"},
      {"-fa", "FA"}, {"--moe-cache-mib", tr("кэш MoE, МиБ")},
      {"--moe-cache-cpu-share", tr("доля CPU-кэша")}, {"-t", tr("потоков")},
      {"--model-draft", tr("черновик")}, {"--spec-type", tr("тип спекуляции")},
      {"--spec-draft-n-max", tr("глубина черновика")},
      {"--gpu-layers-draft", tr("слоёв черновика на GPU")}, {"--device-draft", tr("черновик на карте")},
      {"--device", tr("устройство")},
      {"-ts", tr("сплит карт")}, {"--mmproj", tr("vision-проекция")}, {"-ub", "ubatch"},
      {"-np", tr("слотов parallel")}, {"--main-gpu", tr("дом-карта")},
  };
  std::vector<std::pair<std::string, std::string>> out;
  // Отсутствие -ctk/-ctv — не «нет данных», а несжатый кэш: движок без флага
  // аллоцирует f16. Раньше это читалось только по отсутствию пары.
  if (!m.count("-ctk") && !m.count("-ctv")) out.push_back({"KV", "f16"});
  for (auto& row : names) {
    auto it = m.find(row[0]);
    if (it != m.end()) out.push_back({row[1], it->second});
  }
  return out;
}

inline std::string render_show(const nlohmann::json& m) {
  using namespace lh::ui;
  // Карточка descriptor-семьи: gguf-строк (квант/слои/светофор/MTP/vision)
  // нет — семья, контекст из переопределения, части пака как спутники.
  if (const std::string fam = m.value("family", "llama"); fam != "llama") {
    Panel p(tr("Модель: ") + m.value("id", m.value("name", "?")));
    p.kv(tr("Семья"), fam);
    p.kv(tr("Файл"), m.value("path", "—"));
    p.kv(tr("Размер"), human_bytes(m.value("size", (uint64_t)0)));
    // Факты заголовка пака (modelfacts читает meta-секцию): те же строки,
    // что у gguf-карточки. Не читались — строки нет (пак не открывается).
    auto facts = m.value("facts", nlohmann::json::object());
    if (facts.is_object() && !facts.value("arch", std::string()).empty()) {
      std::string line = facts.value("arch", "?");
      if (const std::string q = m.value("quant", ""); !q.empty())
        line += tr("  ·  квант ") + q;
      p.kv(tr("Архитектура"), line);
    }
    if (int L = facts.value("layers", 0)) {
      std::string line = std::to_string(L);
      const int ex = facts.value("experts", 0), eu = facts.value("expert_used", 0);
      if (ex > 0)
        line += tr("  ·  экспертов ") + std::to_string(eu) + "/" +
                std::to_string(ex) + tr(" на токен");
      p.kv(tr("Слоёв"), line);
    }
    if (uint64_t cn = facts.value("ctx_native", (uint64_t)0))
      p.kv(tr("Контекст"), tr("до ") + human_ctx(cn) + tr(" токенов"));
    std::string cell =
        state_cell(m.value("state", ""), false, m.value("loaded", false));
    int gpu_i = m.value("gpu", -1);
    if (gpu_i >= 0) cell += c::dim(tr("  ·  карта ") + std::to_string(gpu_i));
    p.kv(tr("Состояние"), cell);
    if (auto form = m.value("form", nlohmann::json::object()); form.is_object())
      p.kv(tr("Форма"), tr("порт ") + std::to_string(form.value("port", 0)) +
                            c::dim(tr("  ·  окно контекста — из ручного ctx")));
    if (int octx = m.value("ctx_override", 0))
      p.kv(tr("Ручной ctx"), c::accent(std::to_string(octx)) +
                                 c::dim(tr("  ·  снять: lhctl ctx <модель> auto")));
    // Пер-модельная карта (main-gpu секции): ручной пин раскладки. Смена —
    // G в карточке.
    if (int ogpu = m.value("gpu_override", -1); ogpu >= 0)
      p.kv(tr("Карта"), c::accent(std::to_string(ogpu)) +
                            c::dim(tr("  ·  снять: G или lhctl gpu <модель> auto")));
    // Спекуляция: spec — черновик basalt (число черновиковых токенов);
    // 0 выключает, пусто — умолчание движка. Смена — N в карточке.
    {
      const std::string sp = m.value("spec_setting", "");
      std::string cell = sp.empty() ? c::accent(tr("auto")) +
                                            c::dim(tr("  ·  решает движок"))
                                    : c::accent(sp);
      if (sp == "0") cell = c::accent(tr("off")) + c::dim(tr("  ·  спекуляция выключена"));
      cell += c::dim(tr("  ·  сменить: N в карточке"));
      p.kv(tr("Спекуляция"), cell);
    }
    // Thinking: тот же блок, что у llama — think_mode для basalt честный
    // (reasoning-effort none → off), переключение — T в карточке.
    {
      const std::string to = m.value("think_override", "");
      const std::string tm = m.value("think_mode", "auto");
      std::string think;
      if (tm == "off")
        think = c::accent("off") +
                c::dim(tr("  ·  без рассуждений  ·  вернуть: T (lhctl thinking <модель> auto)"));
      else
        think = c::accent("auto") +
                c::dim(tr("  ·  решает движок по шаблону  ·  выключить: T (lhctl thinking <модель> off)"));
      if (!to.empty()) think += c::dim(tr("  ·  переопределение секции"));
      p.kv("Thinking", think);
    }
    // Vision-часть пака: включается настройкой vision семьи (панель S или
    // клавиша V); настройка гейтится этим же фактом.
    if (facts.is_object() && facts.value("vision", false))
      p.kv("Vision", c::accent(tr("есть в паке")) +
                         c::dim(tr("  ·  включение: V или vision = dynamic")));
    // Настройки семьи — из дескриптора (динамика: файловая семья со своими
    // ключами подхватывается сама). Избранные (spec/KV/thinking) показаны
    // выше; здесь — все заданные секцией значения, панель правки — S.
    if (auto st = m.value("settings", nlohmann::json::object()); st.is_object()) {
      if (st.contains("kv")) {
        const auto kv = st["kv"];
        const std::string v = kv.value("value", ""), d = kv.value("default", "");
        std::string cell = v.empty() ? c::accent("auto") +
                                             c::dim(tr("  ·  умолчание движка: ") + d)
                                      : c::accent(v) +
                                            c::dim(tr("  ·  секция модели"));
        p.kv("KV", cell);
      }
      int set_n = 0;
      for (auto it = st.begin(); it != st.end(); ++it) {
        if (it.key() == "spec" || it.key() == "kv" ||
            it.key() == "reasoning-effort")
          continue;
        const std::string v = it.value().value("value", "");
        if (v.empty()) continue;
        p.kv(it.key(), c::accent(v) +
                           c::dim(tr("  ·  секция модели  ·  изменить: S в карточке")));
        ++set_n;
      }
      if (set_n == 0)
        p.kv(tr("Настройки"), c::dim(tr("значения по умолчанию  ·  панель правки: S в карточке")));
    }
    p.kv(tr("Спутники"), human_bytes(m.value("companions_bytes", (uint64_t)0)) +
                             c::dim(tr("  ·  части пака, удаляются вместе")));
    return p.render();
  }
  Panel p(tr("Модель: ") + m.value("id", m.value("name", "?")));
  p.kv(tr("Имя"), m.value("name", "—"));
  p.kv(tr("Файл"), m.value("path", "—"));
  p.kv(tr("Размер"), human_bytes(m.value("size", (uint64_t)0)));
  p.kv(tr("Архитектура"), m.value("arch", "?") + tr("  ·  квант ") + m.value("quant", "?"));
  if (m.value("n_layers", 0)) p.kv(tr("Слоёв"), std::to_string(m.value("n_layers", 0)));
  if (m.value("n_ctx_train", (uint64_t)0))
    p.kv(tr("Контекст"), tr("до ") + human_ctx(m.value("n_ctx_train", (uint64_t)0)) + tr(" токенов"));
  std::string st = m.value("state", "");
  if (!st.empty() || m.value("loaded", false)) {
    std::string cell = state_cell(st, m.value("failed", false), m.value("loaded", false));
    int gpu_i = m.value("gpu", -1);
    if (gpu_i >= 0) cell += c::dim(tr("  ·  карта ") + std::to_string(gpu_i));
    p.kv(tr("Состояние"), cell);
  }
  auto fit = m.value("fit", nlohmann::json::object());
  if (!fit.is_null() && fit.value("ctx", (uint64_t)0)) {
    std::string plan = human_ctx(fit.value("ctx", (uint64_t)0));
    if (fit.value("max_ctx", (uint64_t)0))
      plan += c::dim(tr(" (потолок ") + human_ctx(fit.value("max_ctx", (uint64_t)0)) + ")");
    if (!fit.value("fits", false)) plan = c::warn(plan + tr(" — не влезает"));
    p.kv(tr("План VRAM"), human_bytes(fit.value("vram_needed", (uint64_t)0)) +
                          c::dim(" · ctx ") + plan);
  }
  if (int octx = m.value("ctx_override", 0))
    p.kv(tr("Ручной ctx"), c::accent(std::to_string(octx)) +
                           c::dim(tr("  ·  снять: lhctl ctx <модель> auto")));
  if (int ogpu = m.value("gpu_override", -1); ogpu >= 0)
    p.kv(tr("Карта"), c::accent(std::to_string(ogpu)) +
                          c::dim(tr("  ·  снять: G или lhctl gpu <модель> auto")));
  const std::string mo = m.value("mtp_mode", "");
  if (!mo.empty()) {
    const std::string ovr = m.value("mtp_override", "");
    p.kv("MTP", c::accent(mo) +
                    (ovr.empty() ? c::dim(tr("  ·  глобальный [general]"))
                                 : c::dim(tr("  ·  переопределение секции")) +
                                       c::dim(tr("  ·  сменить: M в карточке"))));
  }
  // Vision-режим карточки: mmproj — проекция, которая прицепится (пусто —
  // выключено или не найдено); переключение — V в карточке / lhctl vision.
  {
    const std::string vo = m.value("vision_mode", "auto");
    const std::string vm = m.value("mmproj", "");
    const bool ovr = !m.value("vision_override", "").empty();
    std::string cell;
    if (vo == "off")
      cell = c::accent("off") + c::dim(tr("  ·  без --mmproj  ·  включить: V (lhctl vision <модель> auto)"));
    else if (!vm.empty())
      cell = c::accent("auto") + c::dim("  ·  «" + vm.substr(vm.find_last_of("/\\") + 1) +
                                        tr("»  ·  выключить: V (lhctl vision <модель> off)"));
    else
      cell = c::accent("auto") + c::dim(tr("  ·  проекций рядом нет"));
    if (ovr) cell += c::dim(tr("  ·  переопределение секции"));
    p.kv("Vision", cell);
  }
  // Thinking-режим карточки: auto — движок сам детектит по шаблону;
  // off/on — форс --reasoning; переключение — T в карточке / lhctl thinking.
  {
    const std::string to = m.value("think_override", "");
    const std::string tm = m.value("think_mode", "auto");
    std::string cell;
    if (tm == "off")
      cell = c::accent("off") +
             c::dim(tr("  ·  без рассуждений  ·  вернуть: T (lhctl thinking <модель> auto)"));
    else if (tm == "on")
      cell = c::accent("on") +
             c::dim(tr("  ·  форс --reasoning on  ·  выключить: T (lhctl thinking <модель> off)"));
    else
      cell = c::accent("auto") +
             c::dim(tr("  ·  решает движок по шаблону  ·  выключить: T (lhctl thinking <модель> off)"));
    if (!to.empty()) cell += c::dim(tr("  ·  переопределение секции"));
    p.kv("Thinking", cell);
  }
  // Фиделити-контракт precision-first: on — KV f16 (если cache-type не задан),
  // thinking on, окно простоя ×2; переключение — P в карточке / lhctl precision.
  {
    const bool pf = m.value("precision", false);
    std::string cell =
        pf ? c::accent("on") +
                 c::dim(tr("  ·  KV f16, thinking on, окно простоя ×2  ·  выключить: P "
                           "(lhctl precision <модель> off)"))
           : c::accent("off") +
                 c::dim(tr("  ·  обычный режим  ·  включить: P (lhctl precision "
                           "<модель> on)"));
    p.kv("Precision", cell);
  }
  if (m.value("embedding", false)) p.kv(tr("Эмбеддер"), c::ok(tr("да (/v1/embeddings)")));
  // Класс KV карточки: ручной cache-type секции либо политика планировщика
  // (precision-first форсит f16 при спавне). Переключение — lhctl cache-type;
  // сильнее и контракта, и раскладок.
  {
    const std::string ct = m.value("cache_type", "auto");
    const std::string ovr = m.value("cache_type_override", "");
    std::string cell;
    if (ct == "f16")
      cell = c::accent("f16") +
             c::dim(tr("  ·  без сжатия  ·  снять: lhctl cache-type <модель> auto"));
    else if (ct == "q8_0" || ct == "q4_0")
      cell = c::accent(ct) +
             c::dim(tr("  ·  сжатый кэш  ·  снять: lhctl cache-type <модель> auto"));
    else
      cell = c::accent(tr("auto")) +
             c::dim(tr("  ·  решает планировщик: q8_0, когда f16 не даёт потолок"));
    if (!ovr.empty()) cell += c::dim(tr("  ·  переопределение секции"));
    p.kv("KV", cell);
  }
  // Глубина черновика: переопределение секции либо решает автоподбор; в
  // скобках — что поедет движку при следующей загрузке (ручное → найденная
  // автоподбором → [general]; 0 — флага не будет вовсе).
  if (m.contains("draft_n_max_override") && m["draft_n_max_override"].is_string()) {
    const std::string dov = m.value("draft_n_max_override", std::string());
    const int eff = m.value("draft_n_max", 0);
    std::string cell;
    if (!dov.empty())
      cell = c::accent(dov) + c::dim(tr("  ·  переопределение — снять: draft-n-max auto"));
    else
      cell = c::accent(tr("auto")) +
             c::dim(tr("  ·  решает автоподбор (найденная → [general] draft-n-max)"));
    if (eff > 0) cell += c::dim("  ·  " + std::to_string(eff));
    p.kv(tr("Глубина черновика"), cell);
  }
  // Форма фактического спавна (поле form из /v0/models): что реально поехало
  // ребёнку после лестницы — иначе форма читалась только сырым argv.
  if (m.contains("form") && m["form"].is_object()) {
    const nlohmann::json& f = m["form"];
    const std::string kv = f.value("kv", "?");
    // FA честный: флаг выдан — «+ FA»; не выдан — «FA авто» (движок с
    // дефолтом -fa auto решает сам, на CUDA это FA включённый); режим не
    // известен (старые записи) — прежнее «без FA».
    std::string fa_part;
    if (f.value("fa", false))
      fa_part = " + FA";
    else if (f.value("fa_mode", std::string()) == "auto")
      fa_part = tr("  ·  FA авто");
    else
      fa_part = tr("  ·  без FA");
    std::string cell = c::accent(kv) + c::dim(fa_part);
    const std::string ex = f.value("experts", "gpu");
    const int layers = f.value("layers", 0), ncmoe = f.value("ncmoe", 0);
    if (ex == "cpu")
      cell += c::dim(tr("  ·  эксперты в RAM"));
    else if (ex == "split")
      cell += c::dim(tr("  ·  экспертов в RAM ") + std::to_string(ncmoe) + "/" +
                     std::to_string(layers));
    else
      cell += c::dim(tr("  ·  эксперты на GPU"));
    if (int cache = f.value("moe_cache_mib", 0); cache > 0)
      cell += c::dim(tr("  ·  кэш MoE ") + std::to_string(cache) + tr(" МиБ"));
    cell += c::dim("  ·  ctx " + human_ctx((uint64_t)f.value("ctx", 0)));
    cell += c::dim("  ·  ngl " + std::to_string(f.value("ngl", 0)));
    const std::string dr = f.value("draft", "");
    if (!dr.empty()) cell += c::dim(tr("  ·  черновик ") + dr);
    if (int dn = f.value("draft_n_max", 0); dn > 0)
      cell += c::dim(tr("  ·  глубина ") + std::to_string(dn));
    p.kv(tr("Форма"), cell);
  }
  // Качество формы: последний скор суита.
  if (m.contains("quality") && m["quality"].is_object()) {
    const nlohmann::json& q = m["quality"];
    auto cell_pct = [&](const char* k) -> std::string {
      if (!q.contains(k) || !q[k].is_number()) return {};
      char b[16];
      std::snprintf(b, sizeof b, "%d%%", (int)std::lround(q[k].get<double>() * 100));
      return b;
    };
    std::string cell;
    auto add = [&](const std::string& s) {
      if (!cell.empty()) cell += c::dim(" · ");
      cell += s;
    };
    if (auto v = cell_pct("needle"); !v.empty()) add(std::string(tr("извлечение ")) + v);
    if (auto v = cell_pct("tools"); !v.empty()) add(std::string(tr("тул-вызовы ")) + v);
    if (auto v = cell_pct("code"); !v.empty()) add(std::string(tr("код ")) + v);
    if (auto v = cell_pct("agree"); !v.empty()) add(std::string(tr("согласие ")) + v);
    if (!cell.empty()) {
      cell += c::dim(tr("  ·  прогонов ") + std::to_string(q.value("runs", 0)));
      p.kv(tr("Качество"), cell);
    }
  }
  // Чекпоинты: снимки слота на NVMe, restore
  // не потребляет; список — GET /v0/models/checkpoint?model=<id>.
  if (m.contains("checkpoints") && m["checkpoints"].is_object()) {
    const nlohmann::json& cp = m["checkpoints"];
    p.kv(tr("Чекпоинты"), c::accent(std::to_string(cp.value("count", 0))) +
                             c::dim(" · " + std::to_string(cp.value("mib", 0)) +
                                    tr(" МиБ  ·  restore: X-Llmhost-Restore")));
  }
  // Контур самоизмерения: здоровье петли —
  // осевшие формы, пара «кэш/база», локальность и вердикт сетки кэша MoE.
  // Ключ «loop» демон ставит только MoE-моделям с историей — остальным
  // строка не рисуется.
  if (m.contains("loop") && m["loop"].is_object()) {
    const nlohmann::json& lp = m["loop"];
    std::string cell = tr("форм: ") + std::to_string(lp.value("forms_measured", 0));
    if (lp.contains("pair") && lp["pair"].is_object()) {
      cell += c::dim(tr("  ·  пара ") + date_dm(lp["pair"].value("date", 0.0)) +
                     " ctx " +
                     human_ctx((uint64_t)lp["pair"].value("ctx", (uint64_t)0)));
    }
    if (double a = lp.value("locality_a", 0.0); a > 0.0) {
      char ab[16];
      std::snprintf(ab, sizeof ab, "%.2f", a);
      cell += c::dim("  ·  a=") + c::accent(ab);
    }
    if (lp.contains("grid_verdict") && lp["grid_verdict"].is_object()) {
      const nlohmann::json& gv = lp["grid_verdict"];
      const std::string kind = gv.value("kind", std::string());
      std::string vd;
      if (kind == "grid") {
        char eb[32];
        std::snprintf(eb, sizeof eb, tr("%.1f мс/ток"), gv.value("est_ms", 0.0));
        vd = gv.value("cache_mib", 0) > 0
                 ? std::to_string(gv.value("cache_mib", 0)) + tr(" МиБ, оц ") + eb
                 : std::string(tr("без кэша, оц ")) + eb;
      } else if (kind == "probe") {
        vd = tr("проба сетки");
      } else if (kind == "base") {
        vd = tr("замер базы");
      } else if (kind == "quality") {
        vd = tr("отставлено гейтом качества");
      }
      if (!vd.empty())
        cell += c::dim(tr("  ·  сетка ")) + c::accent(vd) +
                c::dim(" " + date_dm(gv.value("date", 0.0)));
    }
    p.kv(tr("Самоизмерение"), cell);
  }
  // Приём спекуляции постфактум: последний снимок счётчиков ребёнка
  // (stop_hslot пишет его при выгрузке). Живые счётчики — /v0/metrics.
  if (m.contains("spec") && m["spec"].is_object()) {
    const nlohmann::json& sp = m["spec"];
    const long long acc = sp.value("accepted", (long long)0);
    const long long dr = sp.value("draft", (long long)0);
    if (dr > 0) {
      char pb[16];
      std::snprintf(pb, sizeof pb, "%.0f%%", 100.0 * (double)acc / (double)dr);
      p.kv(tr("Приём спекуляции"),
           c::accent(std::to_string(acc) + " из " + std::to_string(dr) + " (" + pb + ")") +
               c::dim(" " + date_dm((double)sp.value("date", (long long)0))));
    }
  }
  return p.render();
}

// Панель движка (engine и интерфейс управления).
inline std::string render_engine(const nlohmann::json& j) {
  using namespace lh::ui;
  Panel p(tr("Движок llama.cpp"));
  p.kv(tr("Пин"), c::accent(j.value("release", "?")));
  // Итог проверки живости набора на этом пине (engine-history.json):
  // кто из [general] pin-etalon-models загрузился и декодирует, а кто
  // отказал и почему («unknown model architecture» — пину нужен наследник).
  // Факт, не блокировка: пин и загрузки этот итог не гейтит.
  if (j.contains("etalon") && j["etalon"].is_object()) {
    const nlohmann::json& e = j["etalon"];
    const nlohmann::json models = e.value("models", nlohmann::json::array());
    auto ids_of = [&](bool want_ok) {
      std::string s;
      for (auto& m : models)
        if (m.value("ok", false) == want_ok) {
          if (!s.empty()) s += ", ";
          s += m.value("id", "?");
        }
      return s;
    };
    const int ok = e.value("ok", 0), failed = e.value("failed", 0);
    std::string cell;
    if (ok > 0) cell += c::ok(tr("работают: ") + ids_of(true));
    if (failed > 0) {
      if (!cell.empty()) cell += c::dim("  ·  ");
      cell += c::err(tr("не работают: ") + ids_of(false));
      for (auto& m : models)
        if (!m.value("ok", false)) {
          std::string why = m.value("error", std::string());
          if (!why.empty()) cell += c::dim(" — " + why);
          break;
        }
    }
    cell += c::dim("  ·  " + date_dm((double)e.value("date", (long long)0)));
    p.kv(tr("Проверка"), cell);
  }
  p.kv(tr("Активная"), c::accent(j.value("active", "—")));
  if (!j.value("selected", "").empty())
    p.kv(tr("Выбрана"), c::accent(j.value("selected", "")) +
                        c::dim(tr("  ·  сбросить: lhctl engine use auto")));
  std::string st = j.value("state", "idle");
  if (st != "idle")
    p.kv(tr("Установка"), c::warn(st + " «" + j.value("build", "") + "»"));
  if (st == "downloading" || st == "extracting") {
    uint64_t done = j.value("done", (uint64_t)0), total = j.value("total", (uint64_t)0);
    double frac = total ? (double)done / (double)total : 0.0;
    p.kv(tr("Прогресс"), c::by_frac(frac, bar(frac, 20)) + "  " + human_bytes(done) +
                          c::dim(tr(" из ") + human_bytes(total)));
  }
  if (st == "error" && !j.value("error", "").empty())
    p.kv(tr("Ошибка"), c::err(j.value("error", "")));
  if (j.value("mismatch", false))
    p.line("  " + c::warn(
                   tr("⚠ пин и установленный движок расходятся — "
                      "«установлено» ниже показывает факт")));
  p.hr();
  Table t;
  t.col(tr("СБОРКА")).col(tr("РАЗМЕР"), Table::Right).col(tr("СТАТУС"));
  for (auto& b : j.value("builds", nlohmann::json::array())) {
    std::string status;
    if (b.value("installed", false)) {
      status = c::ok(tr("✓ установлена"));
      std::string rel = b.value("installed_release", "");
      if (!rel.empty())
        status += rel == j.value("release", "")
                      ? c::dim("  ·  " + rel)
                      : c::warn("  ·  " + rel + tr(" ≠ пин ") + j.value("release", ""));
      status += c::dim(b.value("pinned", false) ? tr("  ·  пиннута") : "");
    }
    else if (b.value("pinned", false))
      status = c::accent(tr("пиннута")) + c::dim(tr("  ·  не установлена"));
    else
      status = c::warn(tr("БЕЗ ПИНА"));
    if (b.value("id", "") == j.value("active", "") && !j.value("active", "").empty())
      status += c::dim(tr("  ← работает"));
    t.row({b.value("id", "?"), human_bytes(b.value("size", (uint64_t)0)), status});
  }
  panel_table(p, t);
  p.line("  " + c::dim(tr("установить: lhctl engine install <сборка>  ·  выбрать: lhctl engine use <сборка>")));
  p.line("  " + c::dim(tr("обновить пин: lhctl engine update")));
  return p.render();
}

// Строка прогресса скачивания: спиннер, имя, бар, проценты, скорость и ETA.
inline std::string download_line(const std::string& name, bool have_total, double frac,
                                 uint64_t done, uint64_t total, double speed_bps,
                                 const std::string& stage) {
  using namespace lh::ui;
  const int w = width();
  std::string stats;
  if (speed_bps > 1) {
    char sp[40];
    std::snprintf(sp, sizeof(sp), tr("%.1f МБ/с"), speed_bps / 1048576.0);
    stats = sp;
    if (have_total && frac < 1.0 && total > done) {
      double sec = (double)(total - done) / speed_bps;
      char eta[40];
      if (sec >= 60)
        std::snprintf(eta, sizeof(eta), tr("  ·  ~%lu мин %lu с"), (unsigned long)(sec / 60),
                      (unsigned long)sec % 60);
      else
        std::snprintf(eta, sizeof(eta), tr("  ·  ~%lu с"), (unsigned long)sec);
      stats += eta;
    }
  }
  if (have_total)
    stats = human_bytes(done) + c::dim("/" + human_bytes(total)) +
            (stats.empty() ? "" : "  ·  " + stats);
  int nw = std::min((int)dwidth(name), w * 2 / 5);
  int bar_w = w - 6 - nw - 6 - (int)dwidth(stats);
  if (bar_w < 8) bar_w = 8;
  std::string mid;
  if (have_total) {
    char pct[8];
    std::snprintf(pct, sizeof(pct), "%3d%%", (int)(frac * 100 + 0.5));
    mid = c::by_frac(1.0 - frac, bar(frac, bar_w)) + " " + pct;
  } else {
    mid = c::accent(stage.empty() ? "…" : stage);
  }
  return " " + std::string(lh::ui::spinner()) + " " +
         lh::ui::pad(lh::ui::trunc(name, (size_t)nw), (size_t)nw) + "  " + mid + "  " + stats;
}

inline std::string error_message(const std::string& body) {
  try {
    auto j = nlohmann::json::parse(body);
    if (j.contains("error") && j["error"].contains("message") &&
        j["error"]["message"].is_string())
      return j["error"]["message"].get<std::string>();
  } catch (...) {}
  return body;
}

// ---- Метрики /v0/metrics: разбор и спарклайн -------------------------------
// Общий для lhctl (metrics [-w]) и TUI (экран метрик): один разбор текста
// Prometheus демона в строки по-модельно.

struct MetricRow {
  uint64_t reqs = 0;        // llmhost_requests_total (сумма по эндпоинтам)
  uint64_t prompt_tok = 0;  // llmhost_prompt_tokens_total (из usage, с кэшем)
  uint64_t compl_tok = 0;   // llmhost_completion_tokens_total (из usage)
  double dec_tok = 0;       // llmhost_engine_decode_tokens_total
  double dec_sec = 0;       // llmhost_engine_decode_seconds_total
  double dec_tps = 0;       // llmhost_engine_decode_tps (пожизненная средняя)
  double prompt_tps = 0;    // llmhost_engine_prompt_tps
  double spec_acc = 0;      // llmhost_engine_spec_accepted_total
  double spec_draft = 0;    // llmhost_engine_spec_draft_total
};

// Один ключ серии → поле строки. Кардинальность меток константна, model
// берётся из метки; серии без модели и семьи без строк (состояния, очередь,
// VRAM) — мимо: строка таблицы рождается только у счётчиков трафика.
inline void metric_feed(const std::string& key, const std::string& model,
                        double v, std::map<std::string, MetricRow>& out) {
  if (model.empty()) return;
  MetricRow* r = nullptr;
  if (key == "llmhost_requests_total") { r = &out[model]; r->reqs += (uint64_t)v; }
  else if (key == "llmhost_prompt_tokens_total") { r = &out[model]; r->prompt_tok = (uint64_t)v; }
  else if (key == "llmhost_completion_tokens_total") { r = &out[model]; r->compl_tok = (uint64_t)v; }
  else if (key == "llmhost_engine_decode_tokens_total") { r = &out[model]; r->dec_tok = v; }
  else if (key == "llmhost_engine_decode_seconds_total") { r = &out[model]; r->dec_sec = v; }
  else if (key == "llmhost_engine_decode_tps") { r = &out[model]; r->dec_tps = v; }
  else if (key == "llmhost_engine_prompt_tps") { r = &out[model]; r->prompt_tps = v; }
  else if (key == "llmhost_engine_spec_accepted_total") { r = &out[model]; r->spec_acc = v; }
  else if (key == "llmhost_engine_spec_draft_total") { r = &out[model]; r->spec_draft = v; }
}

// Разбор текста /v0/metrics: строки «family{labels} value»; модель — из
// метки model="...". HELP/TYPE и чужие семейства пропускаются.
inline std::map<std::string, MetricRow> parse_metrics(const std::string& text) {
  std::map<std::string, MetricRow> out;
  for (size_t pos = 0; pos < text.size();) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string::npos) eol = text.size();
    const std::string line = text.substr(pos, eol - pos);
    pos = eol + 1;
    if (line.rfind("llmhost_", 0) != 0) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    std::string key = line.substr(0, sp);
    const size_t brace = key.find('{');
    if (brace == std::string::npos) continue; // безметочные семейства не нужны
    std::string labels = key.substr(brace + 1, key.size() - brace - 2);
    key = key.substr(0, brace);
    // единственная интересная метка — model="..."; кардинальность меток
    // константна, кавычки внутри имени модельного id исключены sanitize'ом
    const size_t mk = labels.find("model=\"");
    if (mk == std::string::npos) continue;
    const size_t v0 = mk + 7;
    const size_t v1 = labels.find('"', v0);
    if (v1 == std::string::npos) continue;
    const std::string model = labels.substr(v0, v1 - v0);
    try {
      metric_feed(key, model, std::stod(line.substr(sp + 1)), out);
    } catch (...) {}
  }
  return out;
}

// Спарклайн из выборки мгновенных скоростей: нормировка на максимум,
// восемь градаций. Пустая выборка — пустая строка.
inline std::string sparkline(const std::vector<double>& v) {
  static const char* bars[] = {" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
  if (v.empty()) return {};
  double mx = 0;
  for (double x : v) mx = x > mx ? x : mx;
  if (mx <= 0) return {};
  std::string s;
  for (double x : v) {
    int b = (int)(x / mx * 8.0 + 0.5);
    if (b > 8) b = 8;
    s += bars[b];
  }
  return s;
}

// Дробный счётчик Prometheus в целую строку («4127»).
inline std::string fmt_u64(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.0f", v);
  return b;
}

}  // namespace lh::fmt
