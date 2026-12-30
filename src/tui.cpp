// tui — полноэкранный интерфейс управления llmhost в терминале.
//
// Референс — Windows-GUI этого же репозитория: каталог (catalogui.cpp) —
// поиск по HuggingFace + два списка (результаты → кванты выбранной модели)
// + «Скачать выбранное»/«Загрузить скачанное» + прогресс и статус-строка;
// чат (chatui.cpp) — лента диалога, ввод, «Отправить»→«Стоп»; формулировки
// состояний — как в меню трея («в памяти», «грузится…», «не загрузилась»).
//
// Запуск: `lhctl` без аргументов в терминале. Данные обновляются сами
// (~1 с), resize окна обрабатывается, терминал восстанавливается при
// выходе. Рисуется средствами termui; никакого ncurses.
//
// Клавиши: ↑↓/PgUp/PgDn — выбор, Enter/F3 — карточка, F4 — чат с моделью,
// F5 — загрузить, F7 — каталог (Enter у результата — кванты, F5 — скачать,
// F6 — загрузить скачанное), F6 — токены /v1 (F8 — отозвать), F8 — выгрузить,
// Ctrl-U — все, F9 — движок, i — изображения/художники (Enter — загрузить,
// p — скачать,
// Ctrl-D — удалить), Ctrl-D — удалить (с подтверждением), Ctrl-X — остановить
// скачивание (с любого экрана), F10/q — выход.
#include "tui.h"
#include "sse.h"

#include "i18n.h"
#include "family.h"
#include "family_runtime.h"
#include "fmt.h"
#include "termui.h"
#include "version.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <map>
#include <set>
#include <tuple>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using nlohmann::json;
using namespace lh::ui;
using namespace lh::fmt;

namespace lh::tui {

// Проба-вердикт паков каталога семьи: фоновый поток прогоняет пробу по
// каждому паку (движок печатает план без загрузки), вердикт оседает на
// строке автоматически — как таблица вердиктов у llama-каталога. Поколение
// отсекает поток устаревшего каталога (переоткрытие — новые вердикты).
std::mutex g_famcat_mtx;
std::map<std::string, std::string> g_famcat_verdicts; // repo → fits/ram/no/nodownload
std::atomic<long> g_famcat_gen{0};
std::atomic<bool> g_famcat_probing{false};
namespace {

#ifndef _WIN32
volatile sig_atomic_t g_winch = 0;
void on_winch(int) { g_winch = 1; }
#endif

  enum class Scr { Main, Catalog, Chat, Tokens, TokenInput, Card, CtxInput, GpuInput, Engine, EngMenu,
                 EngInput, ConfirmRm, ConfirmPull, Help, ModelStat, Images, Metrics, Onboard,
                 Settings };

struct MRow {
  std::string id, path, st, quant;
  bool failed = false, classic_loaded = false, emb = false, fits = true;
  int gpu = -1;
  uint64_t size = 0, ctx = 0, mctx = 0, vneed = 0;
  // Спутники удаления: mmproj/MTP-модули и части шарда («ммproj-F16 (861 МБ)»).
  uint64_t comp_bytes = 0;
  std::vector<std::string> comp_desc;
};

// Вердикт каталога — те же слова, что в catalogui.cpp.
std::string verdict_text(const json& fit) {
  bool fits = fit.value("fits", false), partial = fit.value("partial", false),
       dense = fit.value("dense_partial", false);
  uint64_t need = fit.value("vram_needed", (uint64_t)0);
  if (!fit.value("gpu_known", false)) return c::warn(tr("? VRAM неизвестна"));
  if (fits) return c::ok(tr("✓ влезает, ") + human_bytes(need));
  if (partial || dense) return c::warn(tr("~ частично, ") + human_bytes(need));
  return c::err(tr("× не влезает, ") + human_bytes(need));
}

std::string rule(int w) {
  std::string r;
  for (int i = 0; i < w; ++i) r += "─";
  return c::dim(r);
}

// Курсорная строка: инверсия на всю ширину и без вложенных красок — любая
// внутренняя ESC[0m обрывает инверсию посреди строки (выглядело как «другой
// шрифт»), поэтому краски снимаются, строка добивается до края экрана.
std::string cursor_line(const std::string& line, int w) {
  return c::hl(pad(trunc(plain(line), (size_t)(w - 1)), (size_t)(w - 1)));
}

std::string keybar(std::initializer_list<std::pair<const char*, const char*>> keys) {
  std::string line;
  bool first = true;
  for (auto& [key, label] : keys) {
    if (!first) line += c::dim(" │ ");
    line += c::accent(key) + " " + label;
    first = false;
  }
  return line;
}

// Панель клавиш, вписывающаяся в ширину w: пункты вытесняются с хвоста,
// последний («F10 выход») не теряется никогда. dwidth понимает ANSI.
std::string keybar_fit(const std::vector<std::pair<std::string, std::string>>& keys,
                       int w) {
  if (keys.empty()) return {};
  auto cell = [&](const std::pair<std::string, std::string>& kv) {
    return kv.first + " " + kv.second;
  };
  auto total = [&](size_t n) { // ячейки при n видимых + последний всегда
    size_t cells = 0;
    for (size_t i = 0; i < n; ++i) {
      if (i) cells += 3;
      cells += dwidth(cell(keys[i]));
    }
    if (n < keys.size()) cells += 3 + dwidth(cell(keys.back()));
    return cells;
  };
  size_t fit = keys.size();
  while (fit > 1 && total(fit) > (size_t)(w < 4 ? 4 : w - 1)) --fit;
  std::string line;
  bool first = true;
  for (size_t i = 0; i < fit; ++i) {
    if (!first) line += c::dim(" │ ");
    line += c::accent(keys[i].first) + " " + keys[i].second;
    first = false;
  }
  if (fit < keys.size()) {
    if (!first) line += c::dim(" │ ");
    line += c::accent(keys.back().first) + " " + keys.back().second;
  }
  return line;
}

struct Tui {
  httplib::Client& cli;
  httplib::Headers hdrs;
  int port;

  Scr scr = Scr::Main;
  json status = json::object(), models = json::object(), engine = json::object();
  bool alive = false;
  std::vector<MRow> rows;
  int cursor = 0, scroll = 0;
  int card_scroll = 0, eng_escroll = 0, stat_scroll = 0;
  unsigned char kprev = 0;  // предыдущий байт Key::Char — окно UTF-8 для key_seq
  std::vector<std::string> card_lines, stat_lines;
  std::string card_mtp;  // эффективный mtp-mode карточки — для цикла по M
  std::string card_vision;  // эффективный vision-режим карточки — для цикла по V
  int card_gpu = -1;        // пер-модельная карта карточки (main-gpu; -1 — авто)
  std::string gpu_input;    // буфер экрана ввода карты (G)
  std::string card_think;   // эффективный thinking-режим карточки — для цикла по T
  std::string card_fam = "llama"; // семья карточки ("anorthite") — keybar и клавиши
  std::string card_spec;    // настройка spec (черновик basalt) — для цикла по N
  json card_settings = json::object(); // настройки семьи из дескриптора (панель S)
  bool card_facts_vision = false; // у пака есть vision-части (facts пака) —
                                  // гейт настройки vision и клавиши V
  int set_cur = 0;          // курсор панели настроек
  bool set_inputting = false; // панель в режиме ввода значения
  std::string set_input;    // буфер ввода значения
  std::string set_edit_key; // ключ настройки в режиме ввода
  bool card_precision = false; // фиделити-контракт precision-first — для клавиши P
  std::string card_draft;   // переопределение глубины черновика — для цикла по N
                            // ("" — auto: решает автоподбор)
  // Метрики движка (экран m): последняя выборка /v0/metrics и история
  // (токены, секунды) для мгновенных скоростей — спарклайн по дельтам.
  std::map<std::string, lh::fmt::MetricRow> met_rows;
  std::map<std::string, std::deque<std::pair<double, double>>> met_hist;
  std::chrono::steady_clock::time_point met_at{};
  // Меню команд движка (F9 → F5): пункты из живого состояния, установка —
  // по одной через очередь (демон ставит в один поток, занят = 409).
  struct EngAction {
    std::string title, cmd, kind, arg;
  };
  std::vector<EngAction> eng_menu;
  int eng_mcur = 0, eng_scroll = 0;
  // Экран движков (F9): список всех движков с курсором — Enter/F5 открывает
  // действия выбранного, C — каталог паков семьи. Семья меню — id движка.
  struct EngEntry {
    std::string id;      // "llama" | "sd" | id descriptor-семьи
    std::string title;   // «llama.cpp», «sd-server», имя семьи
    std::string status;  // пин/установка/резидент — одна строка
  };
  std::vector<EngEntry> eng_list;
  int eng_ecur = 0;
  std::string eng_menu_eng; // чьё меню открыто (llama/sd/<семья>)
  // Каталог паков семьи (выбор движка → выбор пака): packs — из статуса
  // движка; pull идёт с kind = id семьи, возврат — на этот же экран.
  // Режим каталога: 0 llama (поиск), 1 descriptor-семья (cat_fam_id),
  // 2 sd (художники). Панели и клавиши — одни на все режимы: результаты
  // (cat_results/cat_rcur) и варианты (cat_detail.files/cat_qcur).
  int cat_mode = 0;
  std::string cat_fam_id;
  std::vector<std::string> eng_queue;
  std::string fam_watch; // идёт установка descriptor-семьи
  bool eng_watch = false; // установка в полёте (даже когда очередь пуста)
  std::string eng_input;
  // Второй шаг ввода пина — причина: зачем двинут пин, видно в истории
  // рядом с датой и старым тегом; пусто — без причины.
  std::string eng_reason;
  bool eng_reason_ask = false;
  // «Актуальный релиз» для шапки меню движка: тянем один раз при открытии
  // меню (демон кэширует GitHub на 10 минут), в тике — чтобы не морозить UI.
  std::string eng_latest, eng_latest_note;
  bool eng_latest_ok = false, eng_latest_pending = false;
  std::string notice;
  bool notice_err = false;
  std::chrono::steady_clock::time_point notice_until;
  std::string rm_id, rm_path;
  uint64_t rm_size = 0;
  std::vector<std::string> rm_comp; // спутники удаления для подтверждения
  bool rm_is_image = false;  // ConfirmRm общий: llm-модель или художник (Ctrl-D
                             // в разделе «Изображения») — приговор разный
  bool rm_force_unload = false; // ConfirmRm: занятая модель — снять принудительно
                                // (F8/u по занятой дало 409; force обрывает все
                                // генерации модели — решение за пользователем)
  // Изображения (художники): курсор по каталогу + инлайн-ввод источника pull.
  int img_cur = 0, img_scroll = 0;
  bool img_typing = false;
  std::string img_input;
  std::string img_rm_id;
  std::vector<std::string> img_rm_shared; // диалог удаления: расшаренные
  // Подтверждение пулла (Scr::ConfirmPull): смета dry-run до первого байта —
  // демон строит план без скачивания и без записи состояния (single-flight
  // свободен); спутники доклеиваются только по Enter («s» — один ствол).
  json pull_plan;
  std::string pull_repo, pull_file, pull_kind;
  Scr pull_ret = Scr::Catalog; // куда возвращает диалог сметы
  // Ручной контекст (карточка → C): модель, текущий override, план, ввод.
  std::string ctx_path, ctx_id, ctx_input;
  int ctx_cur = 0, ctx_plan = 0;
  json pull = json::object();
  json image = json::object();  // image-слот (/v0/image)
  json sd_eng = json::object(); // доустановка sd-движка (/v0/engine/sd)
  bool pull_was = false;
  bool sd_eng_was = false;
  // Онбординг первого запуска (plan-onboarding.md): выбор движков, пока
  // ни один чат-движок не установлен и маркер в state.json не стоит.
  int ob_cur = 0;                    // курсор: llama.cpp / anorthite / оба / позже
  std::string ob_stage;              // "" | "installing" | "failed"
  std::vector<std::string> ob_seq;   // очередь установок: "llama", "anorthite"
  std::string ob_status;             // строка прогресса/ошибки на экране
  std::string ob_error;              // текст отказа последнего шага
  int openai_port = 0;
  std::string openai_key;
  // Свежесть данных шапки/списка: refresh() молча держит прошлый снимок,
  // если демон не ответил, — без счётчика такое замирание неотличимо от
  // правды (инцидент F8 29.10: «выгружаю…» при списке «(в памяти)»).
  std::chrono::steady_clock::time_point fresh_at{};
  bool fresh_once = false;

  // Каталог (референс catalogui): поиск → результаты → кванты.
  std::string cat_query, cat_repo;
  json cat_results = json::array(), cat_detail = json::object();
  int cat_rcur = 0, cat_rscroll = 0, cat_qcur = 0, cat_qscroll = 0;
  int cat_stage = 0;  // 3 выбор движка, 0 строка поиска, 1 результаты,
                      // 2 кванты, 4 художники sd (каталог строится от движка)
  // Движки каталога: llama (поиск), sd (художники), descriptor-семьи с
  // каталогом паков — данные дескриптора.
  struct CatEngine {
    std::string id, title, hint;
    int kind; // 0 llama, 1 семья, 2 sd
  };
  std::vector<CatEngine> cat_engines;
  int cat_ecur = 0;
  std::string cat_status = tr("введите запрос и нажмите Enter");
  std::vector<int> cat_kinds;  // 0 обычный, 1 ★рекомендую, 2 mmproj/mtp, 3 мимо

  // Чат (референс chatui): лента + ввод; «Отправить» → «Стоп».
  std::vector<std::string> tr_text;
  std::vector<int> tr_style;  // 0 ответ, 1 мысли/пометки, 2 пользователь
  json chat_history = json::array();
  std::string chat_input, chat_model_id, chat_model_path, chat_pending;
  bool chat_generating = false, chat_abort = false;
  int chat_scroll = 0;

  // Токены /v1.
  json tokens_list = json::array();
  int tok_cur = 0, tok_scroll = 0;
  std::string token_name;

  json get(const char* path) {
    auto r = cli.Get(path, hdrs);
    if (!r || r->status != 200) return json();
    try {
      return json::parse(r->body);
    } catch (...) {
      return json();
    }
  }

  void say(std::string s, bool err = false) {
    notice = std::move(s);
    notice_err = err;
    notice_until = std::chrono::steady_clock::now() + std::chrono::seconds(6);
  }

  void refresh() {
    bool ok = true;
    auto st = get("/v0/status");
    alive = !st.is_null();
    if (alive) status = st; else ok = false;
    auto m = get("/v0/models");
    if (!m.is_null()) models = m; else ok = false;
    // Скачивание демона показываем независимо от того, кем запущено.
    // Image-слот: состояние + каталог (не влияет на «свежесть» данных чата).
    image = get("/v0/image");
    // Доустановка sd-движка: прогресс в event_line, итог — уведомлением.
    auto se = get("/v0/engine/sd");
    if (!se.is_null()) {
      std::string s = se.value("state", "idle");
      if (s == "downloading" || s == "extracting") {
        sd_eng = se;
        sd_eng_was = true;
      } else if (sd_eng_was) {
        if (s == "idle")
          say(tr("✓ sd-движок установлен (пин ") + se.value("pin", "?") + ")");
        else if (s == "error") {
          std::string e = se.value("error", std::string());
          say(e.empty() ? tr("ошибка установки sd-движка") : e, true);
        }
        sd_eng = json::object();
        sd_eng_was = false;
      }
    }
    auto p = get("/v0/pull");
    if (!p.is_null()) {
      std::string s = p.value("state", "idle");
      if (s == "downloading" || s == "extracting" || s == "resolving") {
        pull = p;
        pull_was = true;
      } else if (pull_was) {
        if (s == "done") say("✓ скачано: " + p.value("repo", ""));
        else if (s == "stopped") say(tr("скачивание остановлено"));
        else if (s == "error") {
          std::string e = p.value("error", std::string());
          say(e.empty() ? tr("ошибка скачивания") : e, true);
        }
        pull = json::object();
        pull_was = false;
      }
    }
    // Полный успех — точка отсчёта свежести; иначе счётчик тикает дальше.
    if (ok) {
      fresh_at = std::chrono::steady_clock::now();
      fresh_once = true;
    }
    // Экран метрик живёт на своей выборке (дороговато для каждого тика).
    if (scr == Scr::Metrics) metrics_sample();
  }

  // Выборка /v0/metrics: разбор в строки по-модельно + история (токены,
  // секунды декода) — мгновенная скорость для спарклайна считается из дельт.
  // Текст Prometheus — не JSON, поэтому свой GET с разбором руками.
  void metrics_sample() {
    auto r = cli.Get("/v0/metrics", hdrs);
    if (!r || r->status != 200 || r->body.empty()) return;
    met_rows = lh::fmt::parse_metrics(r->body);
    for (auto& [id, row] : met_rows) {
      auto& h = met_hist[id];
      h.emplace_back(row.dec_tok, row.dec_sec);
      while (h.size() > 60) h.pop_front();
    }
    met_at = std::chrono::steady_clock::now();
  }

  void collect() {
    std::vector<MRow> next;
    for (auto& m : models.value("models", json::array())) {
      MRow r;
      r.path = m.value("path", "");
      r.id = m.value("id", "");
      if (r.id.empty()) {  // классический режим: стем файла
        size_t sl = r.path.find_last_of("/\\");
        r.id = sl == std::string::npos ? r.path : r.path.substr(sl + 1);
        if (r.id.size() > 5 && strcasecmp(r.id.c_str() + r.id.size() - 5, ".gguf") == 0)
          r.id.erase(r.id.size() - 5);
      }
      if (r.id.empty()) continue;
      r.st = m.value("state", "");
      r.failed = m.value("failed", false);
      r.classic_loaded = m.value("loaded", false);
      r.emb = m.value("embedding", false);
      r.gpu = m.value("gpu", -1);
      r.size = m.value("size", (uint64_t)0);
      r.quant = m.value("quant", "—");
      auto f = m.value("fit", json::object());
      r.ctx = f.value("ctx", (uint64_t)0);
      r.mctx = f.value("max_ctx", (uint64_t)0);
      r.vneed = f.value("vram_needed", (uint64_t)0);
      r.fits = f.value("fits", false);
      for (auto& c : m.value("companions", json::array())) {
        uint64_t sz = c.value("size", (uint64_t)0);
        r.comp_bytes += sz;
        std::string cp = c.value("path", "");
        size_t cs = cp.find_last_of("/\\");
        if (cs != std::string::npos) cp = cp.substr(cs + 1);
        std::string kind = c.value("kind", "");
        std::string label = kind == "mmproj"  ? "mmproj"
                            : kind == "mtp"   ? "MTP"
                            : kind == "dflash" ? "DFlash2"
                            : kind == "shard" ? tr("шард")
                                              : ".part";
        r.comp_desc.push_back(label + " " + cp + " (" + human_bytes(sz) + ")");
      }
      next.push_back(std::move(r));
    }
    std::sort(next.begin(), next.end(), [](auto& a, auto& b) {
      auto rank = [](auto& r) {
        return state_loaded(r.st, r.classic_loaded) ? 0
               : r.st == "loading" ? 1 : 2;
      };
      return std::make_pair(rank(a), a.id) < std::make_pair(rank(b), b.id);
    });
    rows = std::move(next);
    if (cursor >= (int)rows.size()) cursor = (int)rows.size() - 1;
    if (cursor < 0) cursor = 0;
  }

  // ---- Действия -------------------------------------------------------------
  // Каждое действие рисует намерение ДО сетевого вызова и применяет
  // оптимистичное состояние строки ПОСЛЕ 2xx: refresh() умеет молча
  // залипать на старом снимке (таймауты до 30 с), и список не должен
  // противоречить сообщению, пока свежих данных нет.
  void action_load() {
    if (rows.empty()) { say(tr("реестр пуст — нечего загружать"), true); return; }
    auto& r = rows[cursor];
    if (state_loaded(r.st, r.classic_loaded)) {
      say("«" + r.id + tr("» уже в памяти"));
      return;
    }
    say(tr("загружаю «") + r.id + "»…");
    draw();
    // Имя вместе с путём: семейная загрузка резолвит по префиксу (b-…),
    // путь — общий контракт маршрута (llama-файл, ствол семьи).
    auto res = cli.Post("/v0/load", hdrs,
                        json{{"path", r.path}, {"name", r.id}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    r.st = "loading";
    draw();
  }

  void action_unload(bool all) {
    if (all) {
      say(tr("выгружаю все модели…"));
      draw();
      auto res = cli.Post("/v0/unload", hdrs, "{}", "application/json");
      if (!res || res->status >= 400) { say(tr("выгрузка не прошла"), true); draw(); return; }
      // Занятые (генерация) демон оставляет — busy_kept в ответе.
      std::set<std::string> kept;
      auto rr = json::parse(res->body, nullptr, /*allow_exceptions=*/false);
      if (rr.is_object())
        for (auto& b : rr.value("busy_kept", json::array()))
          if (b.is_string()) kept.insert(b.get<std::string>());
      for (auto& r : rows) {
        if (!state_loaded(r.st, r.classic_loaded) && r.st != "loading") continue;
        if (kept.count(r.id)) continue;
        r.st = "unloaded";
        r.classic_loaded = false;
      }
      draw();
      return;
    }
    if (rows.empty()) { say(tr("реестр пуст"), true); return; }
    auto& r = rows[cursor];
    if (r.st != "loaded" && r.st != "loading" && !r.classic_loaded) {
      say("«" + r.id + tr("» не в памяти"));
      return;
    }
    say(tr("выгружаю «") + r.id + "»…");
    draw();
    auto res = cli.Post("/v0/unload", hdrs, json{{"model", r.id}}.dump(), "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status == 409) {
      // Занята генерацией — выключатель: предложить принудительную выгрузку
      // (Confirmed отдельным экраном, Esc отменяет). Зомби-генерация после
      // отмены клиента больше не живёт (ранний client_gone), но стоп-кран
      // нужен и для живых стримов — решение за пользователем.
      rm_force_unload = true;
      rm_id = r.id;
      scr = Scr::ConfirmRm;
      draw();
      return;
    }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    r.st = "unloaded";
    r.classic_loaded = false;
    draw();
  }

  void action_unload_force_confirm() {
    scr = Scr::Main;
    say(tr("снимаю принудительно «") + rm_id + "»…");
    draw();
    auto res = cli.Post("/v0/unload", hdrs,
                        json{{"model", rm_id}, {"force", true}}.dump(),
                        "application/json");
    rm_force_unload = false;
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    for (auto& r : rows)
      if (r.id == rm_id) { r.st = "unloaded"; r.classic_loaded = false; }
    say(tr("«") + rm_id + tr("» снята принудительно — генерации модели обрываются"));
    draw();
  }

  void action_ctx_apply() {
    std::string s = ctx_input;
    for (char& c : s)
      if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    long long v = 0;
    bool remove = s == "auto" || s == "0";
    if (!remove) {
      char* end = nullptr;
      v = strtoll(s.c_str(), &end, 10);
      if (!end || *end != '\0' || v <= 0) { say(tr("нужны токены числом или auto"), true); return; }
      if (v < 256 || v > 2097152) { say(tr("диапазон 256…2097152 токенов"), true); return; }
    }
    auto res = cli.Post("/v0/models/ctx", hdrs,
                        json{{"path", ctx_path}, {"ctx", remove ? 0 : (int)v}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    if (remove) {
      say(tr("ручной ctx снят — умная настройка решает сама"));
      return;
    }
    // Демон проверил, что при таком контексте проекция ещё помещается;
    // непустая note — «такой ctx исключает vision», показываем с алармом.
    std::string note;
    try {
      note = json::parse(res->body).value("note", "");
    } catch (...) {
    }
    if (!note.empty())
      say(note, true);
    else
      say("ctx-size = " + std::to_string(v) + tr(" — пресет пересобирается"));
  }

  // Экран ввода карты (G в карточке llama-модели): число — ручной пин
  // (main-gpu секции), auto/пусто-ввод — снять. Применится при следующей
  // загрузке; живой резидент не трогается.
  void action_gpu_apply() {
    std::string s = gpu_input;
    for (char& c : s)
      if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    const bool remove = s.empty() || s == "auto";
    long long v = -1;
    if (!remove) {
      char* end = nullptr;
      v = strtoll(s.c_str(), &end, 10);
      if (!end || *end != '\0' || v < 0) {
        say(tr("номер карты — целое 0 и выше или auto"), true);
        return;
      }
    }
    auto res = cli.Post("/v0/models/gpu", hdrs,
                        json{{"path", ctx_path}, {"gpu", remove ? -1 : (int)v}}
                            .dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines();
    sync_card_flags();
    card_gpu = remove ? -1 : (int)v;
    say(remove ? tr("карта: авто — пин-порядок решает сам")
               : "main-gpu = " + std::to_string(v) +
                     tr(" — применится при следующей загрузке"));
  }

  void action_rm_begin() {
    if (rows.empty()) { say(tr("реестр пуст"), true); return; }
    auto& r = rows[cursor];
    rm_is_image = false;
    rm_id = r.id;
    rm_path = r.path;
    rm_size = r.size + r.comp_bytes;
    rm_comp = r.comp_desc;
    if (rm_comp.size() > 6) { // шард-группа может быть длинной — панель не раздувать
      rm_comp.resize(5);
      rm_comp.push_back(tr("… и ещё ") + std::to_string(r.comp_desc.size() - 5));
    }
    scr = Scr::ConfirmRm;
  }

  void action_rm_confirm() {
    auto res =
        cli.Delete("/v0/models", hdrs, json{{"path", rm_path}}.dump(), "application/json");
    scr = Scr::Main;
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    std::string msg = tr("удалено: ") + rm_id;
    try {
      auto r = json::parse(res->body);
      size_t n = r.value("files", json::array()).size();
      if (n > 1) msg += " + " + std::to_string(n - 1) + tr(" файлов");
      msg += tr(" — освобождено ") + human_bytes(r.value("bytes", (uint64_t)0));
    } catch (...) {}
    say(msg);
  }

  // ---- Изображения (художники) ---------------------------------------------
  // Тот же контракт действий, что у llama-списка: намерение до сети,
  // оптимистичное состояние после 2xx, refresh() принесёт правду.
  std::string img_active() const { return image.value("model", std::string()); }
  std::string img_state() const { return image.value("state", "unloaded"); }

  void img_load() {
    auto models = image.value("models", json::array());
    if (models.empty()) { say(tr("каталог image-моделей пуст — скачайте: p"), true); return; }
    if (img_cur >= (int)models.size()) img_cur = 0;
    std::string id = models[img_cur].value("id", "");
    say(tr("загружаю «") + id + "»…");
    draw();
    auto res = cli.Post("/v0/image/load", hdrs, json{{"model", id}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    draw(); // 202: слот станет loading в ближайшем тике
  }

  void img_unload() {
    say(tr("останавливаю image-движок…"));
    draw();
    auto res = cli.Post("/v0/image/unload", hdrs, "{}", "application/json");
    if (!res || res->status >= 400) { say(tr("выгрузка не прошла"), true); draw(); return; }
    draw();
  }

  // Доустановка sd-движка (релизный ассет): 202, прогресс и итог
  // доезжают в refresh() через /v0/engine/sd (sd_eng/sd_eng_was).
  void img_engine_install() {
    say(tr("ставлю sd-движок (загрузка ~150 МБ, только CUDA)…"));
    draw();
    auto res = cli.Post("/v0/engine/sd", hdrs, "{}", "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    draw(); // 202: прогресс — в ближайших тиках
  }

  void img_rm_begin() {
    auto models = image.value("models", json::array());
    if (models.empty() || img_cur >= (int)models.size()) {
      say(tr("каталог пуст"), true);
      return;
    }
    img_rm_id = models[img_cur].value("id", "");
    // Расшаренные компоненты для диалога: слоты цели, совпавшие по пути
    // со слотами других художников (демон их не удалит — предупреждаем
    // заранее, до подтверждения).
    img_rm_shared.clear();
    std::set<std::string> mine, other_ids;
    std::map<std::string, std::set<std::string>> holder;
    for (const auto& m : models) {
      std::string mid = m.value("id", "");
      const auto& slots = m.contains("slots") && m["slots"].is_object()
                              ? m["slots"]
                              : nlohmann::json::object();
      for (auto it = slots.begin(); it != slots.end(); ++it) {
        if (!it.value().is_string() || it.value().get<std::string>().empty()) continue;
        const std::string& path = it.value().get<std::string>();
        if (mid == img_rm_id) mine.insert(path);
        else holder[path].insert(mid);
      }
    }
    for (const auto& [path, ids] : holder) {
      if (!mine.count(path)) continue;
      other_ids = ids;
      std::string who;
      for (const auto& x : ids) who += (who.empty() ? "" : ", ") + x;
      img_rm_shared.push_back(tr("общий ") + path.substr(path.find_last_of('/') + 1) +
                              tr(" останется на диске — ещё используют: ") + who);
    }
    rm_is_image = true;
    scr = Scr::ConfirmRm;
  }

  void img_rm_confirm() {
    std::string id = img_rm_id;
    rm_is_image = false;
    scr = Scr::Images;
    auto res =
        cli.Delete("/v0/image", hdrs, json{{"model", id}}.dump(), "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    std::string msg = tr("удалено: ") + id;
    try {
      auto r = json::parse(res->body);
      msg += tr(" — освобождено ") + human_bytes(r.value("bytes", (uint64_t)0));
      // Общие слоты остались на диске: диалог предупреждал до удаления,
      // отчёт называет фактический итог (kept_shared из ответа демона).
      const json& kept = r.value("kept_shared", json::array());
      if (!kept.empty())
        msg += tr(" · общих оставлено: ") + std::to_string(kept.size());
    } catch (...) {}
    say(msg);
  }

  // Смета до старта (dry-run): демон резолвит план без скачивания и без
  // записи состояния; диалог называет итоговый объём, спутники и слоты
  // видны построчно. Ошибки плана — честный текст до первого байта.
  void pull_begin(const std::string& repo, const std::string& file,
                  const std::string& kind) {
    json body = {{"repo", repo}, {"kind", kind}, {"dry_run", true}};
    if (!file.empty()) body["file"] = file;
    auto res = cli.Post("/v0/pull", hdrs, body.dump(), "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    try {
      pull_plan = json::parse(res->body);
    } catch (...) {
      say(tr("смета: ответ не разобрался"), true);
      return;
    }
    pull_repo = repo;
    pull_file = file;
    pull_kind = kind;
    scr = Scr::ConfirmPull;
    draw();
  }

  // Enter: старт (спутники — по умолчанию да, решение владельца 02.12);
  // «s» — один ствол (companions off). Откуда пришли — туда и возврат
  // (image → экран изображений, семья → каталог паков, llama → каталог).
  void pull_confirm_go(bool companions) {
    const std::string repo = pull_repo;
    scr = pull_ret;
    if (pull_ret == Scr::Catalog)
      cat_status = tr("скачивание началось — прогресс внизу");
    say(tr("скачивание «") + repo + tr("» началось — прогресс внизу"));
    draw();
    json body = {{"repo", repo}, {"kind", pull_kind}};
    if (!pull_file.empty()) body["file"] = pull_file;
    if (!companions) body["companions"] = "off";
    auto res = cli.Post("/v0/pull", hdrs, body.dump(), "application/json");
    if (!res) { say(tr("демон не отвечает"), true); draw(); return; }
    if (res->status == 409) { say(tr("уже качается другое — прогресс внизу")); draw(); return; }
    if (res->status >= 400) { say(error_message(res->body), true); draw(); return; }
    draw(); // 202: прогресс — в ближайших тиках refresh()
  }

  void pull_confirm_cancel() { scr = pull_ret; }

  // ---- Каталог (F7): сначала движок, потом модели для него ------------------
  // Движки: llama — поиск HF с квантами (как прежде), sd — художники
  // (каталог + свободный org/repo), descriptor-семьи — паки из дескриптора.
  void cat_open_engines() {
    cat_engines.clear();
    cat_engines.push_back({"llama", "llama.cpp",
                           tr("поиск по HuggingFace: GGUF, кванты, MTP/проекция"),
                           0});
    cat_engines.push_back({"sd", "sd-server (" + std::string(tr("изображения")) + ")",
                           tr("художники: каталог движка + org/repo"), 2});
    for (auto& fd : family::all()) {
      if (fd.impl != family::Impl::Descriptor || fd.catalog.empty()) continue;
      cat_engines.push_back({fd.id, fd.id,
                             tr("паки исходного проекта (Hugging Face)"), 1});
    }
    if (cat_ecur >= (int)cat_engines.size()) cat_ecur = 0;
    cat_stage = 3;
    scr = Scr::Catalog;
  }

  // Семья: результаты = каталог модели дескриптора; варианты — по Tab/Enter.
  void cat_open_family(const std::string& id) {
    auto s = cli.Get("/v0/engine/" + id, hdrs);
    if (!s || s->status != 200) {
      say(tr("демон не отвечает"), true);
      return;
    }
    json j;
    try {
      j = json::parse(s->body);
    } catch (...) {
      say(tr("статус движка не разобрался"), true);
      return;
    }
    cat_mode = 1;
    cat_fam_id = id;
    cat_stage = 1;
    cat_results = j.value("catalog", json::array());
    cat_detail = json::object();
    cat_repo.clear();
    cat_query.clear();
    cat_rcur = cat_rscroll = 0;
    cat_qcur = cat_qscroll = 0;
    {
      std::lock_guard l(g_famcat_mtx);
      g_famcat_verdicts.clear();
    }
    g_famcat_gen.fetch_add(1);
    cat_status = tr("моделей: ") + std::to_string(cat_results.size()) +
                 tr(" — Enter/Tab открывает варианты пака");
    scr = Scr::Catalog;
    draw();
  }

  // Художники: алиасы каталога движка — в панель результатов.
  void cat_fetch_aliases() {
    cat_status = tr("читаю каталог художников…");
    auto r = cli.Get("/v0/image", hdrs);
    if (!r || r->status != 200) {
      cat_status = tr("не читается: ") +
                   (r ? error_message(r->body) : tr("демон не отвечает"));
      return;
    }
    cat_results = json::array();
    try {
      for (auto& a : json::parse(r->body).value("aliases", json::array()))
        cat_results.push_back(json{{"repo", a.get<std::string>()}});
    } catch (...) {}
    cat_rcur = cat_rscroll = 0;
    cat_stage = 1;
    cat_status = tr("художников: ") + std::to_string(cat_results.size()) +
                 tr(" — Enter открывает слоты, F5 скачивает");
  }

  // Художники: строка ввода как у llama-поиска; Tab — каталог движка.
  void cat_open_sd() {
    cat_mode = 2;
    cat_stage = 0;
    cat_query.clear();
    cat_results = json::array();
    cat_detail = json::object();
    cat_repo.clear();
    cat_rcur = cat_rscroll = 0;
    cat_qcur = cat_qscroll = 0;
    cat_status.clear();
    scr = Scr::Catalog;
    draw();
  }

  void img_pull_start() {
    pull_ret = Scr::Images;
    std::string name = img_input;
    img_input.clear();
    img_typing = false;
    if (name.empty()) return;
    pull_begin(name, "", "image");
  }

  // ---- Каталог (catalogui) ----------------------------------------------------
  void cat_start_search() {
    if (cat_query.empty()) return;
    cat_status = tr("ищу…");
    auto r = cli.Get("/v0/catalog/search",
                     httplib::Params{{"q", cat_query}, {"limit", "30"}}, hdrs);
    if (!r || r->status != 200) {
      cat_status = tr("поиск не удался: ") + (r ? error_message(r->body) : tr("демон не отвечает"));
      return;
    }
    try {
      cat_results = json::parse(r->body).value("results", json::array());
    } catch (...) {
      cat_results = json::array();
    }
    cat_rcur = cat_rscroll = 0;
    cat_detail = json::object();
    cat_stage = cat_results.empty() ? 0 : 1;
    auto gpu = get("/v0/status").value("gpu", json::object());
    uint64_t vf = gpu.value("vram_free", (uint64_t)0),
             vt = gpu.value("vram_total", (uint64_t)0);
    cat_status = cat_results.empty()
                     ? tr("ничего не найдено")
                     : tr("найдено: ") + std::to_string(cat_results.size()) +
                           tr(" — вердикты по состоянию на момент поиска") +
                           (vf ? tr(" (свободно ") + human_bytes(vf) + tr(" из ") +
                                     human_bytes(vt) + ")"
                               : "") +
                           tr("; обновите поиск после выгрузки моделей");
  }

  void cat_fetch_detail() {
    if (cat_rcur >= (int)cat_results.size()) return;
    std::string repo = cat_results[cat_rcur].value("repo", "");
    cat_repo = repo;
    // Семья: варианты пака репозитория (квант/размер/скачано — таблица та же,
    // что у llama-квантов); вердикты пробы доезжают сами для скачанных.
    if (cat_mode == 1) {
      cat_status = tr("читаю варианты ") + repo + "…";
      auto r = cli.Get("/v0/engine/" + cat_fam_id + "/catalog",
                       httplib::Params{{"repo", repo}}, hdrs);
      if (!r || r->status != 200) {
        cat_status = tr("не читается: ") +
                     (r ? error_message(r->body) : tr("демон не отвечает"));
        return;
      }
      json j;
      try {
        j = json::parse(r->body);
      } catch (...) {
        cat_status = tr("не читается: ответ не JSON");
        return;
      }
      json files = json::array();
      for (auto& v : j.value("catalog", json::array()))
        for (auto& var : v.value("variants", json::array()))
          files.push_back(json{{"filter", var.value("file", "")},
                               {"quant", var.value("stem", "?")},
                               {"size", var.value("size", (uint64_t)0)},
                               {"downloaded", var.value("downloaded", false)},
                               {"kind", "pack"},
                               {"facts", var.value("facts", json::object())}});
      const int nvars = (int)files.size();
      // Работа пробы собирается ДО переноса файлов в cat_detail: для всех
      // вариантов — суть каталога «влезет ли» видна до скачивания. Скачанный
      // пробуется по имени, нескачанный — удалённо (repo + file: движок
      // планирует по заголовку и служебным секциям, весы не качаются).
      struct ProbeJob {
        std::string stem, name_body, repo_body, file_body;
      };
      std::vector<ProbeJob> jobs;
      for (auto& f : files) {
        const bool dl = f.value("downloaded", false);
        jobs.push_back({f.value("quant", ""),
                        dl ? f.value("quant", "") : std::string(),
                        dl ? std::string() : repo,
                        dl ? std::string() : f.value("filter", "")});
      }
      cat_detail = json{{"files", std::move(files)}};
      cat_qcur = cat_qscroll = 0;
      cat_stage = 2;
      cat_status = tr("варианты: ") + std::to_string(nvars) +
                   tr(" — проба идёт сама (скачанные — секунды, удалённые —"
                      " дольше: секции пака читаются с Hugging Face)");
      if (!jobs.empty()) {
        const long gen = g_famcat_gen.fetch_add(1) + 1;
        const std::string fid = cat_fam_id;
        const httplib::Headers h2 = hdrs;
        const int prt = port;
        std::thread([jobs, gen, fid, h2, prt] {
          httplib::Client c("127.0.0.1", prt);
          c.set_connection_timeout(std::chrono::seconds(3));
          c.set_read_timeout(std::chrono::seconds(300));
          for (auto& j : jobs) {
            if (g_famcat_gen.load(std::memory_order_relaxed) != gen) return;
            json body = json::object();
            if (!j.name_body.empty()) body["name"] = j.name_body;
            if (!j.repo_body.empty()) body["repo"] = j.repo_body;
            if (!j.file_body.empty()) body["file"] = j.file_body;
            auto r = c.Post("/v0/engine/" + fid + "/probe", h2, body.dump(),
                            "application/json");
            std::string v;
            if (r && r->status == 200) {
              try {
                v = json::parse(r->body)
                        .value("memory", json::object())
                        .value("verdict", "");
              } catch (...) {}
            }
            if (v.empty()) v = "none"; // не оставляем строку в «пробую…»
            {
              std::lock_guard l(g_famcat_mtx);
              g_famcat_verdicts[j.stem] = v;
            }
          }
        }).detach();
      }
      return;
    }
    // Художники: варианты — слоты записи каталога движка.
    if (cat_mode == 2) {
      cat_status = tr("читаю слоты ") + repo + "…";
      auto r = cli.Get("/v0/image/catalog",
                       httplib::Params{{"name", repo}}, hdrs);
      if (!r || r->status != 200) {
        cat_status = tr("не читается: ") +
                     (r ? error_message(r->body) : tr("демон не отвечает"));
        return;
      }
      json files = json::array();
      try {
        for (auto& e : json::parse(r->body).value("catalog", json::array()))
          for (auto& sl : e.value("slots", json::array()))
            files.push_back(json{{"filter", ""},
                                 {"quant", sl.value("slot", "?")},
                                 {"size", (uint64_t)0},
                                 {"downloaded",
                                  sl.value("downloaded", false)},
                                 {"kind", "slot"}});
      } catch (...) {
        cat_status = tr("не читается: ответ не JSON");
        return;
      }
      cat_detail = json{{"files", std::move(files)}};
      cat_qcur = cat_qscroll = 0;
      cat_stage = 2;
      cat_status = tr("слоты едут с паком — F5 скачивает художника целиком");
      return;
    }
    cat_status = tr("читаю ") + repo + "…";
    auto r = cli.Get("/v0/catalog/model", httplib::Params{{"repo", repo}}, hdrs);
    if (!r || r->status != 200) {
      cat_status = tr("не читается: ") + (r ? error_message(r->body) : tr("демон не отвечает"));
      return;
    }
    try {
      cat_detail = json::parse(r->body);
    } catch (...) {
      cat_status = tr("не читается: ответ не JSON");
      return;
    }
    cat_qcur = cat_qscroll = 0;
    // Автовыбор рекомендованного кванта — как ListView_SetItemState в catalogui.
    std::string recommended = cat_detail.value("recommended", "");
    auto files = cat_detail.value("files", json::array());
    cat_kinds.clear();
    for (auto& f : files) {
      bool rec = !recommended.empty() && f.value("filter", "") == recommended;
      bool aux = f.value("kind", "quant") != "quant";
      cat_kinds.push_back(aux ? 2 : rec ? 1 : 0);
      if (rec) cat_qcur = (int)cat_kinds.size() - 1;
    }
    bool precise = cat_detail.value("meta", json::object()).value("precise", false);
    std::string rec_note;
    for (auto& f : files)
      if (!recommended.empty() && f.value("filter", "") == recommended) {
        rec_note = tr(" · ★ Рекомендую: ") + f.value("quant", "?") +
                   tr(" — наибольший квант, влезающий целиком");
        break;
      }
    cat_status = std::string(precise ? tr("оценка по реальному заголовку GGUF")
                                     : tr("заголовок GGUF не дочитан — оценка грубая, по имени")) +
                 rec_note;
    cat_stage = 2;
  }

  void cat_pull() {
    pull_ret = Scr::Catalog;
    // Художник: строка ввода (org/repo) или выбранный алиас каталога.
    if (cat_mode == 2) {
      const std::string name = !cat_query.empty() ? cat_query : cat_repo;
      if (name.empty()) {
        cat_status = tr("введите имя художника или org/repo");
        return;
      }
      pull_begin(name, "", "image"); // смета — в диалоге ConfirmPull
      return;
    }
    // Семья: выбранный вариант пака (file — точный фильтр ствола).
    if (cat_mode == 1) {
      auto files = cat_detail.value("files", json::array());
      if (cat_qcur >= (int)files.size()) return;
      pull_begin(cat_repo, files[cat_qcur].value("filter", ""), cat_fam_id);
      return;
    }
    auto files = cat_detail.value("files", json::array());
    if (cat_qcur >= (int)files.size()) return;
    std::string filter = files[cat_qcur].value("filter", "");
    pull_begin(cat_repo, filter, "llm"); // смета — в диалоге ConfirmPull
  }

  void cat_load_downloaded() {
    auto files = cat_detail.value("files", json::array());
    if (cat_qcur >= (int)files.size()) return;
    auto& f = files[cat_qcur];
    if (cat_mode == 2) {
      cat_status = tr("художник грузится запросом генерации — экран «изображения» (i)");
      return;
    }
    if (cat_mode == 1) {
      if (!f.value("downloaded", false)) {
        cat_status = tr("файл ещё не скачан — сначала «Скачать выбранное»");
        return;
      }
      auto res = cli.Post("/v0/load", hdrs,
                          json{{"name", f.value("quant", "")}}.dump(),
                          "application/json");
      if (!res) { cat_status = tr("демон не отвечает"); return; }
      if (res->status >= 400) { cat_status = error_message(res->body); return; }
      cat_status = tr("загрузка модели началась — статус на главном экране");
      return;
    }
    if (f.value("kind", "quant") == "mtp") {
      cat_status = tr("MTP-модуль отдельно не грузят — он предложится при загрузке основной модели");
      return;
    }
    if (!f.value("downloaded", false)) {
      cat_status = tr("файл ещё не скачан — сначала «Скачать выбранное»");
      return;
    }
    std::string p = f.value("path", "");
    size_t sl = p.find_last_of("/\\");
    std::string file = sl == std::string::npos ? p : p.substr(sl + 1);
    size_t dot = file.find_last_of('.');
    if (dot != std::string::npos) file = file.substr(0, dot);
    auto res = cli.Post("/v0/load", hdrs, json{{"name", file}}.dump(), "application/json");
    if (!res) { cat_status = tr("демон не отвечает"); return; }
    if (res->status >= 400) { cat_status = error_message(res->body); return; }
    cat_status = tr("загрузка модели началась — статус на главном экране");
  }

  // ---- Чат (chatui) -------------------------------------------------------------
  // chat_scroll — сколько строк ленты спрятано снизу. 0 значит «хвост»:
  // новый текст виден сразу. follow сбрасывает к хвосту (своё сообщение);
  // чужой допис во время чтения истории хвост не отнимает.
  void tr_add(const std::string& s, int style, bool follow = true) {
    tr_text.push_back(s);
    tr_style.push_back(style);
    // Долгая сессия не должна расти без предела: старые абзацы теряются,
    // контекст истории (chat_history) при этом сохраняется.
    if (tr_text.size() > 2000) {
      tr_text.erase(tr_text.begin(), tr_text.begin() + 1000);
      tr_style.erase(tr_style.begin(), tr_style.begin() + 1000);
      tr_text.insert(tr_text.begin(), tr("… (старая часть ленты обрезана)"));
      tr_style.insert(tr_style.begin(), 1);
    }
    if (follow) chat_scroll = 0;
  }

  bool chat_scroll_key(Key k) {
    switch (k) {
      case Key::Up: ++chat_scroll; return true;
      case Key::Down:
        if (chat_scroll > 0) --chat_scroll;
        return true;
      case Key::PgUp: chat_scroll += std::max(1, height() / 2); return true;
      case Key::PgDn:
        chat_scroll -= std::max(1, height() / 2);
        if (chat_scroll < 0) chat_scroll = 0;
        return true;
      case Key::Home: chat_scroll = 1 << 30; return true;
      case Key::End: chat_scroll = 0; return true;
      default: return false;
    }
  }

  bool chat_loaded() {
    for (auto& r : rows)
      if (r.id == chat_model_id)
        return state_loaded(r.st, r.classic_loaded);
    return false;
  }

  void open_chat() {
    if (rows.empty()) { say(tr("реестр пуст"), true); return; }
    auto& r = rows[cursor];
    auto loaded = [](const MRow& x) {
      return state_loaded(x.st, x.classic_loaded);
    };
    // F4 — чат с моделью В ПАМЯТИ: выбранная не загружена — переключаемся на
    // загруженную; сама грузится (поставленная «загружается» — ждём как
    // обычно). Заводить новую загрузку — только когда в памяти совсем пусто.
    const MRow* pick = &r;
    if (!loaded(r) && r.st != "loading") {
      for (auto& x : rows)
        if (loaded(x)) { pick = &x; break; }
    }
    if (pick != &r)
      say("«" + r.id + tr("» не в памяти — чат с «") + pick->id + "»");
    bool same = chat_model_id == pick->id;
    chat_model_id = pick->id;
    chat_model_path = pick->path;
    scr = Scr::Chat;
    if (!same) {
      // другая модель — прежняя лента и история к ней не относятся
      chat_history = json::array();
      if (!tr_text.empty()) tr_add("", 0);
      tr_add(tr("Диалог с «") + pick->id + "».", 1);
    }
    if (tr_text.empty()) {
      tr_add(tr("Диалог с «") + pick->id + "».", 1);
      tr_add(tr("Enter — отправить, Esc — стоп генерации / выход, /clear — новая сессия, "
             "/bye — закрыть чат."),
             1);
    }
    if (!loaded(*pick)) {
      auto res = cli.Post("/v0/load", hdrs, json{{"path", pick->path}}.dump(),
                          "application/json");
      if (res && res->status < 400) tr_add(tr("Модель загружается — подождите…"), 1);
    }
  }

  void chat_send() {
    std::string text = chat_input;
    chat_input.clear();
    while (!text.empty() && (text.back() == ' ' || text.back() == '\r')) text.pop_back();
    if (text.empty()) return;
    if (text == "/clear") {
      chat_history = json::array();
      tr_text.clear();
      tr_style.clear();
      tr_add(tr("Сессия сброшена."), 1);
      return;
    }
    if (text == "/bye") {
      scr = Scr::Main;
      return;
    }
    tr_add(text, 2);
    chat_pending = text;
    try_send_pending();
  }

  void try_send_pending() {
    if (chat_pending.empty() || chat_generating) return;
    if (!chat_loaded()) {
      if (!chat_model_path.empty())
        cli.Post("/v0/load", hdrs, json{{"path", chat_model_path}}.dump(),
                 "application/json");
      return;
    }
    std::string text = chat_pending;
    chat_pending.clear();
    chat_generate(text);
  }

  // Сам диалог: SSE-стрим в ленту; Esc во время генерации — стоп («Отправить»
  // в chatui превращается в «Стоп» — здесь то же самое).
  void chat_generate(const std::string& question) {
    json msgs = json::array();
    for (auto& m : chat_history) msgs.push_back(m);
    msgs.push_back({{"role", "user"}, {"content", question}});
    json body = {{"messages", msgs}, {"stream", true}};
    if (!chat_model_id.empty()) body["model"] = chat_model_id;

    httplib::Client oc("127.0.0.1", openai_port);
    oc.set_connection_timeout(std::chrono::seconds(5));
    oc.set_read_timeout(std::chrono::seconds(600));
    httplib::Request rq;
    rq.method = "POST";
    rq.path = "/v1/chat/completions";
    rq.body = body.dump();
    if (!openai_key.empty()) rq.headers.emplace("Authorization", "Bearer " + openai_key);
    rq.headers.emplace("Content-Type", "application/json");

    std::string answer, reason;
    bool done = false;
    lh::sse::Chat sse;
    auto last_draw = std::chrono::steady_clock::now();
    chat_generating = true;
    chat_abort = false;
    tr_add("", 0);
    const size_t placeholder = tr_text.size() - 1;
    size_t reason_row = static_cast<size_t>(-1);
    size_t answer_row = static_cast<size_t>(-1);
    // Первая пришедшая часть занимает заготовку. Вторая — новая строка
    // ниже, а не замена: мысли и ответ чередуются в стриме и раньше
    // затирали одну и ту же строку ленты.
    auto claim = [&](size_t& row, int style) {
      if (row != static_cast<size_t>(-1)) return;
      if (reason_row == static_cast<size_t>(-1) &&
          answer_row == static_cast<size_t>(-1)) {
        row = placeholder;
        if (row < tr_style.size()) tr_style[row] = style;
        return;
      }
      tr_add("", style, chat_scroll == 0);
      row = tr_text.size() - 1;
    };

    sse.on_reasoning = [&](const std::string& r2) {
      claim(reason_row, 1);
      reason += r2;
      if (reason_row < tr_text.size()) {
        tr_text[reason_row] = reason;
        tr_style[reason_row] = 1;
      }
    };
    sse.on_content = [&](const std::string& c) {
      claim(answer_row, 0);
      answer += c;
      if (answer_row < tr_text.size()) {
        tr_text[answer_row] = answer;
        tr_style[answer_row] = 0;
      }
    };

    rq.content_receiver = [&](const char* d, size_t n, uint64_t, uint64_t) -> bool {
      if (done) return true;
      bool typed = false;
      for (;;) {
        char c0 = 0;
        Key k = read_key(0, c0);
        if (k == Key::None) break;
        if (k == Key::Esc) {
          chat_abort = true;
          return false;  // httplib рвёт соединение — генерация остановлена
        }
        // Пока главный цикл сидит в этом стриме, прокрутка и набор живут здесь.
        if (chat_scroll_key(k)) { typed = true; continue; }
        if (k == Key::Backspace) {
          while (!chat_input.empty() && ((unsigned char)chat_input.back() & 0xC0) == 0x80)
            chat_input.pop_back();
          if (!chat_input.empty()) chat_input.pop_back();
          typed = true;
        } else if (k == Key::Char && (unsigned char)c0 >= 0x20) {
          chat_input += c0;
          typed = true;
        }
      }
      if (!sse.feed(d, n)) done = true; // [DONE]; соединение рвать не нужно
      auto now = std::chrono::steady_clock::now();
      if (typed ||
          std::chrono::duration_cast<std::chrono::milliseconds>(now - last_draw).count() >=
              60) {
        last_draw = now;
        draw();
      }
      return true;
    };
    auto res = oc.send(rq);
    chat_generating = false;

    if (chat_abort) {
      chat_abort = false;
      tr_add(tr("генерация остановлена"), 1, false);
      return;
    }
    if (!res || res->status != 200) {
      std::string e = res ? error_message(sse.raw_tail()) : tr("нет ответа");
      tr_add(tr("ошибка: ") + e, 1, false);
      return;
    }
    if (answer.empty() && reason.empty()) {
      tr_add(tr("пустой ответ модели"), 1, false);
      return;
    }
    chat_history.push_back({{"role", "user"}, {"content", question}});
    chat_history.push_back(
        {{"role", "assistant"}, {"content", answer.empty() ? reason : answer}});
    tr_add("", 0, false);
  }

  // ---- Токены /v1 ---------------------------------------------------------------
  void tokens_reload() {
    auto r = get("/v0/tokens");
    tokens_list = r.is_null() ? json::array() : r.value("tokens", json::array());
    if (tok_cur >= (int)tokens_list.size()) tok_cur = (int)tokens_list.size() - 1;
    if (tok_cur < 0) tok_cur = 0;
  }

  void token_add() {
    auto res = cli.Post("/v0/tokens", hdrs, json{{"name", token_name}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    tokens_reload();
    say(tr("токен создан — значение в списке"));
  }

  void token_revoke() {
    if (tok_cur < 0 || tok_cur >= (int)tokens_list.size()) return;
    std::string name = tokens_list[tok_cur].value("name", "");
    auto res = cli.Delete("/v0/tokens", hdrs, json{{"name", name}}.dump(),
                          "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    tokens_reload();
    say(tr("отозван: ") + name);
  }

  // ---- Экраны ---------------------------------------------------------------
  // Строка событий строится из живых данных: «грузится…» держится ровно
  // столько, сколько грузится; уведомление живёт 6 с после действия.
  std::string event_line() {
    for (auto& r : rows)
      if (r.st == "loading")
        return " " + std::string(spinner()) + " " + c::warn(tr("грузится «") + r.id + "»…");
    if (!pull.is_null() && !pull.empty()) {
      uint64_t done = pull.value("done", (uint64_t)0),
               total = pull.value("total", (uint64_t)0);
      std::string stt = pull.value("state", "");
      const char* stage = stt == "extracting" ? tr("распаковка tar.gz…")
                          : pull.value("stopping", false) ? tr("остановка…")
                                                          : tr("резолв…");
      return download_line(pull.value("file", ""), total > 0,
                           total ? (double)done / (double)total : 0.0, done, total,
                           pull.value("speed", 0.0), stage);
    }
    if (!sd_eng.is_null() && !sd_eng.empty()) {
      uint64_t done = sd_eng.value("done", (uint64_t)0),
               total = sd_eng.value("total", (uint64_t)0);
      std::string stt = sd_eng.value("state", "");
      const char* stage = stt == "extracting" ? tr("распаковка tar.gz…")
                                              : tr("установка…");
      return download_line("sd", total > 0,
                           total ? (double)done / (double)total : 0.0, done, total,
                           sd_eng.value("speed", 0.0), stage);
    }
    if (!notice.empty() && std::chrono::steady_clock::now() < notice_until)
      return " " + (notice_err ? c::err(notice) : c::ok(notice));
    return "";
  }

  std::string header_line() {
    std::string st = status.value("state", "");
    bool busy = status.value("busy", false);
    std::string t;
    if (!alive) t = c::err(tr("демон не отвечает на 127.0.0.1:") + std::to_string(port));
    else if (st == "loaded") t = c::ok(tr("работает"));
    else if (st == "loading") t = c::warn(tr("загрузка модели…"));
    else t = tr("простой");
    if (busy) t += c::accent(tr("  ·  идёт генерация"));
    int loaded = 0;
    for (auto& r : rows)
      if (state_loaded(r.st, r.classic_loaded)) ++loaded;
    if (alive) t += c::dim(tr("  ·  в памяти: ") + std::to_string(loaded));
    // Image-слот (sd-server): короткий чип — модель в VRAM видна сразу.
    if (alive && image.is_object()) {
      const std::string ist = image.value("state", "");
      if (ist == "loaded")
        t += c::ok(tr("  ·  изо: ") + image.value("model", ""));
      else if (ist == "loading")
        t += c::warn(tr("  ·  изо: загрузка…"));
      else if (ist == "error")
        t += c::err(tr("  ·  изо: ошибка"));
    }
    // Данные на экране — последний удачный снимок: если refresh не отвечает,
    // честно показываем возраст вместо молчаливой старины.
    if (alive && fresh_once) {
      const int age = (int)std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now() - fresh_at).count();
      if (age >= 5)
        t += c::warn(age >= 120 ? tr("  ·  данные от ") + std::to_string(age / 60) +
                                      tr(" мин назад")
                                : tr("  ·  данные от ") + std::to_string(age) +
                                      tr(" с назад"));
    }
    // Шапка — плоской композицией: инверсия с вложенными красками обрывалась
    // первым же внутренним ESC[0m посреди строки (выглядело как «другой шрифт»).
    return " " + c::accent("llmhost " + status.value("version", LH_VERSION)) +
           "  ·  " + t +
           c::dim(openai_port ? "  ·  API: http://127.0.0.1:" +
                                    std::to_string(openai_port) + "/v1"
                              : "");
  }

  std::vector<std::string> draw_main() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(header_line());

    const int state_w = 17, card_w = 5, size_w = 9, quant_w = 8, vram_w = 9;
    int id_w = W - state_w - card_w - size_w - quant_w - vram_w - 6 * 3 - 1;
    for (auto& r : rows) id_w = std::max(id_w, std::min((int)dwidth(r.id), W * 2 / 5));
    if (id_w < 8) id_w = 8;
    out.push_back(" " +
                  c::dim(pad(tr("МОДЕЛЬ"), id_w) + " │ " + pad(tr("СОСТОЯНИЕ"), state_w) +
                         " │ " + padl(tr("КАРТА"), card_w) + " │ " +
                         padl(tr("РАЗМЕР"), size_w) + " │ " + pad(tr("КВАНТ"), quant_w) +
                         " │ " + padl("VRAM", vram_w)));
    // Первый сегмент на ячейку короче: ведущий пробел строки уже съел одну
    // колонку, ┼ обязан встать точно под │ шапки и строк (id_w + 1 + 1).
    out.push_back(" " + c::dim(horiz(id_w + 1) + "┼" + horiz(state_w + 2) + "┼" +
                               horiz(card_w + 2) + "┼" + horiz(size_w + 2) + "┼" +
                               horiz(quant_w + 2) + "┼" + horiz(vram_w + 2)));

    // Аппаратный блок всегда виден: строки карт + RAM/бэкенд.
    int hw = alive ? (int)status.value("gpus", json::array()).size() + 2 : 0;
    int vis = H - (int)out.size() - hw - 3;
    if (vis < 1) vis = 1;
    if (cursor < scroll) scroll = cursor;
    if (cursor >= scroll + vis) scroll = cursor - vis + 1;
    if (scroll < 0) scroll = 0;
    if (rows.empty())
      out.push_back(" " + c::dim(tr("реестр пуст — F7 открывает каталог моделей")));
    for (int i = scroll; i < (int)rows.size() && i < scroll + vis; ++i) {
      auto& r = rows[i];
      std::string vram = "—";
      if (r.vneed) vram = r.fits ? human_bytes(r.vneed) : c::warn(human_bytes(r.vneed));
      std::string line = " " + pad(trunc(r.id, (size_t)id_w), (size_t)id_w) + " │ " +
                         pad(state_cell(r.st, r.failed, r.classic_loaded), state_w) + " │ " +
                         padl(r.gpu >= 0 ? std::to_string(r.gpu) : "—", card_w) + " │ " +
                         padl(human_bytes(r.size), size_w) + " │ " + pad(r.quant, quant_w) +
                         " │ " + padl(vram, vram_w);
      if (r.emb) line += c::dim(tr("  эмбеддер"));
      line = trunc(line, W - 1);
      out.push_back(i == cursor ? cursor_line(line, W) : line);
    }
    if (scroll + vis < (int)rows.size())
      out.push_back(c::dim(tr("   ↓ ещё ") + std::to_string((int)rows.size() - scroll - vis)));

    // Что и где загружено, сколько памяти (слова трея Windows-версии).
    if (alive) {
      auto gpus = status.value("gpus", json::array());
      size_t nw = 0;
      for (auto& g : gpus) nw = std::max(nw, dwidth(g.value("name", "?")));
      nw = std::min(nw, (size_t)W / 2);
      int bw = W - 10 - (int)nw - 17;
      if (bw > 30) bw = 30;
      if (bw < 8) bw = 8;
      for (auto& g : gpus) {
        uint64_t total = g.value("vram_total", (uint64_t)0),
                 fr = g.value("vram_free", (uint64_t)0);
        uint64_t used = total > fr ? total - fr : 0;
        double frac = total ? (double)used / (double)total : 0.0;
        out.push_back(" " + pad(std::to_string(g.value("index", 0)), 2) + " " +
                      c::dim(pad(trunc(g.value("name", "?"), nw), nw)) + "  " +
                      c::by_frac(frac, bar(frac, bw)) + "  " +
                      padl(human_bytes(used) + c::dim("/" + human_bytes(total)), 15));
      }
      // Строка image-движка: что загружено и куда смотрит.
      if (image.is_object() && !image.value("models", json::array()).empty()) {
        const std::string ist = image.value("state", "");
        std::string isum = tr("изо sd-server: ");
        if (ist == "loaded")
          isum += image.value("model", "") + c::dim(tr(" (порт ") +
                                                  std::to_string(image.value("port", 0)) + ")");
        else if (ist == "loading")
          isum += tr("загрузка…");
        else if (ist == "error")
          isum += c::err(image.value("error", tr("ошибка")));
        else
          isum += c::dim(std::string(tr("простой (автостарт: карта ")) +
                         std::to_string(image.value("gpu", 0)) + ")");
        isum = trunc(isum, (size_t)W - 2);
        out.push_back(" " + (ist == "error" ? isum : c::dim(isum)));
      }
      auto gpu = status.value("gpu", json::object());
      uint64_t ram_t = gpu.value("ram_total", (uint64_t)0),
               ram_a = gpu.value("ram_avail", (uint64_t)0);
      std::string tail;
      if (ram_t) {
        uint64_t used = ram_t > ram_a ? ram_t - ram_a : 0;
        tail = "RAM " + human_bytes(used) + "/" + human_bytes(ram_t);
      }
      std::string cc = gpu.value("cc", "");
      if (gpu.value("nvidia", false))
        tail += std::string(tail.empty() ? "" : "  ·  ") + "CUDA" +
                (cc.empty() ? "" : " cc " + cc);
      // gpu.build — «что может железо»; движок — какая сборка реально едет.
      auto eng = status.value("engine", json::object());
      std::string ebuild = eng.value("build", "");
      if (!ebuild.empty()) {
        tail += tr("  ·  движок ") + c::accent(ebuild);
        if (!eng.value("selected", "").empty())
          tail += c::dim("*"); // выбрана вручную, не по железу
      } else if (!gpu.value("build", "").empty())
        tail += tr("  ·  движок ") + gpu.value("build", "");
      if (!tail.empty()) out.push_back(" " + c::dim(tail));
    }

    out.push_back(event_line());
    // F-клавиши по возрастанию, Ctrl-хвостом: keybar_fit вытесняет с конца
    // (кроме «выход»), так что на узких терминалах первыми теряются
    // Ctrl-комбинации, а не F6/F7.
    out.push_back(keybar_fit({{"F1", tr("помощь")}, {"F2", tr("статус")},
                                    {"F3", tr("карточка")},
                                    {"F4", tr("чат")}, {"F5", tr("загрузить")},
                                    {"F6", tr("токены")}, {"F7", tr("каталог")},
                                    {"F8", tr("выгрузить")}, {"F9", tr("движок")},
                                    {"i", tr("изо")}, {"m", tr("метрики")},
                                    {"Ctrl-D", tr("удалить")}, {"Ctrl-U", tr("все")},
                                    {"Ctrl-X", tr("стоп")},
                                    {"F10", tr("выход")}},
                                   W));
    return out;
  }

  // Каталог: раскладка окна catalogui — поиск сверху, результаты, кванты
  // выбранной модели, статус-строка внизу.
  std::vector<std::string> draw_catalog() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    // Стадия 3 — выбор движка: каталог строится от движка (llama — поиск,
    // sd — художники, семьи — паки).
    if (cat_stage == 3) {
      out.push_back(c::hl(tr(" llmhost — каталог: выберите движок ")));
      int vis = H - 3;
      const int n = (int)cat_engines.size();
      if (vis < 1) vis = 1;
      if (cat_ecur < 0) cat_ecur = 0;
      if (cat_ecur >= n) cat_ecur = n - 1;
      for (int i = 0; i < n; ++i) {
        if (i < 0 || i >= (int)cat_engines.size()) continue;
        const auto& e = cat_engines[i];
        std::string body = (i == cat_ecur ? c::accent(" ▶ ") : "   ") +
                           (i == cat_ecur ? c::accent(e.title) : e.title) +
                           c::dim("  ·  " + e.hint);
        out.push_back(lh::ui::trunc(body, (size_t)(W - 1)));
        if ((int)out.size() >= vis + 1) break;
      }
      while ((int)out.size() < H - 2) out.push_back("");
      out.push_back(event_line());
      out.push_back(keybar({{"↑↓", tr("движок")},
                            {"Enter", tr("модели движка")},
                            {"Esc", tr("назад")}}));
      (void)W;
      return out;
    }
    out.push_back(c::hl(tr(" llmhost — каталог моделей ")));
    // Шапка режима: llama и sd — строка ввода; семья — подпись каталога.
    if (cat_mode == 1) {
      out.push_back(" " + c::dim(tr("каталог семьи ") + cat_fam_id + tr(" — выберите модель, Enter/Tab — варианты пака")));
    } else if (cat_mode == 2) {
      out.push_back(" " + c::dim(tr("Художники — имя из каталога или org/repo: ")) +
                    c::accent(cat_query) + (cat_stage == 0 ? c::accent("█") : ""));
    } else {
      out.push_back(" " + c::dim(tr("Поиск по HuggingFace (GGUF): ")) + c::accent(cat_query) +
                    (cat_stage == 0 ? c::accent("█") : ""));
    }

    int body = H - (int)out.size() - 4;  // статус + события + keybar + запас
    int rh = body * 45 / 100, qh = body - rh - 2;
    if (rh < 3) rh = 3;
    if (qh < 3) qh = 3;

    out.push_back(" " +
                  (cat_stage == 1 ? c::accent(tr("РЕЗУЛЬТАТЫ"))
                                  : c::dim(tr("РЕЗУЛЬТАТЫ"))) +
                  " " + c::dim(tr("(↑↓, Enter/Tab — к квантам)")));
    std::vector<std::string> rrows;
    for (auto& r : cat_results) {
      // llama: параметры/скачивания/вердикт по картам; семья и sd — прочерки
      // (колонки одни, чтобы таблица не прыгала между движками).
      std::string v = cat_mode == 0 ? [&] {
        auto fit = r.value("fit", json::object());
        return !fit.value("known", false) ? c::warn(tr("? размер неизвестен"))
                                          : verdict_text(fit);
      }() : std::string("—");
      std::string params = "—";
      if (cat_mode == 0) {
        double p = r.value("fit", json::object()).value("params", 0.0);
        char b[16];
        if (p >= 1e9) { std::snprintf(b, 16, "%.1fB", p / 1e9); params = b; }
        else if (p > 0) { std::snprintf(b, 16, "%.0fM", p / 1e6); params = b; }
      }
      std::string name = cat_mode == 1 ? r.value("label", "?")
                                       : r.value("repo", "?");
      rrows.push_back(" " +
                      pad(trunc(name, (size_t)(W * 3 / 5)),
                          (size_t)(W * 3 / 5)) +
                      "  " + c::dim(pad(params, 6)) + "  " +
                      padl(cat_mode == 0
                               ? human_count(r.value("downloads", (uint64_t)0))
                               : std::string("—"),
                           6) + "  " + v);
    }
    if (rrows.empty()) rrows.push_back(" " + c::dim(tr("(пока пусто)")));
    {
      if (cat_rcur >= (int)rrows.size()) cat_rcur = (int)rrows.size() - 1;
      if (cat_rcur < 0) cat_rcur = 0;
      if (cat_rcur < cat_rscroll) cat_rscroll = cat_rcur;
      if (cat_rcur >= cat_rscroll + rh) cat_rscroll = cat_rcur - rh + 1;
      if (cat_rscroll < 0) cat_rscroll = 0;
      for (int i = cat_rscroll; i < (int)rrows.size() && i < cat_rscroll + rh; ++i)
        out.push_back(i == cat_rcur && cat_stage == 1 ? cursor_line(rrows[i], W) : rrows[i]);
    }

    out.push_back(" " +
                  (cat_stage == 2
                       ? c::accent(tr("КВАНТЫ «") + cat_repo + "»")
                       : c::dim(tr("КВАНТЫ ") + (cat_repo.empty()
                                                 ? tr("(выберите результат)")
                                                 : "«" + cat_repo + "»"))) +
                  " " + c::dim(tr("(F5 — скачать выбранное, F6 — загрузить скачанное)")));
    std::vector<std::string> qrows;
    cat_kinds.clear();
    if (cat_detail.contains("files")) {
      std::string recommended = cat_detail.value("recommended", "");
      for (auto& f : cat_detail.value("files", json::array())) {
        bool is_mmproj = f.value("kind", "quant") == "mmproj";
        bool is_mtp = f.value("kind", "quant") == "mtp";
        std::string quant = f.value("quant", "?");
        if (f.value("parts", 1) > 1) quant += " ×" + std::to_string(f.value("parts", 1));
        bool is_rec = !recommended.empty() && f.value("filter", "") == recommended;
        if (is_rec) quant = "★ " + quant;
        auto fj = f.value("fit", json::object());
        uint32_t mctx = fj.value("max_ctx", 0);
        std::string status;
        if (is_mmproj) {
          status = f.value("downloaded", false)
                       ? tr("скачано ✓ — нужна для картинок (вместе с моделью)")
                       : tr("vision-проекция — нужна для картинок (качается вместе с моделью)");
        } else if (is_mtp) {
          status = f.value("downloaded", false)
                       ? tr("скачано ✓ — включится при загрузке модели")
                       : tr("MTP-модуль — ускоряет генерацию этой модели (~+25%)");
        } else if (cat_mode != 0) {
          // Семья и sd: статус — факт скачивания; вердикт пробы — своя
          // колонка ниже (для sd пробы нет — пак один на все слоты).
          bool downloaded = f.value("downloaded", false);
          status = downloaded ? tr("скачано ✓") : tr("не скачан");
          // Карточка семьи из фактов заголовка пакa: слои и классы слоёв,
          // эксперты на токен (натуральный контекст — своя колонка справа).
          if (cat_mode == 1 && downloaded) {
            const json fcts = f.value("facts", json::object());
            const uint64_t layers = fcts.value("layers", (uint64_t)0);
            if (layers > 0) {
              std::string shape;
              const uint32_t fai = fcts.value("full_attn_interval", 0);
              if (fai > 1 && layers % fai == 0) {
                const uint64_t full = layers / fai;
                const bool qwen4 = fcts.value("arch", "") == "qwen4exp";
                shape = std::to_string(layers) + tr(" слоёв") + " (" +
                        std::to_string(layers - full) + " " +
                        (qwen4 ? "GDN" : tr("рекуррентных")) + " + " +
                        std::to_string(full) + " " +
                        (qwen4 ? "QSA" : tr("полновнимательных")) + "), ";
              } else {
                shape = std::to_string(layers) + tr(" слоёв") + ", ";
              }
              const uint64_t ex = fcts.value("experts", (uint64_t)0);
              const uint64_t eu = fcts.value("expert_used", (uint64_t)0);
              if (ex > 0 && eu > 0)
                shape += std::to_string(eu) + "/" + std::to_string(ex) + " " +
                         tr("экспертов на токен");
              if (!shape.empty())
                status += tr(" · ") + shape;
            }
          }
        } else {
          bool moe_cpu = fj.value("moe_cpu", false),
               dense = fj.value("dense_partial", false);
          bool downloaded = f.value("downloaded", false);
          if (downloaded) status = tr("скачано ✓");
          else if (moe_cpu) status = tr("влезет (MoE: эксперты на CPU)");
          else if (dense)
            status = tr("влезет частично — ") + std::to_string(fj.value("ngl", 0)) + tr(" из ") +
                     std::to_string(fj.value("n_layers", 0)) +
                     tr(" слоёв на GPU, хвост в RAM (медленнее)");
          else if (fj.value("fits", false)) status = tr("можно качать");
          else if (fj.value("partial", false)) status = tr("частично — меньше контекст");
          else status = tr("мимо");
        }
        int kind = (is_mmproj || is_mtp) ? 2
                   : is_rec             ? 1
                   : (!fj.value("fits", false) && !fj.value("partial", false) &&
                      !fj.value("dense_partial", false) && !f.value("downloaded", false))
                         ? 3
                         : 0;
        cat_kinds.push_back(kind);
        std::string colored_quant = kind == 1 ? c::ok(quant)
                                    : kind == 2 ? c::dim(quant)
                                    : kind == 3 ? c::err(quant)
                                                : quant;
        std::string verdict_col =
            (is_mmproj || is_mtp || cat_mode == 2) ? "—" : verdict_text(fj);
        if (cat_mode == 1 && !is_mmproj && !is_mtp) {
          std::lock_guard l(g_famcat_mtx);
          auto it = g_famcat_verdicts.find(f.value("quant", ""));
          if (it != g_famcat_verdicts.end()) {
            verdict_col = it->second == "fits"  ? c::ok(tr("влезет"))
                          : it->second == "ram" ? c::ok(tr("влезет (RAM)"))
                          : it->second == "no"  ? c::err(tr("не влезет"))
                                                : "—"; // «none» — проба не удалась
          } else {
            verdict_col = f.value("downloaded", false) ? c::dim(tr("пробую…")) : "—";
          }
        }
        const uint64_t fsize = f.value("size", (uint64_t)0);
        const std::string size_col =
            (cat_mode != 0 && fsize == 0) ? std::string("—")
                                          : human_bytes(fsize);
        // Колонка контекста: llama — максимум влезающего (оценка), семья —
        // натуральный контекст заголовка пака.
        std::string ctx_col = "—";
        if (!is_mmproj && !is_mtp) {
          if (mctx) ctx_col = tr("до ") + std::to_string(mctx) + tr(" ток.");
          if (cat_mode == 1) {
            const uint64_t cn =
                f.value("facts", json::object()).value("ctx_native", (uint64_t)0);
            if (cn) ctx_col = std::to_string(cn) + tr(" ток.");
          }
        }
        qrows.push_back(" " + pad(colored_quant, 18) + "  " +
                        padl(size_col, 9) + "  " +
                        pad(verdict_col, 26) + "  " +
                        padl(ctx_col, 10) +
                        "  " + c::dim(status));
      }
    }
    if (qrows.empty())
      qrows.push_back(" " + c::dim(cat_repo.empty()
                                       ? tr("(выберите результат — Enter или Tab)")
                                       : tr("(читаю…)")));
    {
      if (cat_qcur >= (int)qrows.size()) cat_qcur = (int)qrows.size() - 1;
      if (cat_qcur < 0) cat_qcur = 0;
      if (cat_qcur < cat_qscroll) cat_qscroll = cat_qcur;
      if (cat_qcur >= cat_qscroll + qh) cat_qscroll = cat_qcur - qh + 1;
      if (cat_qscroll < 0) cat_qscroll = 0;
      for (int i = cat_qscroll; i < (int)qrows.size() && i < cat_qscroll + qh; ++i)
        out.push_back(i == cat_qcur && cat_stage == 2 ? cursor_line(qrows[i], W) : qrows[i]);
    }

    std::string status_row = cat_status;
    if (cat_mode == 1 && cat_stage == 2) {
      // Проба скачанных идёт по очереди (~секунда на вариант): счётчик
      // отвечает на «когда?» — строка без счётчика значит «все готовы».
      int total = 0, have = 0;
      {
        // Пробуются ВСЕ варианты (нескачанные — удалённо): счётчик — по ним.
        std::lock_guard l(g_famcat_mtx);
        for (auto& f : cat_detail.value("files", json::array())) {
          ++total;
          if (g_famcat_verdicts.count(f.value("quant", ""))) ++have;
        }
      }
      if (total > 0 && have < total)
        status_row += c::dim(tr("  ·  проба: ") + std::to_string(have) +
                             tr(" из ") + std::to_string(total) + "…");
    }
    out.push_back(" " + c::accent(tr("статус: ")) + trunc(status_row, (size_t)(W - 10)));
    out.push_back(event_line());
    out.push_back(keybar(
        {{"Enter", cat_stage == 0 ? tr("искать") : cat_stage == 1 ? tr("кванты") : tr("скачать")},
         {"Tab", tr("списки")}, {"F5", tr("скачать")}, {"F6", tr("загрузить")}, {"Esc", tr("назад")}}));
    return out;
  }

  // Чат: лента + ввод, как в chatui («Отправить» → «Стоп»).
  std::vector<std::string> draw_chat() {
    const int W = width(), H = height();
    std::vector<std::string> all;
    for (size_t i = 0; i < tr_text.size(); ++i) {
      int style = i < tr_style.size() ? tr_style[i] : 0;
      // « Вы> » — 5 ячеек, обычный отступ — 2. Режем текст так, чтобы
      // вместе с отступом ряд не вылезал за ширину и не переносился терминалом.
      int indent = style == 2 ? 5 : 2;
      int wrap_w = W - indent;
      if (wrap_w < 1) wrap_w = 1;
      for (auto& piece : hard_wrap(tr_text[i], (size_t)wrap_w)) {
        if (style == 1) all.push_back("  " + c::dim(piece));
        else if (style == 2) all.push_back(" " + c::accent(tr("Вы>")) + " " + piece);
        else all.push_back("  " + piece);
      }
    }
    int body = H - 3; // шапка, ввод, клавиши
    if (body < 1) body = 1;
    auto window = [&](int rows) {
      int max_scroll = (int)all.size() > rows ? (int)all.size() - rows : 0;
      int scroll = chat_scroll;
      if (scroll > max_scroll) scroll = max_scroll;
      if (scroll < 0) scroll = 0;
      int from = (int)all.size() > rows ? (int)all.size() - rows - scroll : 0;
      if (from < 0) from = 0;
      return std::tuple<int, int>{from, scroll};
    };
    auto [from, scroll] = window(body);
    bool hint = from > 0 && body > 1;
    if (hint) {
      --body;
      std::tie(from, scroll) = window(body);
      hint = from > 0;
    }
    chat_scroll = scroll;
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — чат: ") +
                     (chat_model_id.empty() ? tr("модель по умолчанию") : chat_model_id) +
                     (chat_generating ? tr("  ·  генерирую… (Esc — стоп)") : "") + " "));
    if (hint) out.push_back(c::dim(tr("  ↑ ещё ") + std::to_string(from) + tr(" — ↑ или PgUp")));
    for (int i = from; i < from + body && i < (int)all.size(); ++i) out.push_back(all[i]);
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(" " + c::accent(tr("Вы>")) + " " + chat_input +
                  (chat_generating ? c::warn(tr("  …Esc — стоп")) : c::accent("█")));
    out.push_back(keybar({{"Enter", chat_generating ? "…" : tr("отправить")},
                             {"Esc", chat_generating ? tr("стоп") : tr("назад")},
                             {"/clear", tr("новая сессия")}, {"/bye", tr("закрыть чат")},
                             {"↑↓", tr("лента")}}));
    return out;
  }

  // Экран метрик: таблица по-модельно + спарклайн мгновенной скорости
  // декода (дельты токенов/секунд по истории выборок). Модель без телеметрии
  // движка (эмбеддер, только что проснувшийся ребёнок) — прочерки.
  std::vector<std::string> draw_metrics() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — метрики движка ")));
    out.push_back(" " + c::dim(tr("источник: /metrics детей через демон; обновление "
                                  "каждые 2 с; промпт прокси — с кэшированными, "
                                  "движок — без")));
    out.push_back("");
    out.push_back(" " + c::dim(pad(tr("модель"), 36) + "  " +
                               pad(tr("декод тк/с"), 10) + " " +
                               pad(tr("префилл"), 9) + " " +
                               pad(tr("приём"), 6) + " " +
                               pad(tr("декод ткн"), 9) + " " +
                               pad(tr("промпт"), 10) + " " + tr("запр.")));
    for (auto& [id, r] : met_rows) {
      char b1[32], b2[32], b3[32];
      std::snprintf(b1, sizeof b1, "%.1f", r.dec_tps);
      std::snprintf(b2, sizeof b2, "%.1f", r.prompt_tps);
      std::snprintf(b3, sizeof b3, "%.2f",
                    r.spec_draft > 0 ? r.spec_acc / r.spec_draft : 0.0);
      out.push_back(" " + pad(trunc(id, 36), 36) + "  " +
                    pad(r.dec_tps > 0 ? b1 : "—", 10) + " " +
                    pad(r.prompt_tps > 0 ? b2 : "—", 9) + " " +
                    pad(r.spec_draft > 0 ? b3 : "—", 6) + " " +
                    pad(r.dec_tok > 0 ? fmt_u64(r.dec_tok) : "—", 9) + " " +
                    pad(r.prompt_tok > 0 ? fmt_u64((double)r.prompt_tok) : "—", 10) +
                    " " + (r.reqs > 0 ? fmt_u64((double)r.reqs) : "—"));
      // Спарклайн мгновенной скорости: дельты по истории выборок.
      auto h = met_hist.find(id);
      if (h != met_hist.end() && h->second.size() >= 2) {
        std::vector<double> inst;
        for (size_t i = 1; i < h->second.size(); ++i) {
          const double dt = h->second[i].first - h->second[i - 1].first;
          const double ds = h->second[i].second - h->second[i - 1].second;
          if (ds >= 0.5) inst.push_back(dt / ds);
        }
        if (!inst.empty()) {
          char b4[32];
          std::snprintf(b4, sizeof b4, "%.1f", inst.back());
          out.push_back("   " + c::dim(sparkline(inst)) + " " +
                        c::dim(std::string(tr("сейчас ")) + b4 + " тк/с"));
        }
      }
    }
    if (met_rows.empty())
      out.push_back(" " + c::dim(tr("(нет моделей с трафиком — счётчики пусты)")));
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    out.push_back(keybar({{"Esc", tr("назад")}, {"m", tr("обновить")},
                                {"F10", tr("выход")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_tokens() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — токены доступа к /v1 ")));
    out.push_back(" " + c::dim(tr("Именованные ключи OpenAI-порта (api_tokens.json); пока "
                               "они есть, /v1 отвечает только по ним.")));
    std::vector<std::string> all;
    for (auto& t : tokens_list) {
      all.push_back(pad(trunc(t.value("name", "?"), 20), 20) + "  " +
                    c::dim(t.value("token", "?")) + "  " +
                    c::dim(tr("создан ") + t.value("created_at", "—")) +
                    (t.value("last_used", "").empty()
                         ? ""
                         : c::dim(tr("  ·  использован ") + t.value("last_used", ""))));
    }
    if (all.empty()) all.push_back(" " + c::dim(tr("(токенов нет — Enter создаёт первый)")));
    int vis = H - (int)out.size() - 3;
    if (vis < 1) vis = 1;
    if (tok_cur < tok_scroll) tok_scroll = tok_cur;
    if (tok_cur >= tok_scroll + vis) tok_scroll = tok_cur - vis + 1;
    if (tok_scroll < 0) tok_scroll = 0;
    for (int i = tok_scroll; i < (int)all.size() && i < tok_scroll + vis; ++i)
      out.push_back(i == tok_cur ? cursor_line(all[i], W) : all[i]);
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    out.push_back(
        keybar({{"Enter", tr("создать")}, {"F8", tr("отозвать")}, {"Esc", tr("назад")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_token_input() {
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — новый токен /v1 ")));
    out.push_back("");
    out.push_back(tr(" Имя (буквы/цифры/-_. ): ") + token_name + c::accent("█"));
    out.push_back(" " + c::dim(tr("Значение сгенерируется само и показывается в списке —")));
    out.push_back(" " + c::dim(tr("клиенты передают его как Bearer-ключ OpenAI-порта.")));
    out.push_back(keybar({{"Enter", tr("создать")}, {"Esc", tr("отмена")}}));
    return out;
  }

  // Раздел «Изображения»: каталог художников (image::scan), статус слота,
  // загрузка/выгрузка/удаление и инлайн-ввод источника pull. Прогресс скачивания
  // рисуется общим event_line() (он знает про /v0/pull независимо от kind).
  std::vector<std::string> draw_images() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — изображения (художники) ")));
    if (img_typing) {
      out.push_back("");
      out.push_back(tr(" Имя каталога или org/repo: ") + img_input + c::accent("█"));
      out.push_back(" " + c::dim(tr("Конвенция своего репо: recipes/*.json + diffusion_models/ +")));
      out.push_back(" " + c::dim(tr("text_encoders/ + vae/ — по одному файлу на слот.")));
    } else {
      const std::string st = img_state();
      if (st == "loaded")
        out.push_back(std::string(" ") + tr("движок: загружена «") + c::ok(img_active()) +
                      tr("», порт ") + std::to_string(image.value("port", 0)));
      else if (st == "loading")
        out.push_back(" " + c::warn(tr("движок: загрузка…")));
      else if (st == "error")
        out.push_back(" " + c::err(tr("движок: ошибка — ") + image.value("error", std::string())));
      else if (!image.value("engine", json::object()).value("found", false))
        out.push_back(" " + c::warn(tr("движок sd-server не установлен — I: установить (lhctl engine install sd)")));
      else
        out.push_back(" " + c::dim(tr("движок: не загружен (автостарт при первом запросе)")));
      auto models = image.value("models", json::array());
      std::vector<std::string> list;
      for (auto& m : models) {
        char gb[32];
        // gb — готовая строка (%s): printf с char[] на %.1f падал сегфолтом
        // (та же грабля, что в print_image_status).
        std::snprintf(gb, sizeof(gb), "%.1f", m.value("bytes", 0ull) / 1073741824.0);
        std::string id = m.value("id", "");
        const bool resident = st == "loaded" && img_active() == id;
        std::string line = " " + pad(trunc(id, 16), 16) + "  " +
                           pad(trunc(m.value("name", ""), 26), 26) + "  " +
                           padl(std::string(gb) + tr(" ГиБ"), 9) + "  " +
                           c::dim(tr("шаги ") + std::to_string(m.value("steps", -1)) + " · " +
                                  m.value("sampler", "—"));
        if (resident) line += "  " + c::ok(tr("· в памяти"));
        list.push_back(std::move(line));
      }
      if (list.empty())
        list.push_back(" " + c::dim(tr("(каталог пуст — скачайте: p)")));
      int vis = H - (int)out.size() - 3;
      if (vis < 1) vis = 1;
      if (img_cur < img_scroll) img_scroll = img_cur;
      if (img_cur >= img_scroll + vis) img_scroll = img_cur - vis + 1;
      if (img_scroll < 0) img_scroll = 0;
      for (int i = img_scroll; i < (int)list.size() && i < img_scroll + vis; ++i)
        out.push_back(i == img_cur ? cursor_line(list[i], W) : list[i]);
    }
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    if (img_typing)
      out.push_back(keybar({{"Enter", tr("скачать")}, {"Esc", tr("отмена")}}));
    else if (!image.value("engine", json::object()).value("found", false))
      // Движка нет: загрузка/удаление художника бессмысленны — предлагаем
      // доустановку (скачивание моделей оставляем — оно честно подскажет).
      out.push_back(keybar({{"I", tr("установить движок")},
                            {"p", tr("скачать")},
                            {"Esc", tr("назад")}}));
    else
      // Клавиша I доступна всегда (и как «обновить» поверх установленного) —
      // чип показываем в обоих раскладах, иначе подсказка и действие
      // расходятся (аудит 01.12, М4).
      out.push_back(keybar({{"Enter/F5", tr("загрузить")},
                            {"u", tr("выгрузить")},
                            {"p", tr("скачать")},
                            {"F8", tr("удалить")},
                            {"I", tr("обновить движок")},
                            {"Esc", tr("назад")}}));
    (void)W;
    return out;
  }

  // F2: подробный статус модели из /v0/status — слоты, живые аргументы
  // ребёнка, состояния. Курсорная модель — первой, остальные загруженные следом.
  void open_model_stat() {
    if (rows.empty()) { say(tr("реестр пуст"), true); return; }
    const std::string sel_id = rows[cursor].id;
    auto st = get("/v0/status");
    json sel, loaded_arr = json::array();
    for (auto& m : st.value("models", json::array())) {
      if (m.value("state", "") != "loaded") continue;
      if (m.value("id", "") == sel_id) sel = m;
      else loaded_arr.push_back(m);
    }
    stat_lines.clear();
    auto push_slot = [&](const json& m) {
      stat_lines.push_back(c::hl(tr("Модель: ") + m.value("id", "?")));
      stat_lines.push_back(
          tr(" порт ") + std::to_string(m.value("port", 0)) +
          (m.value("pid", 0) ? "  ·  pid " + std::to_string(m.value("pid", 0)) : ""));
      if (m.contains("error") && !m["error"].get<std::string>().empty())
        stat_lines.push_back(" " + c::err(tr("ошибка: ") + m["error"].get<std::string>()));
      for (auto& kv : lh::fmt::slot_args_pairs(m["args"]))
        stat_lines.push_back(" " + c::dim(pad(kv.first + ":", 26)) + kv.second);
      stat_lines.push_back("");
    };
    if (!sel.is_null() && sel.value("state", "") == "loaded") push_slot(sel);
    for (auto& m : loaded_arr) push_slot(m);
    // Резиденты descriptor-семей: в .models живут только llama-слоты,
    // семья — в .families.<id>.resident; прежде F2 говорил «загруженных
    // моделей нет» при загруженном b-паке.
    for (auto& [fid, fd] : st.value("families", json::object()).items()) {
      const json res = fd.value("resident", json::object());
      const std::string rst = res.value("state", "");
      if (rst.empty() || rst == "Unloaded") continue;
      stat_lines.push_back(c::hl(tr("Модель: ") + res.value("model", "?") +
                                 c::dim(" (" + fid + ")")));
      std::string line = tr(" порт ") + std::to_string(res.value("port", 0));
      const json cards = res.value("cards", json::array());
      if (!cards.empty()) {
        std::string cl;
        for (auto& cidx : cards) {
          if (!cl.empty()) cl += ",";
          cl += std::to_string(cidx.get<int>());
        }
        line += std::string("  ·  ") + tr("карты") + " " + cl;
      }
      const uint64_t bts = res.value("bytes", (uint64_t)0);
      if (bts) line += "  ·  " + human_bytes(bts);
      stat_lines.push_back(line);
      if (rst == "Asleep")
        stat_lines.push_back(
            " " + c::dim(tr("спит — VRAM отдана, первый запрос разбудит")));
      else if (rst == "Waking")
        stat_lines.push_back(" " + c::dim(tr("пробуждается…")));
      else if (rst == "Loading")
        stat_lines.push_back(" " + c::dim(tr("загружается…")));
      else if (rst == "Error")
        stat_lines.push_back(
            " " + c::err(tr("ошибка загрузки — подробнее в карточке")));
      stat_lines.push_back("");
    }
    if (stat_lines.empty()) {
      stat_lines.push_back(c::dim(tr("загруженных моделей нет — F5 загрузит выбранную")));
      stat_lines.push_back("");
      stat_lines.push_back(c::dim(tr("модель курсора: ") + sel_id));
    }
    stat_scroll = 0;
    scr = Scr::ModelStat;
  }

  std::vector<std::string> draw_model_stat() {
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — статус модели ")));
    int vis = height() - 3;
    if (vis < 1) vis = 1;
    if (stat_scroll > (int)stat_lines.size()) stat_scroll = (int)stat_lines.size();
    for (int i = stat_scroll; i < stat_scroll + vis && i < (int)stat_lines.size(); ++i)
      out.push_back(stat_lines[i]);
    while ((int)out.size() < height() - 2) out.push_back("");
    out.push_back(keybar({{"F2/Esc", tr("назад")}, {"↑↓", tr("прокрутка")}}));
    return out;
  }

  std::vector<std::string> draw_card() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — карточка модели ")));
    int vis = H - 3;
    if (card_scroll > (int)card_lines.size()) card_scroll = (int)card_lines.size();
    for (int i = card_scroll; i < (int)card_lines.size() && i < card_scroll + vis; ++i)
      out.push_back(card_lines[i]);
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    if (card_fam != "llama")
      out.push_back(keybar({{"Esc", tr("назад")},
                            {"C", "ctx"},
                            {"T", "thinking"},
                            {"N", tr("спекуляция")},
                            {"S", tr("настройки")},
                            {"↑↓", tr("прокрутка")}}));
    else
      out.push_back(keybar({{"Esc", tr("назад")},
                                {"C", "ctx"},
                                {"G", tr("карта")},
                                {"M", tr("mtp-режим")},
                                {"V", "vision"},
                                {"T", "thinking"},
                                {"P", "precision"},
                                {"N", tr("глубина")},
                                {"↑↓", tr("прокрутка")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_engine() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — движки ")));
    int vis = H - 3;
    const int n = (int)eng_list.size();
    if (vis < 1) vis = 1;
    if (eng_ecur < eng_escroll) eng_escroll = eng_ecur;
    if (eng_ecur >= eng_escroll + vis) eng_escroll = eng_ecur - vis + 1;
    if (eng_escroll > n - vis) eng_escroll = n - vis;
    if (eng_escroll < 0) eng_escroll = 0;
    for (int i = eng_escroll; i < n && i < eng_escroll + vis; ++i) {
      const auto& e = eng_list[i];
      std::string body = (i == eng_ecur ? c::accent(" ▶ ") : "   ") +
                         (i == eng_ecur ? c::accent(e.title) : e.title) + " — " + e.status;
      out.push_back(lh::ui::trunc(body, (size_t)(W - 1)));
    }
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    out.push_back(keybar({{"↑↓", tr("движок")},
                          {"Enter/F5", tr("команды")},
                          {"Esc", tr("назад")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_eng_menu() {
    // Шапка (установлен/актуальный) закреплена сверху и видна всегда; пункты
    // при нехватке высоты сжимаются до одной строки, иначе — окно со скроллом.
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — команды движка ")));
    for (auto& l : eng_menu_header()) out.push_back(l);
    out.push_back("");
    int avail = H - (int)out.size() - 2; // событие + подсказки клавиш
    if (avail < 1) avail = 1;
    const int n = (int)eng_menu.size();
    auto item_pretty = [&](int i) {
      const auto& a = eng_menu[i];
      return std::vector<std::string>{
          (i == eng_mcur ? c::accent(" ▶ ") : "   ") +
              (i == eng_mcur ? c::accent(a.title) : a.title),
          c::dim("     " + a.cmd), ""};
    };
    auto item_compact = [&](int i) {
      const auto& a = eng_menu[i];
      std::string body = (i == eng_mcur ? c::accent(" ▶ ") : "   ") +
                      (i == eng_mcur ? c::accent(a.title) : a.title) +
                         c::dim("  ·  " + a.cmd);
      return std::vector<std::string>{lh::ui::trunc(body, (size_t)(W - 1))};
    };
    // Формат: красивый (3 строки на пункт) → компактный (1) → окно скролла.
    bool compact = n * 3 > avail;
    if (n <= avail) {
      for (int i = 0; i < n; ++i) {
        auto v = compact ? item_compact(i) : item_pretty(i);
        out.insert(out.end(), v.begin(), v.end());
      }
    } else {
      int window = avail;
      if (eng_mcur < eng_scroll) eng_scroll = eng_mcur;
      if (eng_mcur >= eng_scroll + window) eng_scroll = eng_mcur - window + 1;
      if (eng_scroll > n - window) eng_scroll = n - window;
      if (eng_scroll < 0) eng_scroll = 0;
      for (int i = eng_scroll; i < eng_scroll + window && i < n; ++i) {
        auto v = item_compact(i);
        out.insert(out.end(), v.begin(), v.end());
      }
    }
    while ((int)out.size() < H - 2) out.push_back("");
    // Перелив — не иллюзия: кадр с лишними строками уезжает за верх экрана.
    if ((int)out.size() > H - 2) out.resize(H - 2);
    out.push_back(event_line());
    out.push_back(keybar({{"↑↓", tr("выбор")}, {"Enter", tr("выполнить")}, {"Esc", tr("назад")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_eng_input() {
    const int W = width(), H = height();
    Panel p(eng_reason_ask ? tr("Причина пина") : tr("Обновить на конкретный релиз"));
    if (eng_reason_ask) {
      p.line(tr("Зачем двигается пин — строка в историю пинов (пусто — без причины):"));
      p.line("  " + c::accent(eng_reason) + "_");
      p.hr();
      p.line(c::dim(tr("например: «#33626 — словарь qwen4»; запись увидите рядом")));
      p.line(c::dim(tr("с датой и старым тегом (lhctl engine status, история демона)")));
    } else {
      p.line(tr("Тег релиза llama.cpp (bNNNNN), пусто — последний:"));
      p.line("  " + c::accent(eng_input) + "_");
      p.hr();
      p.line(c::dim(tr("пин переписывает manifest.json (SHA256 из GitHub API);")));
      p.line(c::dim(tr("установка — следом, активной сборкой")));
    }
    std::string body = p.render(std::min(W, 72));
    std::vector<std::string> all;
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) all.push_back(line);
      pos = nl + 1;
    }
    int top = (H - (int)all.size()) / 2;
    if (top < 0) top = 0;
    std::vector<std::string> out((size_t)top, "");
    for (auto& l : all) out.push_back(l);
    while ((int)out.size() < H - 1) out.push_back("");
    out.push_back(keybar({{"Enter", tr("пин + установить")}, {"Esc", tr("отмена")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_ctx_input() {
    const int W = width(), H = height();
    Panel p(tr("Ручной контекст"));
    p.line(tr("Модель: ") + ctx_id);
    p.line(c::dim(tr("  сейчас: ")) + (ctx_cur ? std::to_string(ctx_cur) + tr(" токенов (вручную)")
                                         : tr("авто — умная настройка")) +
           (ctx_plan ? c::dim(tr("  ·  план ") + std::to_string(ctx_plan)) : ""));
    p.line("");
    p.line(tr("Новые токены (число) или auto — снять ручной ctx:"));
    p.line("  " + c::accent(ctx_input) + "_");
    std::string body = p.render(std::min(W, 72));
    std::vector<std::string> all;
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) all.push_back(line);
      pos = nl + 1;
    }
    int top = (H - (int)all.size()) / 2;
    if (top < 0) top = 0;
    std::vector<std::string> out((size_t)top, "");
    for (auto& l : all) out.push_back(l);
    while ((int)out.size() < H - 1) out.push_back("");
    out.push_back(keybar({{"Enter", tr("применить")}, {"Esc", tr("отмена")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_gpu_input() {
    const int W = width(), H = height();
    Panel p(tr("Карта модели"));
    p.line(tr("Модель: ") + ctx_id);
    p.line(c::dim(tr("  сейчас: ")) +
           (card_gpu >= 0 ? tr("карта ") + std::to_string(card_gpu) +
                                tr(" (вручную)")
                          : tr("авто — решает планировщик")));
    // Доступные карты — из живого статуса («не обещать того, чего нет»).
    std::string gpus;
    for (auto& g : status.value("gpus", json::array())) {
      if (!gpus.empty()) gpus += "  ·  ";
      gpus += "#" + std::to_string(g.value("index", 0)) + " " +
              g.value("name", "");
    }
    if (!gpus.empty()) p.line(c::dim(tr("  карты: ") + gpus));
    p.line("");
    p.line(tr("Номер карты или auto — снять привязку:"));
    p.line("  " + c::accent(gpu_input) + "_");
    std::string body = p.render(std::min(W, 72));
    std::vector<std::string> all;
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) all.push_back(line);
      pos = nl + 1;
    }
    int top = (H - (int)all.size()) / 2;
    if (top < 0) top = 0;
    std::vector<std::string> out((size_t)top, "");
    for (auto& l : all) out.push_back(l);
    while ((int)out.size() < H - 1) out.push_back("");
    out.push_back(keybar({{"Enter", tr("применить")}, {"Esc", tr("отмена")}}));
    return out;
  }

  std::vector<std::string> draw_confirm() {
    const int W = width(), H = height();
    Panel p(tr("Подтверждение"));
    if (rm_force_unload) {
      p.line(tr("«") + rm_id + tr("» занята генерацией — снять принудительно?"));
      p.line(c::err(tr("ВСЕ генерации этой модели обрываются")) +
             c::dim(tr(" — для всех клиентов.")));
    } else if (rm_is_image) {
      p.line(tr("Удалить художника «") + img_rm_id + tr("» с диска"));
      p.line(c::dim(tr("  файлы слотов, рецепт (если свободен) и запись привязки")));
      // Расшаренные компоненты: VAE/энкодеры/проектор общие у семейств —
      // демон их не удаляет, диалог предупреждает заранее.
      for (const auto& l : img_rm_shared) p.line(c::dim(tr("  ") + l));
      p.line(c::err(tr("БЕЗВОЗВРАТНО")) +
             c::dim(tr("? Загруженную модель демон сначала остановит.")));
    } else {
      p.line(tr("Удалить «") + rm_id + "» (" + human_bytes(rm_size) + tr(") с диска"));
      for (auto& c : rm_comp) p.line(c::dim(tr("  вместе с ней: ") + c));
      p.line(c::err(tr("БЕЗВОЗВРАТНО")) + c::dim(tr("? Файл .gguf нельзя будет восстановить.")));
    }
    std::string body = p.render(std::min(W, 72));
    std::vector<std::string> all;
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) all.push_back(line);
      pos = nl + 1;
    }
    int top = (H - (int)all.size()) / 2;
    if (top < 0) top = 0;
    std::vector<std::string> out((size_t)top, "");
    for (auto& l : all) out.push_back(l);
    while ((int)out.size() < H - 1) out.push_back("");
    out.push_back(keybar({{"Enter", rm_force_unload ? tr("снять") : tr("удалить")},
                                {"Esc", tr("отмена")}}));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_pull_confirm() {
    const int W = width(), H = height();
    Panel p(tr("Смета скачивания"));
    uint64_t comp_bytes = 0;
    for (const auto& it : pull_plan.value("items", json::array())) {
      std::string kind = it.value("kind", "");
      std::string path = it.value("path", "");
      size_t sl = path.find_last_of("/\\");
      std::string base = sl == std::string::npos ? path : path.substr(sl + 1);
      uint64_t sz = it.value("size", (uint64_t)0);
      if (kind == "mtp" || kind == "mmproj") comp_bytes += sz;
      p.line((kind == "trunk" ? std::string() : std::string("  ")) +
             lh::fmt::pull_kind_label(kind) + ": " + base + " (" + human_bytes(sz) + ")");
    }
    p.line(c::hl(tr("итого: ")) + human_bytes(pull_plan.value("total", (uint64_t)0)));
    if (pull_kind != "image" && comp_bytes > 0)
      p.line(c::dim(tr("спутники добавят ") + human_bytes(comp_bytes) +
                    tr(" — s: качать без них")));
    std::string body = p.render(std::min(W, 72));
    std::vector<std::string> all;
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) all.push_back(line);
      pos = nl + 1;
    }
    int top = (H - (int)all.size()) / 2;
    if (top < 0) top = 0;
    std::vector<std::string> out((size_t)top, "");
    for (auto& l : all) out.push_back(l);
    while ((int)out.size() < H - 1) out.push_back("");
    std::vector<std::pair<std::string, std::string>> keys = {{"Enter", tr("скачать")}};
    if (pull_kind != "image" && comp_bytes > 0)
      keys.push_back({"s", tr("без спутников")});
    keys.push_back({"Esc", tr("отмена")});
    out.push_back(keybar_fit(keys, W));
    (void)W;
    return out;
  }

  std::vector<std::string> draw_help() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — управление (клавиши) ")));
    for (std::string l : {
             tr("ГЛАВНЫЙ ЭКРАН"),
             tr("  ↑↓, PgUp/PgDn     выбор модели"),
             tr("  Enter, F3         карточка модели (C — ручной ctx: число или auto;\n"
                "                    M — mtp-режим, V — vision, T — thinking,\n"
                "                    P — precision-first, N — глубина черновика)"),
             tr("  F4                чат с выбранной моделью (лента; Enter — отправить,"),
             tr("                    Esc во время генерации — стоп; ↑↓/PgUp — лента;"),
             tr("                    /clear, /bye)"),
             tr("  F5                загрузить выбранную"),
             tr("  F6                токены доступа к /v1 (создать/отозвать)"),
             tr("  F7                каталог: выбор движка → модели (llama — поиск"),
             tr("                    и кванты, sd — художники, семьи — паки с HF)"),
             tr("  F8, u             выгрузить выбранную"),
             tr("  F9                движки: список всех (llama, sd, семьи),"),
             tr("                    Enter — команды выбранного"),
             tr("  i                 художники (изображения): каталог, загрузка/удаление"),
             tr("  Ctrl-D            удалить модель с диска (mmproj/MTP и шарды — с ней)"),
             tr("  Ctrl-U            выгрузить все"),
             tr("  Ctrl-X            остановить идущее скачивание (любой экран)"),
             tr("  F10, q, Ctrl-C    выход (демон продолжает работать)"),
             tr("КАТАЛОГ (как окно каталога Windows-версии)"),
             tr("  Enter             у результата — показать кванты; у кванта — скачать"),
             tr("  F5 / F6           скачать выбранное / загрузить скачанное"),
             tr("ИЗОБРАЖЕНИЯ (художники)"),
             tr("  I                 установить sd-движок, если его нет (release-ассет)"),
             tr("  Enter/F5          загрузить выбранного (к нему идут запросы /v1/images)"),
             tr("  u                 остановить движок (выгрузить)"),
             tr("  p                 скачать: имя каталога или org/repo — скаут соберёт"),
             tr("                    много-репо раскладку сам; одно-репо — по конвенции"),
             tr("  F8                удалить с диска (загруженную демон выгрузит сам);"),
             tr("                    общие с другими художниками компоненты остаются"),
             "",
             tr("Слова — те же, что в Windows-версии: «в памяти», «грузится…»,"),
             tr("«не загрузилась». Данные обновляются сами раз в секунду."),
         }) {
      out.push_back(" " + c::dim(l));
    }
    while ((int)out.size() < H - 2) out.push_back("");
    out.push_back(event_line());
    out.push_back(keybar({{"Esc", tr("назад")}}));
    (void)W;
    return out;
  }

  void draw() {
    std::vector<std::string> out;
    switch (scr) {
      case Scr::Main: out = draw_main(); break;
      case Scr::Catalog: out = draw_catalog(); break;
      case Scr::Chat: out = draw_chat(); break;
      case Scr::Tokens: out = draw_tokens(); break;
      case Scr::TokenInput: out = draw_token_input(); break;
      case Scr::Card: out = draw_card(); break;
      case Scr::ModelStat: out = draw_model_stat(); break;
      case Scr::Metrics: out = draw_metrics(); break;
      case Scr::Engine: out = draw_engine(); break;
      case Scr::EngMenu: out = draw_eng_menu(); break;
      case Scr::EngInput: out = draw_eng_input(); break;
      case Scr::CtxInput: out = draw_ctx_input(); break;
      case Scr::GpuInput: out = draw_gpu_input(); break;
      case Scr::ConfirmRm: out = draw_confirm(); break;
      case Scr::ConfirmPull: out = draw_pull_confirm(); break;
      case Scr::Help: out = draw_help(); break;
      case Scr::Onboard: out = draw_onboard(); break;
      case Scr::Settings: out = draw_settings(); break;
      case Scr::Images: out = draw_images(); break;
    }
    draw_lines(out);
  }

  // true — выход из интерфейса.
  // Окно UTF-8 (kprev) живёт в Tui: handle получает его значение НА ВХОДЕ
  // (prev) и обновляет член на выходе — цикл лишь пробрасывает.
  bool handle(Key k, char ch) {
    const unsigned char prev = kprev;
    kprev = k == Key::Char ? (unsigned char)ch : 0;
    if (k == Key::None) return false;
    if (k == Key::F10 || k == Key::CtrlC) return true;
    // Остановка скачивания доступна с любого экрана: строка прогресса общая.
    if (k == Key::CtrlX && !pull.is_null() && !pull.empty()) {
      auto res = cli.Delete("/v0/pull", hdrs, "", "text/plain");
      if (!res) say(tr("демон не отвечает"), true);
      else if (res->status >= 400) say(error_message(res->body), true);
      else say(tr("остановка скачивания…"));
      return false;
    }
    switch (scr) {
      case Scr::Onboard: {
        if (ob_stage == "installing") return false;  // установка не прерывается
        if (k == Key::Esc) onboard_finish("later");
        else if (k == Key::Up) { if (ob_cur > 0) --ob_cur; }
        else if (k == Key::Down) { if (ob_cur < 3) ++ob_cur; }
        else if (k == Key::Enter) onboard_start();
        break;
      }
      case Scr::Settings: {
        auto rows = settings_rows();
        if (set_inputting) {
          if (k == Key::Enter) settings_commit();
          else if (k == Key::Esc) {
            set_inputting = false;
            set_input.clear();
            set_edit_key.clear();
          } else if (k == Key::Backspace) {
            while (!set_input.empty() && (set_input.back() & 0xC0) == 0x80)
              set_input.pop_back();
            if (!set_input.empty()) set_input.pop_back();
          } else if (k == Key::Char && (unsigned char) ch >= 0x20 &&
                     set_input.size() < 64) {
            set_input.push_back(ch);
          }
          break;
        }
        if (k == Key::Esc) scr = Scr::Card;
        else if (k == Key::Up) { if (set_cur > 0) --set_cur; }
        else if (k == Key::Down) { if (set_cur + 1 < (int) rows.size()) ++set_cur; }
        else if (k == Key::Enter) {
          if (set_cur < (int) rows.size()) {
            const auto& [key, spec] = rows[(size_t) set_cur];
            const std::string rule = spec.value("rule", "");
            if (rule.rfind("enum:", 0) == 0 || rule == "switch")
              settings_cycle(key, spec);
            else {
              set_edit_key = key;
              set_input = spec.value("value", "");
              set_inputting = true;
            }
          }
        }
        break;
      }
      case Scr::Main: {
        switch (k) {
          case Key::Up: if (cursor > 0) --cursor; break;
          case Key::Down: if (cursor + 1 < (int)rows.size()) ++cursor; break;
          case Key::PgUp: cursor -= height() / 2; if (cursor < 0) cursor = 0; break;
          case Key::PgDn: cursor += height() / 2; break;
          case Key::Home: cursor = 0; break;
          case Key::End: cursor = (int)rows.size() - 1; break;
          case Key::Enter: case Key::F3: open_card(); break;
          case Key::F2: open_model_stat(); break;
          case Key::F4: open_chat(); break;
          case Key::F5: action_load(); break;
          case Key::F7: cat_open_engines(); break;
          case Key::F6: tokens_reload(); scr = Scr::Tokens; break;
          case Key::F8: action_unload(false); break;
          case Key::CtrlU: action_unload(true); break;
          case Key::CtrlD: action_rm_begin(); break;
          case Key::F9: open_engine(); scr = Scr::Engine; break;
          case Key::F1: scr = Scr::Help; break;
          case Key::Char:
            if (ch == 'l') action_load();
            else if (ch == 'u') action_unload(false);
            else if (ch == 'c') open_chat();
            else if (ch == 'm' || key_seq(prev, ch, "ь")) scr = Scr::Metrics;
            else if (ch == 'i') { img_typing = false; img_input.clear(); scr = Scr::Images; }
            else if (ch == 'q' || key_seq(prev, ch, "й")) return true;
            break;
          default: break;
        }
        break;
      }
      case Scr::Catalog: {
        switch (k) {
          case Key::Up:
            if (cat_stage == 3) { if (cat_ecur > 0) --cat_ecur; }
            else if (cat_stage == 1) { if (cat_rcur > 0) --cat_rcur; }
            else if (cat_stage == 2) { if (cat_qcur > 0) --cat_qcur; }
            break;
          case Key::Down:
            if (cat_stage == 3) {
              if (cat_ecur + 1 < (int)cat_engines.size()) ++cat_ecur;
            } else if (cat_stage == 1) {
              if (cat_rcur + 1 < (int)cat_results.size()) ++cat_rcur;
            } else if (cat_stage == 2) {
              ++cat_qcur;
            }
            break;
          case Key::Tab:
            if (cat_stage == 0) {
              if (cat_mode == 2) cat_fetch_aliases();
              else cat_stage = 1;
            } else if (cat_stage == 1) {
              cat_fetch_detail();
            } else cat_stage = 1;
            break;
          case Key::Enter:
            if (cat_stage == 3) {
              if (cat_ecur < (int)cat_engines.size()) {
                const CatEngine& e = cat_engines[cat_ecur];
                if (e.kind == 0) {
                  cat_mode = 0;
                  cat_stage = 0;
                  cat_query.clear();
                  cat_results = json::array();
                  cat_detail = json::object();
                  cat_rcur = cat_rscroll = cat_qcur = cat_qscroll = 0;
                } else if (e.kind == 1) {
                  cat_open_family(e.id);
                } else {
                  cat_open_sd();
                }
              }
            } else if (cat_stage == 0) {
              // sd: текст в строке — сразу смета по org/repo, пусто — каталог
              if (cat_mode == 2) {
                if (!cat_query.empty()) cat_pull();
                else cat_fetch_aliases();
              } else cat_start_search();
            } else if (cat_stage == 1) {
              cat_fetch_detail(); // у всех движков Enter — панель вариантов
            } else cat_pull();
            break;
          case Key::F5:
            if (cat_stage == 2) cat_pull();
            else if (cat_stage == 1 && cat_mode == 2) cat_pull();
            break;
          case Key::F6: if (cat_stage == 2) cat_load_downloaded(); break;
          case Key::Esc:
            if (cat_stage == 3) scr = Scr::Main;
            else if (cat_stage == 0 || cat_stage == 1) cat_open_engines();
            else cat_stage = 1;
            break;
          case Key::Char:
            if (cat_stage == 0 && cat_mode != 1) {
              if ((unsigned char)ch >= 0x20) cat_query += ch;
            } else if (ch == 'q') scr = Scr::Main;
            break;
          case Key::Backspace:
            if (cat_stage == 0 && cat_mode != 1) {
              while (!cat_query.empty() && (cat_query.back() & 0xC0) == 0x80)
                cat_query.pop_back();
              if (!cat_query.empty()) cat_query.pop_back();
            }
            break;
          default: break;
        }
        break;
      }
      case Scr::Chat: {
        if (chat_generating) {
          if (k == Key::Esc) chat_abort = true;  // подхватит receiver
          return false;
        }
        switch (k) {
          case Key::Esc: scr = Scr::Main; break;
          case Key::Enter: chat_send(); break;
          case Key::Backspace: {
            while (!chat_input.empty() && (chat_input.back() & 0xC0) == 0x80)
              chat_input.pop_back();
            if (!chat_input.empty()) chat_input.pop_back();
            break;
          }
          case Key::Up: case Key::Down: case Key::PgUp: case Key::PgDn:
          case Key::Home: case Key::End:
            chat_scroll_key(k);
            break;
          case Key::Char:
            if ((unsigned char)ch >= 0x20) chat_input += ch;
            break;
          default: break;
        }
        break;
      }
      case Scr::Tokens: {
        switch (k) {
          case Key::Esc: scr = Scr::Main; break;
          case Key::Enter: token_name.clear(); scr = Scr::TokenInput; break;
          // F8 + Ctrl-D — как удаление художника: Del на mac не доезжает
          // (клавиша «Delete» шлёт Backspace), Del оставлен алиасом для Linux.
          case Key::F8: case Key::CtrlD: case Key::Del: token_revoke(); break;
          case Key::Up: if (tok_cur > 0) --tok_cur; break;
          case Key::Down: if (tok_cur + 1 < (int)tokens_list.size()) ++tok_cur; break;
          default: break;
        }
        break;
      }
      case Scr::TokenInput: {
        if (k == Key::Enter) {
          token_add();
          scr = Scr::Tokens;
        } else if (k == Key::Esc) {
          scr = Scr::Tokens;
        } else if (k == Key::Backspace) {
          while (!token_name.empty() && (token_name.back() & 0xC0) == 0x80)
            token_name.pop_back();
          if (!token_name.empty()) token_name.pop_back();
        } else if (k == Key::Char && (unsigned char)ch >= 0x20) {
          token_name += ch;
        }
        break;
      }
      case Scr::ModelStat: {
        switch (k) {
          case Key::Esc: case Key::F2: scr = Scr::Main; break;
          case Key::Up: if (stat_scroll > 0) --stat_scroll; break;
          case Key::Down: ++stat_scroll; break;
          case Key::PgUp: stat_scroll -= height() / 2; if (stat_scroll < 0) stat_scroll = 0; break;
          case Key::PgDn: stat_scroll += height() / 2; break;
          default: break;
        }
        break;
      }
      case Scr::Card: {
        switch (k) {
          case Key::Esc: scr = Scr::Main; break;
          case Key::Up: if (card_scroll > 0) --card_scroll; break;
          case Key::Down: ++card_scroll; break;
          case Key::PgUp: card_scroll -= height() / 2; if (card_scroll < 0) card_scroll = 0; break;
          case Key::PgDn: card_scroll += height() / 2; break;
          case Key::Char:
            if (ch == 'C' || ch == 'c' || key_seq(prev, ch, "С") ||
                key_seq(prev, ch, "с")) {
              if (ctx_path.empty()) { say(tr("модель не выбрана"), true); break; }
              ctx_input.clear();
              scr = Scr::CtxInput;
            } else if (ch == 'G' || ch == 'g' ||
                       key_seq(prev, ch, "п") || key_seq(prev, ch, "П")) {
              if (card_fam != "llama")
                say(tr("карта семьи задаётся настройкой gpu (панель S)"), true);
              else if (ctx_path.empty())
                say(tr("модель не выбрана"), true);
              else {
                gpu_input.clear();
                scr = Scr::GpuInput;
              }
            } else if (ch == 'M' || ch == 'm' || key_seq(prev, ch, "Ь") ||
                       key_seq(prev, ch, "ь")) {
              if (card_fam != "llama")
                say(tr("MTP-режим — клавиша llama-моделей; у семей спекуляция — "
                       "настройка семьи (панель S)"), true);
              else
                action_mtp_cycle();
            } else if (ch == 'V' || ch == 'v' ||
                       key_seq(prev, ch, "м") || key_seq(prev, ch, "М")) {
              if (card_fam == "llama")
                action_vision_cycle();
              else if (!card_facts_vision)
                say(tr("у этого пака нет vision-частей — включать нечего"),
                    true);
              else if (!card_settings.contains("vision"))
                say(tr("у этой семьи нет настройки vision в дескрипторе"),
                    true);
              else
                action_fam_vision_cycle();
            } else if (ch == 'T' || ch == 't' ||
                       key_seq(prev, ch, "е") || key_seq(prev, ch, "Е")) {
              action_think_cycle();
            } else if (ch == 'P' || ch == 'p' ||
                       key_seq(prev, ch, "з") || key_seq(prev, ch, "З")) {
              if (card_fam != "llama")
                say(tr("precision-first — клавиша llama-моделей; у семей класс "
                       "KV — настройка kv (панель S)"), true);
              else
                action_precision_toggle();
            } else if (ch == 'N' || ch == 'n' ||
                       key_seq(prev, ch, "н") || key_seq(prev, ch, "Н")) {
              if (card_fam == "anorthite") action_spec_cycle();
              else action_draft_cycle();
            } else if (ch == 'S' || ch == 's' ||
                       key_seq(prev, ch, "ы") || key_seq(prev, ch, "Ы")) {
              if (card_fam == "llama")
                say(tr("панель настроек — у семей движков (карточка b-модели)"),
                    true);
              else if (card_settings.empty())
                say(tr("у этой семьи нет настроек в дескрипторе"), true);
              else {
                set_cur = 0;
                set_inputting = false;
                scr = Scr::Settings;
              }
            }
            break;
          default: break;
        }
        break;
      }
      case Scr::CtxInput: {
        if (k == Key::Enter) {
          action_ctx_apply();
          scr = Scr::Card;
        } else if (k == Key::Esc) {
          scr = Scr::Card;
        } else if (k == Key::Backspace) {
          while (!ctx_input.empty() && (ctx_input.back() & 0xC0) == 0x80)
            ctx_input.pop_back();
          if (!ctx_input.empty()) ctx_input.pop_back();
        } else if (k == Key::Char && (unsigned char)ch >= 0x20) {
          ctx_input += ch;
        }
        break;
      }
      case Scr::GpuInput: {
        if (k == Key::Enter) {
          action_gpu_apply();
          scr = Scr::Card;
        } else if (k == Key::Esc) {
          scr = Scr::Card;
        } else if (k == Key::Backspace) {
          while (!gpu_input.empty() && (gpu_input.back() & 0xC0) == 0x80)
            gpu_input.pop_back();
          if (!gpu_input.empty()) gpu_input.pop_back();
        } else if (k == Key::Char && (unsigned char)ch >= 0x20) {
          gpu_input += ch;
        }
        break;
      }
      case Scr::Engine: {
        if (k == Key::Esc) scr = Scr::Main;
        else if (k == Key::Up) { if (eng_ecur > 0) --eng_ecur; }
        else if (k == Key::Down) {
          if (eng_ecur + 1 < (int)eng_list.size()) ++eng_ecur;
        }
        else if (k == Key::PgUp) eng_ecur = 0;
        else if (k == Key::PgDn) eng_ecur = (int)eng_list.size() - 1;
        // F5 — основная клавиша; Enter — запасной (терминалы шлют F5
        // по-разному, Enter не портит ни один).
        else if (k == Key::F5 || k == Key::Enter) open_eng_menu();
        break;
      }
      case Scr::EngMenu: {
        if (k == Key::Esc || k == Key::F5) scr = Scr::Engine;
        else if (k == Key::Up) { if (eng_mcur > 0) --eng_mcur; }
        else if (k == Key::Down) { if (eng_mcur + 1 < (int)eng_menu.size()) ++eng_mcur; }
        else if (k == Key::PgUp) eng_mcur = 0;
        else if (k == Key::PgDn) eng_mcur = (int)eng_menu.size() - 1;
        else if (k == Key::Enter && eng_mcur < (int)eng_menu.size()) eng_menu_exec(eng_menu[eng_mcur]);
        break;
      }
      case Scr::EngInput: {
        std::string& buf = eng_reason_ask ? eng_reason : eng_input;
        const size_t cap = eng_reason_ask ? 200 : 32;
        if (k == Key::Enter) {
          if (!eng_reason_ask) {
            // Первый шаг (тег) готов — второй: причина пина; пустая
            // строка — запись без причины.
            eng_reason_ask = true;
            eng_reason.clear();
            break;
          }
          std::string tag = eng_input;
          std::string reason = eng_reason;
          eng_input.clear();
          eng_reason.clear();
          eng_reason_ask = false;
          std::string rel = engine_pin(tag, reason);
          if (!rel.empty()) {
            say(tr("пин манифеста: ") + rel);
            eng_queue = {engine.value("active", "")};
            scr = Scr::Engine;
          } else {
            scr = Scr::EngMenu;
          }
        } else if (k == Key::Esc) {
          eng_reason_ask = false;
          eng_reason.clear();
          scr = Scr::EngMenu;
        } else if (k == Key::Backspace) {
          while (!buf.empty() && (buf.back() & 0xC0) == 0x80) buf.pop_back();
          if (!buf.empty()) buf.pop_back();
        } else if (k == Key::Char && (unsigned char)ch >= 0x20 && buf.size() < cap) {
          buf += ch;
        }
        break;
      }
      case Scr::ConfirmRm: {
        const bool yes = k == Key::Enter ||
                         (k == Key::Char && (ch == 'y' || ch == 'Y' ||
                                             key_seq(prev, ch, "д") || key_seq(prev, ch, "Д")));
        const bool no = k == Key::Esc ||
                        (k == Key::Char && (ch == 'n' || ch == 'N' || key_seq(prev, ch, "н")));
        if (rm_force_unload) {
          if (yes) action_unload_force_confirm();
          else if (no) { rm_force_unload = false; scr = Scr::Main; }
        } else if (rm_is_image) {
          if (yes) img_rm_confirm();
          else if (no) { rm_is_image = false; scr = Scr::Images; }
        } else {
          if (yes) action_rm_confirm();
          else if (no) scr = Scr::Main;
        }
        break;
      }
      case Scr::ConfirmPull: {
        if (k == Key::Enter) pull_confirm_go(true);
        else if (k == Key::Esc) pull_confirm_cancel();
        else if (k == Key::Char && pull_kind != "image" &&
                 (ch == 's' || ch == 'S' || key_seq(prev, ch, "ы") || key_seq(prev, ch, "Ы")))
          pull_confirm_go(false); // один ствол — спутники не доклеиваются
        break;
      }
      case Scr::Metrics: {
        if (k == Key::Esc) scr = Scr::Main;
        else if (k == Key::Char && (ch == 'm' || ch == 'M' ||
                                    key_seq(prev, ch, "ь") || key_seq(prev, ch, "Ь")))
          metrics_sample(); // вручную — не дожидаясь 2-секундного тика
        break;
      }
      case Scr::Images: {
        if (img_typing) {
          if (k == Key::Enter) img_pull_start();
          else if (k == Key::Esc) { img_typing = false; img_input.clear(); }
          else if (k == Key::Backspace) {
            while (!img_input.empty() && (img_input.back() & 0xC0) == 0x80)
              img_input.pop_back();
            if (!img_input.empty()) img_input.pop_back();
          } else if (k == Key::Char && (unsigned char)ch >= 0x20) {
            img_input += ch;
          }
          break;
        }
        switch (k) {
          case Key::Esc: scr = Scr::Main; break;
          case Key::Enter: case Key::F5: img_load(); break;
          // Del на mac недоступен/не доезжает — удаление на F8 (Ctrl-D —
          // алиас для linux-привычки), выгрузка — Del/u.
          case Key::F8: case Key::CtrlD: img_rm_begin(); break;
          case Key::Del: img_unload(); break;
          case Key::Up: if (img_cur > 0) --img_cur; break;
          case Key::Down:
            if (img_cur + 1 < (int)image.value("models", json::array()).size()) ++img_cur;
            break;
          case Key::Char:
            if (ch == 'p' || key_seq(prev, ch, "з")) {
              img_typing = true;
              img_input.clear();
            } else if (ch == 'u') {
              img_unload();
            } else if (ch == 'I' || ch == 'i') {
              img_engine_install();
            }
            break;
          default: break;
        }
        break;
      }
      case Scr::Help: {
        if (k == Key::Esc || k == Key::Enter || (k == Key::Char && ch == 'q')) scr = Scr::Main;
        break;
      }
    }
    return false;
  }

  void open_card() {
    if (rows.empty()) { say(tr("реестр пуст"), true); return; }
    const std::string& id = rows[cursor].id;
    json entry;
    for (auto& m : models.value("models", json::array()))
      if (m.value("id", "") == id) { entry = m; break; }
    if (entry.is_null()) { say(tr("запись не найдена"), true); return; }
    ctx_path = entry.value("path", "");
    ctx_id = entry.value("id", "");
    ctx_cur = entry.value("ctx_override", 0);
    card_gpu = entry.value("gpu_override", -1);
    ctx_plan = entry.value("fit", json::object()).value("ctx", 0);
    card_mtp = entry.value("mtp_mode", "");
    card_vision = entry.value("vision_mode", "auto");
    card_think = entry.value("think_mode", "auto");
        card_precision = entry.value("precision", false);
        card_draft = entry.value("draft_n_max_override", "");
    // Семейное состояние карточки — при КАЖДОМ открытии: кейбар (S), панель
    // настроек и циклы читают эти поля; rebuild_card_lines обновляет их
    // только после действий (дефект: первое открытие оставляло card_fam
    // «llama» — кейбар llama без S, S молчал).
    card_fam = entry.value("family", "llama");
    card_spec = entry.value("spec_setting", "");
    card_settings = entry.value("settings", json::object());
    card_facts_vision =
        entry.value("facts", json::object()).value("vision", false);
    std::string body = render_show(entry);
    card_lines.clear();
    for (size_t pos = 0; pos < body.size();) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) nl = body.size();
      std::string line = body.substr(pos, nl - pos);
      if (!line.empty()) card_lines.push_back(line);
      pos = nl + 1;
    }
    // Живой слот: что реально поехало движку (/v0/status .args ребёнка).
    if (entry.value("state", "") == "loaded") {
      auto st = get("/v0/status");
      for (auto& sm : st.value("models", json::array())) {
        if (sm.value("id", "") != entry.value("id", "") || !sm.contains("args"))
          continue;
        card_lines.push_back("");
        card_lines.push_back(c::hl(tr("Слот: живые аргументы ребёнка")));
        card_lines.push_back(
            tr(" порт ") + std::to_string(sm.value("port", 0)) +
            (sm.value("pid", 0)
                 ? c::dim("  ·  pid " + std::to_string(sm.value("pid", 0)))
                 : ""));
        for (auto& kv : lh::fmt::slot_args_pairs(sm["args"]))
          card_lines.push_back(" " + c::dim(pad(kv.first + ":", 26)) + kv.second);
      }
    }
    card_scroll = 0;
    scr = Scr::Card;
  }

  // Цикл пер-модельного mtp-mode: auto → on → off → auto. Пишет переопределение
  // через демон; слот уходит в сон, первый запрос поднимет ребёнка заново.
  void action_mtp_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    const char* next = card_mtp == "on" ? "off" : card_mtp == "off" ? "auto" : "on";
    auto res = cli.Post("/v0/models/mtp", hdrs,
                        json{{"path", ctx_path}, {"mode", next}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    // Перестроить карточку с новым режимом и живым слотом.
    if (!rows.empty()) {
      const std::string id = rows[cursor].id;
      for (auto& m : models.value("models", json::array()))
        if (m.value("id", "") == id) {
          std::string body = render_show(m);
          card_lines.clear();
          for (size_t pos = 0; pos < body.size();) {
            size_t nl = body.find('\n', pos);
            if (nl == std::string::npos) nl = body.size();
            std::string line = body.substr(pos, nl - pos);
            if (!line.empty()) card_lines.push_back(line);
            pos = nl + 1;
          }
          break;
        }
    }
    card_mtp = next;
    say(std::string("mtp-mode = ") + next + tr(" — слот в сон"));
  }

  // Перестроить строки карточки выбранной модели из свежего /v0/models
  // (после смены пер-модельного режима) — общий хвост циклов V/T/P.
  void rebuild_card_lines() {
    if (rows.empty()) return;
    const std::string id = rows[cursor].id;
    for (auto& m : models.value("models", json::array()))
      if (m.value("id", "") == id) {
        card_fam = m.value("family", "llama");
        card_spec = m.value("spec_setting", "");
        card_gpu = m.value("gpu_override", -1);
        card_settings = m.value("settings", json::object());
        card_facts_vision =
            m.value("facts", json::object()).value("vision", false);
        std::string body = render_show(m);
        card_lines.clear();
        for (size_t pos = 0; pos < body.size();) {
          size_t nl = body.find('\n', pos);
          if (nl == std::string::npos) nl = body.size();
          std::string line = body.substr(pos, nl - pos);
          if (!line.empty()) card_lines.push_back(line);
          pos = nl + 1;
        }
        break;
      }
  }

  // Цикл пер-модельного vision-режима по V: auto → off → auto. auto — своя
  // проекция прицепится сама (родство имён); off — ребёнок без --mmproj.
  void action_vision_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    const char* next = card_vision == "off" ? "auto" : "off";
    auto res = cli.Post("/v0/models/vision", hdrs,
                        json{{"path", ctx_path}, {"mode", next}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines(); // карточка с новым режимом и живым слотом
    sync_card_flags();
    card_vision = next;
    say(std::string("vision-mode = ") + next + tr(" — слот в сон"));
  }

  // Цикл vision descriptor-семьи по V: пусто (флага нет) → dynamic → пусто.
  // Вызывается только пакам с vision-фактами (гейт в обработчике клавиши):
  // веса vision лежат в самом паке, включение — флаг сервера --vision.
  // Значение едет существующей настройкой семьи, применится при следующей
  // загрузке (спавн-флаг живому ребёнку не переслать).
  void action_fam_vision_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    const json spec = card_settings.value("vision", json::object());
    const std::string cur = spec.value("value", "");
    const std::string next = cur.empty() ? "dynamic" : std::string();
    if (!family_setting_write("vision", next)) return;
    say(next.empty()
            ? tr("vision: флаг снят — применится при следующей загрузке")
            : tr("vision: --vision dynamic — применится при следующей загрузке"));
  }

  // Цикл пер-модельного thinking-режима по T: auto → off → on → auto.
  // auto — движок сам детектит по шаблону; off/on — форс --reasoning.
  // off при включённом precision-first снимает и его (демон делает это
  // связанно) — сообщение честно называет последствия.
  void action_think_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    const char* next = card_think == "off" ? "on"
                       : card_think == "on" ? "auto" : "off";
    const bool pf_was = card_precision;
    auto res = cli.Post("/v0/models/thinking", hdrs,
                        json{{"path", ctx_path}, {"mode", next}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines(); // карточка с новым режимом и живым слотом
    sync_card_flags();    // демон мог связанно снять precision-first
    card_think = next;
    say(std::string("thinking-mode = ") + next +
        (next == std::string("off") && pf_was ? tr(" — precision-first снят") : "") +
        tr(" — слот в сон"));
  }

  // Синхронизация флагов карточки из свежего /v0/models: демон меняет ключи
  // связанно (precision on → thinking on, thinking off → precision off) —
  // локальные копии не должны расходиться с секцией.
  void sync_card_flags() {
    if (rows.empty()) return;
    const std::string id = rows[cursor].id;
    for (auto& m : models.value("models", json::array()))
      if (m.value("id", "") == id) {
        card_mtp = m.value("mtp_mode", card_mtp);
        card_vision = m.value("vision_mode", "auto");
        card_think = m.value("think_mode", "auto");
        card_precision = m.value("precision", false);
        card_draft = m.value("draft_n_max_override", "");
        break;
      }
  }

  // Переключатель фиделити-контракта по P: off ↔ on. on — KV f16 (если
  // cache-type не задан), thinking on, окно простоя ×2; флаг осознанного
  // решения владельца — авто-настройка его не ставит никогда.
  void action_precision_toggle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    const char* next = card_precision ? "off" : "on";
    auto res = cli.Post("/v0/models/precision", hdrs,
                        json{{"path", ctx_path}, {"mode", next}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines(); // карточка с новым режимом и живым слотом
    sync_card_flags();
    say(std::string("precision-first = ") + next + tr(" — слот в сон"));
  }

  // Цикл глубины черновика MTP по N: auto → 2 → 3 → 6 → 8 → 12 → 16 → 24 →
  // auto. Набор — плато живых кривых (qwen3.6: 2–3; 12B: 12–24) и ступени
  // лестницы подбора; auto снимает переопределение (решает автоподбор).
  // Цикл спекуляции anorthite по N: auto (умолчание движка) → 0 (выкл) →
  // 8 → 16 → auto. Пишется настройкой семьи spec — тем же каналом, что
  // читает спавн (append_setting_flags).
  void action_spec_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    std::string next = "0";
    if (card_spec == "0") next = "8";
    else if (card_spec == "8") next = "16";
    else if (card_spec == "16") next = "";
    const std::string label = next.empty() ? tr("auto (движок)")
                              : next == "0" ? tr("off") : next;
    auto res = cli.Post("/v0/models/family-setting", hdrs,
                        json{{"path", ctx_path}, {"key", "spec"}, {"value", next}}
                            .dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines();
    card_spec = next;
    say(std::string("spec = ") + label + tr(" — слот в сон"));
  }

  void action_draft_cycle() {
    if (ctx_path.empty()) { say(tr("модель не выбрана"), true); return; }
    static const char* steps[] = {"2", "3", "6", "8", "12", "16", "24"};
    std::string next = "2";
    if (!card_draft.empty()) {
      bool found = false;
      for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); ++i)
        if (card_draft == steps[i]) {
          found = true;
          next = (i + 1 < sizeof(steps) / sizeof(steps[0]))
                     ? steps[i + 1]
                     : std::string("auto");
          break;
        }
      if (!found) next = "2"; // ручное вне набора — начинаем цикл с плато
    }
    auto res = cli.Post("/v0/models/draft-n-max", hdrs,
                        json{{"path", ctx_path}, {"n", next}}.dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return; }
    if (res->status >= 400) { say(error_message(res->body), true); return; }
    refresh();
    rebuild_card_lines();
    sync_card_flags();
    say(next == "auto" ? std::string("draft-n-max = auto — решает автоподбор")
                       : "draft-n-max = " + next + tr(" — слот в сон"));
  }

  void open_engine() {
    engine = get("/v0/engine");
    if (engine.is_null()) { say(tr("демон не отвечает"), true); return; }
    eng_list.clear();
    // llama — первая строка: активная сборка и установленный релиз; свежий
    // релиз llama.cpp сюда не ходим (GitHub-запрос в UI-потоке — его несёт
    // шапка меню F5, где он нужен к действию).
    {
      EngEntry e;
      e.id = "llama";
      e.title = "llama.cpp";
      const std::string active = engine.value("active", "");
      std::string installed = "?";
      for (auto& b : engine.value("builds", json::array()))
        if (b.value("id", "") == active && !active.empty())
          installed = b.value("installed_release", "");
      std::string st = engine.value("state", "idle");
      if (st == "downloading" || st == "extracting") {
        uint64_t done = engine.value("done", (uint64_t)0),
                 total = engine.value("total", (uint64_t)0);
        e.status = tr("установка «") + engine.value("build", "") + "»: " +
                   human_bytes(done) + tr(" из ") + human_bytes(total);
      } else {
        e.status = active.empty() ? tr("сборка по железу") : tr("активная «") + active + "»";
        e.status += tr("  ·  пин ") +
                    (installed == "?" ? std::string("?") : installed);
      }
      eng_list.push_back(std::move(e));
    }
    // sd и descriptor-семьи: пин, свежая версия (кэш демона 10 минут) и
    // резидент из /v0/status — одна строка на движок.
    const json fams =
        get("/v0/status").value("families", json::object());
    auto resident_note = [&](const std::string& id) {
      auto r = fams.value(id, json::object()).value("resident", json::object());
      const std::string st = r.value("state", "");
      if (st == "Loaded")
        return tr("  ·  модель ") + r.value("model", "?") + tr(" загружена");
      if (st == "Loading") return std::string("  ·  ") + tr("загрузка модели…");
      if (st == "Error") return tr("  ·  ошибка: ") + r.value("error", "?");
      return std::string();
    };
    {
      EngEntry e;
      e.id = "sd";
      e.title = "sd-server " + std::string("(") + tr("изображения") + ")";
      auto s = cli.Get("/v0/engine/sd", hdrs);
      if (s && s->status == 200) {
        auto j = json::parse(s->body);
        const std::string pin = j.value("pin", "");
        e.status = j.value("found", false)
                       ? tr("установлен, пин ") + (pin.empty() ? "?" : pin)
                       : tr("не установлен — установка: Enter");
      } else {
        e.status = tr("не установлен — установка: Enter");
      }
      eng_list.push_back(std::move(e));
    }
    for (auto& fd : family::all()) {
      if (fd.impl != family::Impl::Descriptor) continue;
      auto s = cli.Get("/v0/engine/" + fd.id, hdrs);
      if (!s || s->status != 200) continue;
      auto j = json::parse(s->body);
      EngEntry e;
      e.id = fd.id;
      e.title = fd.id;
      if (!j.value("found", false)) {
        e.status = tr("не установлен — установка: Enter");
        eng_list.push_back(std::move(e));
        continue;
      }
      const std::string pin = j.value("pin", "?");
      e.status = tr("установлен, пин ") + pin;
      auto l = cli.Get("/v0/engine/" + fd.id + "/latest", hdrs);
      if (l && l->status == 200) {
        auto lj = json::parse(l->body);
        const std::string latest = lj.value("release", "");
        if (!latest.empty() && latest != pin)
          e.status += c::warn(tr("  ·  свежая версия ") + latest +
                              tr(" — обновление: Enter"));
        else if (!latest.empty())
          e.status += c::dim(tr("  ·  актуальный"));
      }
      e.status += resident_note(fd.id);
      eng_list.push_back(std::move(e));
    }
    if (eng_ecur >= (int)eng_list.size()) eng_ecur = 0;
  }

  // ---- меню команд движка (F9 → Enter/F5; меню — выбранного движка) --------
  void open_eng_menu() {
    if (eng_ecur >= (int)eng_list.size()) return;
    const EngEntry sel = eng_list[eng_ecur];
    eng_menu_eng = sel.id;
    eng_menu.clear();
    if (sel.id == "sd") {
      // sd-движок: установка и переустановка; экран художников — отдельный (i).
      eng_menu.push_back({tr("Установить движок изображений (sd-server)"),
                          "lhctl engine install sd", "sd_install", ""});
      eng_menu.push_back({tr("Переустановить sd-server из актуального релиза"),
                          "lhctl engine install sd", "sd_install", ""});
      eng_mcur = eng_mcur >= (int)eng_menu.size() ? 0 : eng_mcur;
      scr = Scr::EngMenu;
      return;
    }
    if (sel.id != "llama") {
      // Descriptor-семья: установка/обновление/удаление и каталог паков.
      auto s = cli.Get("/v0/engine/" + sel.id, hdrs);
      json j = s && s->status == 200 ? json::parse(s->body) : json::object();
      const std::string pin = j.value("pin", "");
      const bool found = j.value("found", false);
      if (!found) {
        eng_menu.push_back({tr("Установить движок ") + sel.id +
                                tr(" (релиз исходного проекта с GitHub)"),
                            "lhctl engine install " + sel.id, "fam_install", sel.id});
      } else {
        std::string latest;
        auto l = cli.Get("/v0/engine/" + sel.id + "/latest", hdrs);
        if (l && l->status == 200)
          latest = json::parse(l->body).value("release", "");
        if (!latest.empty() && latest != pin)
          eng_menu.push_back({tr("Обновить движок ") + sel.id + ": " + pin +
                                  tr(" → ") + latest,
                              "lhctl engine install " + sel.id, "fam_install",
                              sel.id});
        eng_menu.push_back({tr("Переустановить движок ") + sel.id +
                                (pin.empty() ? "" : tr(" (пин ") + pin + ")"),
                            "lhctl engine install " + sel.id, "fam_install", sel.id});
        eng_menu.push_back({tr("Удалить движок ") + sel.id +
                                tr(" (модель должна быть выгружена)"),
                            "lhctl engine delete " + sel.id, "fam_delete", sel.id});
      }
      eng_mcur = eng_mcur >= (int)eng_menu.size() ? 0 : eng_mcur;
      scr = Scr::EngMenu;
      return;
    }
    if (engine.is_null()) engine = get("/v0/engine");
    if (engine.is_null()) { say(tr("демон не отвечает"), true); return; }
    const std::string active = engine.value("active", "");
    eng_menu.push_back({tr("Свежий b-релиз: перепинить манифест + установить активную") +
                            (active.empty() ? std::string() : " «" + active + "»"),
                        "lhctl engine update", "update", ""});
    eng_menu.push_back({tr("Только перепинить манифест (бинарники не качаются)"),
                        "lhctl engine update --pin-only", "pin_only", ""});
    eng_menu.push_back({tr("Свежий b-релиз на ВСЕ пиннутые сборки"),
                        "lhctl engine update --all", "update_all", ""});
    eng_menu.push_back({tr("Конкретный релиз… (ввод тега bNNNNN)"),
                        "lhctl engine update --release bNNNNN", "update_release", ""});
    for (auto& b : engine.value("builds", json::array())) {
      if (!b.value("pinned", false)) continue;
      const std::string id = b.value("id", "");
      // Ветки явным списком (выбор между cuda-ветками прямо в меню): активная
      // видна в шапке без пункта; установленная — переключение и
      // переустановка из текущего пина; только пиннутая — установка.
      if (id == active) {
        eng_menu.push_back({tr("Ветка «") + id + tr("»: переустановить из текущего пина"),
                            "lhctl engine install " + id, "install", id});
        continue;
      }
      if (b.value("installed", false)) {
        eng_menu.push_back({tr("Ветка «") + id + tr("»: переключиться"),
                            "lhctl engine use " + id, "use", id});
        eng_menu.push_back({tr("Ветка «") + id + tr("»: переустановить из текущего пина"),
                            "lhctl engine install " + id, "install", id});
      } else {
        eng_menu.push_back({tr("Ветка «") + id + tr("»: пиннута, не установлена — установить"),
                            "lhctl engine install " + id, "install", id});
      }
    }
    if (!engine.value("selected", "").empty())
      eng_menu.push_back({tr("Сборка по железу (снять ручной выбор)"),
                          "lhctl engine use auto", "use", "auto"});
    eng_mcur = eng_mcur >= (int)eng_menu.size() ? 0 : eng_mcur;
    eng_latest_pending = true; // шапку «установлен / актуальный» доносит тик
    scr = Scr::EngMenu;
  }

  void eng_latest_fetch() {
    eng_latest_pending = false;
    auto res = cli.Get("/v0/engine/latest", hdrs);
    if (!res || res->status != 200) {
      eng_latest_ok = false;
      eng_latest.clear();
      eng_latest_note = tr("GitHub недоступен");
      return;
    }
    try {
      auto j = json::parse(res->body);
      if (j.contains("release")) {
        eng_latest = j.value("release", "");
        eng_latest_ok = true;
        eng_latest_note.clear();
      } else {
        eng_latest.clear();
        eng_latest_ok = false;
        std::string e = j.value("error", std::string());
        eng_latest_note = e.empty() ? tr("GitHub недоступен") : e;
      }
    } catch (...) {
      eng_latest_ok = false;
      eng_latest_note = tr("ответ не разобрался");
    }
  }

  // Шапка меню: установленный vs актуальный релиз (источник — GitHub).
  std::vector<std::string> eng_menu_header() {
    std::vector<std::string> head;
    // Чужие движки: статус уже снят open_engine (строка списка) — шапка
    // повторяет его; прогресс установки семьи живёт в строке событий.
    if (eng_menu_eng != "llama") {
      std::string line;
      for (auto& e : eng_list)
        if (e.id == eng_menu_eng) line = e.title + " — " + e.status;
      if (line.empty()) line = eng_menu_eng;
      head.push_back(line);
      head.push_back("");
      return head;
    }
    std::string st = engine.value("state", "idle");
    if (st == "downloading" || st == "extracting") {
      uint64_t done = engine.value("done", (uint64_t)0),
               total = engine.value("total", (uint64_t)0);
      double frac = total ? (double)done / (double)total : 0.0;
      head.push_back(c::warn(tr("Установка «") + engine.value("build", "") + "»: " +
                             c::by_frac(frac, bar(frac, 20)) + "  " +
                             human_bytes(done) + tr(" из ") + human_bytes(total) +
                             tr(" — остальные команды недоступны")));
      head.push_back("");
    }
    std::string installed = "?";
    const std::string active = engine.value("active", "");
    for (auto& b : engine.value("builds", json::array()))
      if (b.value("id", "") == active && !active.empty()) {
        installed = b.value("installed_release", "");
        if (installed.empty()) installed = "?";
      }
    std::string line = tr("Установлен: ") + installed +
                       (active.empty() ? "" : " («" + active + "»)");
    // Ветки явным списком: юзер просил выбор между cuda-ветками «по-честному»
    // — что пиннуто, что едет, видно в шапке до входа в подменю (новая ветка
    // появляется сама после пина свежего релиза — достройка из ассетов).
    std::string branches;
    for (auto& b : engine.value("builds", json::array())) {
      if (!b.value("pinned", false)) continue;
      const std::string id = b.value("id", "");
      if (!branches.empty()) branches += "  ·  ";
      if (id == active) branches += id + tr(" — активная");
      else branches += id + (b.value("installed", false) ? tr(" — установлена")
                                                          : tr(" — пиннута, не установлена"));
    }
    if (eng_latest_pending) {
      line += tr("  ·  актуальный: проверяю…");
      head.push_back(c::dim(line));
      if (!branches.empty()) head.push_back(tr("Ветки: ") + branches);
      return head;
    }
    if (!eng_latest_ok) {
      line += tr("  ·  актуальный: ") + c::warn(tr("не узнать"));
      head.push_back(c::dim(line));
      head.push_back(c::dim("      " + eng_latest_note));
      if (!branches.empty()) head.push_back(tr("Ветки: ") + branches);
      return head;
    }
    line += tr("  ·  актуальный: ") + c::accent(eng_latest);
    if (installed == "?")
      head.push_back(line), head.push_back(c::dim(tr("      установленный релиз не определён")));
    else if (installed != eng_latest)
      head.push_back(line), head.push_back(c::warn(tr("      доступно обновление — первый пункт меню")));
    else
      head.push_back(line), head.push_back(c::ok(tr("      актуален")));
    if (!branches.empty()) head.push_back(tr("Ветки: ") + branches);
    return head;
  }

  // Пин манифеста (синхронно, секунды). Пустая строка — ошибка (скажена).
  // source/reason едут в историю пинов демона (engine-history.json).
  std::string engine_pin(const std::string& tag, const std::string& reason = {}) {
    auto res = cli.Post("/v0/engine/pin", hdrs,
                        json{{"release", tag.empty() ? "latest" : tag},
                             {"source", "tui"},
                             {"reason", reason}}
                            .dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return ""; }
    if (res->status >= 400) { say(error_message(res->body), true); return ""; }
    try {
      return json::parse(res->body).value("release", "");
    } catch (...) { return ""; }
  }

  // --- Онбординг первого запуска (plan-onboarding.md) --------------------

  // Экран показывается из run() один раз: чат-движков нет (ни llama, ни
  // anorthite) и маркер в state.json не стоит. Правду об установленных
  // движках знают только каталоги engine/<id> — гейты и статусы.
  void onboard_check() {
    if (scr != Scr::Main || !status.value("onboarded", std::string()).empty())
      return;
    auto e = get("/v0/engine");
    auto b = get("/v0/engine/anorthite");
    if (e.is_null() || b.is_null()) return;
    if (!e.value("found", false) && !b.value("found", false))
      scr = Scr::Onboard;
  }

  // --- Панель настроек семьи (S в карточке) ------------------------------
  // Строится из settings записи /v0/models — перечень и правила живут в
  // дескрипторе семьи, клиент не знает их. Enter: enum — цикл значений,
  // int/str — ввод; запись — POST /v0/models/family-setting.

  std::vector<std::pair<std::string, json>> settings_rows() {
    std::vector<std::pair<std::string, json>> out;
    for (auto it = card_settings.begin(); it != card_settings.end(); ++it) {
      // Vision — по фактам пака: у невизионного пака настройки в панели нет
      // вовсе (не обещать того, чего нет), а не пустое поле.
      if (it.key() == "vision" && !card_facts_vision) continue;
      out.push_back({it.key(), it.value()});
    }
    return out;
  }

  bool family_setting_write(const std::string& key, const std::string& value) {
    auto res = cli.Post("/v0/models/family-setting", hdrs,
                        json{{"path", ctx_path}, {"key", key}, {"value", value}}
                            .dump(),
                        "application/json");
    if (!res) { say(tr("демон не отвечает"), true); return false; }
    if (res->status >= 400) { say(error_message(res->body), true); return false; }
    refresh();
    rebuild_card_lines();
    sync_card_flags();
    return true;
  }

  void settings_cycle(const std::string& key, const json& spec) {
    const std::string rule = spec.value("rule", "");
    std::string cur = spec.value("value", "");
    std::string next;
    if (rule.rfind("enum:", 0) == 0) {
      std::vector<std::string> vals;
      std::string rest = rule.substr(5);
      size_t pos = 0;
      while (pos <= rest.size()) {
        size_t comma = rest.find(',', pos);
        vals.push_back(rest.substr(pos, comma == std::string::npos
                                             ? std::string::npos
                                             : comma - pos));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      next = vals.empty() ? "" : vals.front();
      for (size_t i = 0; i < vals.size(); ++i)
        if (vals[i] == cur) {
          next = i + 1 < vals.size() ? vals[i + 1] : std::string();
          break;
        }
    } else if (rule == "switch") {
      // Пусто (умолчание) → on → off → пусто.
      next = cur == "on" ? "off" : "on";
    } else {
      say(tr("значение «") + key + tr("» вводится вручную (Enter в панели)"), true);
      return;
    }
    if (family_setting_write(key, next))
      say(std::string(key) + " = " + (next.empty() ? tr("умолчанию") : next));
  }

  void settings_commit() {
    const std::string key = set_edit_key, value = set_input;
    set_inputting = false;
    set_input.clear();
    set_edit_key.clear();
    if (family_setting_write(key, value))
      say(std::string(key) + " = " + (value.empty() ? tr("умолчанию") : value));
    scr = Scr::Card;
  }

  std::vector<std::string> draw_settings() {
    const int W = width(), H = height();
    std::vector<std::string> out;
    out.push_back(c::hl(tr(" llmhost — настройки семьи ") + card_fam + " "));
    out.push_back("");
    auto rows = settings_rows();
    if (set_cur >= (int) rows.size()) set_cur = (int) rows.size() - 1;
    for (int i = 0; i < (int) rows.size(); ++i) {
      const auto& [key, spec] = rows[(size_t) i];
      const std::string v = spec.value("value", "");
      const std::string d = spec.value("default", "");
      const std::string rule = spec.value("rule", "");
      std::string cell = v.empty() ? c::dim(tr("умолчание") + (d.empty() ? std::string()
                                                                          : " (" + d + ")"))
                                   : c::accent(v);
      std::string row = std::string(i == set_cur && !set_inputting ? " > " : "   ") +
                        key + "  " + cell;
      if (!rule.empty()) row += c::dim("  ·  " + rule);
      out.push_back(row);
    }
    out.push_back("");
    if (set_inputting)
      out.push_back(" " + set_edit_key + " = " + c::accent(set_input) + "_");
    out.push_back(keybar_fit(set_inputting
                                 ? std::vector<std::pair<std::string, std::string>>{
                                       {"Enter", tr("записать")}, {"Esc", tr("отмена")}}
                                 : std::vector<std::pair<std::string, std::string>>{
                                       {"↑↓", tr("настройка")},
                                       {"Enter", tr("цикл/ввод")},
                                       {"Esc", tr("назад")}},
                             W));
    (void) H;
    return out;
  }

  void onboard_fail(const std::string& text) {
    ob_stage = "failed";
    ob_error = text;
    ob_status = tr("установка не удалась — движки можно доустановить на F9 "
                   "(Esc — позже)");
  }

  void onboard_finish(const char* kind) {
    auto res = cli.Post("/v0/onboard", hdrs,
                        json{{"result", kind}}.dump(), "application/json");
    if (res && res->status >= 400) {
      say(error_message(res->body), true);
      return;
    }
    ob_seq.clear();
    ob_stage.clear();
    ob_status.clear();
    ob_error.clear();
    scr = Scr::Main;
    if (std::string(kind) == "done")
      say(tr("✓ движки установлены — модели в каталоге (F7)"));
  }

  void onboard_next() {
    if (ob_seq.empty()) { onboard_finish("done"); return; }
    const std::string step = ob_seq.front();
    if (step == "llama") {
      // Сборка по железу — то же правило, что у install.sh: первый cuda-билд
      // манифеста при живой NVIDIA, иначе vulkan.
      std::string build = "vulkan";
      bool nvidia = false;
      for (auto& g : status.value("gpus", json::array()))
        if (g.value("nvidia", false)) nvidia = true;
      auto e = get("/v0/engine");
      if (nvidia && !e.is_null())
        for (auto& b : e.value("builds", json::array()))
          if (std::string(b.value("id", "")).rfind("cuda", 0) == 0) {
            build = b.value("id", "");
            break;
          }
      auto res = cli.Post("/v0/engine", hdrs,
                          json{{"build", build}}.dump(), "application/json");
      if (!res || res->status >= 400) {
        onboard_fail(error_message(res ? res->body : tr("демон не отвечает")));
        return;
      }
      ob_status = tr("ставлю llama.cpp (сборка ") + build + ")…";
    } else {
      auto res = cli.Post("/v0/engine/anorthite", hdrs, "{}", "application/json");
      if (!res || res->status >= 400) {
        onboard_fail(error_message(res ? res->body : tr("демон не отвечает")));
        return;
      }
      ob_status = tr("ставлю anorthite…");
    }
  }

  void onboard_start() {
    static const char* seqs[4][3] = {{"llama", nullptr, nullptr},
                                     {"anorthite", nullptr, nullptr},
                                     {"llama", "anorthite", nullptr},
                                     {nullptr, nullptr, nullptr}};
    ob_seq.clear();
    for (int i = 0; i < 3 && seqs[ob_cur][i]; ++i) ob_seq.push_back(seqs[ob_cur][i]);
    if (ob_seq.empty()) { onboard_finish("later"); return; }
    ob_stage = "installing";
    ob_error.clear();
    onboard_next();
  }

  // Тик раз в секунду: следим за шагом установки (состояния движков —
  // downloading/extracting → idle; отказ — error). Правду о готовности
  // знают статусы: llama — found при idle, anorthite — found при idle.
  void onboard_tick() {
    if (ob_stage != "installing" || ob_seq.empty()) return;
    const std::string step = ob_seq.front();
    const json j = get(step == "llama" ? "/v0/engine" : "/v0/engine/anorthite");
    if (j.is_null()) return;
    const std::string st = j.value("state", "idle");
    if (st == "error") { onboard_fail(j.value("error", std::string())); return; }
    if (st == "downloading" || st == "extracting") {
      const uint64_t done = j.value("done", (uint64_t)0);
      const uint64_t total = j.value("total", (uint64_t)0);
      const int pct = total ? (int)(done * 100 / total) : 0;
      ob_status = std::string(step == "llama" ? tr("ставлю llama.cpp — ")
                                              : tr("ставлю anorthite — ")) +
                  (st == "downloading" ? tr("скачивание ") : tr("распаковка ")) +
                  std::to_string(pct) + " %";
      return;
    }
    if (j.value("found", false)) {  // idle и установлен — шаг готов
      ob_seq.erase(ob_seq.begin());
      onboard_next();
    }
  }

  std::vector<std::string> draw_onboard() {
    const int W = width();
    std::vector<std::string> out;
    out.push_back("");
    out.push_back(" " + c::accent(tr("Первый запуск — какие движки установить?")));
    out.push_back("");
    const std::vector<std::pair<std::string, std::string>> items = {
        {"llama.cpp", tr("~1,3 ГиБ · сборка под железо (CUDA 12/13 или Vulkan)")},
        {"anorthite", tr("~800 МБ · нужен cuBLAS 13 (настройка anorthite-cublas)")},
        {tr("оба"), tr("llama.cpp и anorthite вместе")},
        {tr("позже"), tr("движки ставятся в любой момент — F9 или lhctl engine install")},
    };
    for (int i = 0; i < (int) items.size(); ++i) {
      const bool cur = i == ob_cur;
      out.push_back(std::string(cur ? " > " : "   ") +
                    (cur ? c::accent(items[i].first) : items[i].first) +
                    "   " + c::dim(items[i].second));
    }
    out.push_back("");
    if (ob_cur == 1)
      out.push_back(" " + c::warn(tr("Только anorthite: работать будут только "
                                     "модели basalt (паки .basalt каталога)")));
    if (!ob_status.empty())
      out.push_back(" " + (ob_stage == "failed" ? c::err(ob_status)
                                                : c::accent(ob_status)));
    if (!ob_error.empty()) out.push_back(" " + c::err(ob_error));
    out.push_back("");
    out.push_back(keybar_fit({{"↑↓", tr("выбор")},
                              {"Enter", ob_stage == "installing" ? "…" : tr("установить")},
                              {"Esc", tr("позже")}},
                             W));
    return out;
  }

  void engine_install(const std::string& build) {
    auto res = cli.Post("/v0/engine", hdrs, json{{"build", build}}.dump(),
                        "application/json");
    if (res && res->status < 400) {
      say(tr("ставлю «") + build + tr("» — прогресс на экране движка"));
      scr = Scr::Engine;
    } else {
      say(error_message(res ? res->body : tr("демон не отвечает")), true);
    }
  }

  void eng_menu_exec(const EngAction& a) {
    std::string st = engine.value("state", "idle");
    if (st == "downloading" || st == "extracting")
      return; // прогресс и так живёт в шапке меню и в строке событий каждую секунду
    if (a.kind == "update") {
      std::string rel = engine_pin("latest");
      if (rel.empty()) return;
      say(tr("пин манифеста: ") + rel);
      eng_queue = {engine.value("active", "")};
      open_engine();
      scr = Scr::Engine;
    } else if (a.kind == "pin_only") {
      std::string rel = engine_pin("latest");
      if (rel.empty()) return;
      say(tr("пин манифеста: ") + rel + tr(" — установка отдельно: F5 → Установить"));
      engine = get("/v0/engine");
    } else if (a.kind == "update_all") {
      std::string rel = engine_pin("latest");
      if (rel.empty()) return;
      say(tr("пин манифеста: ") + rel);
      eng_queue.clear();
      for (auto& b : engine.value("builds", json::array()))
        if (b.value("pinned", false)) eng_queue.push_back(b.value("id", ""));
      open_engine();
      scr = Scr::Engine;
    } else if (a.kind == "update_release") {
      eng_input.clear();
      scr = Scr::EngInput;
    } else if (a.kind == "install") {
      eng_queue = {a.arg};
      engine_install(a.arg);
    } else if (a.kind == "fam_install") {
      auto res = cli.Post("/v0/engine/" + a.arg, hdrs, "{}", "application/json");
      if (!res) { say(tr("демон не отвечает"), true); return; }
      if (res->status >= 400) { say(error_message(res->body), true); return; }
      say(tr("установка «") + a.arg + tr("» пошла — прогресс в строке событий"));
      fam_watch = a.arg;
      open_engine();
      scr = Scr::Engine;
    } else if (a.kind == "fam_delete") {
      auto res = cli.Delete("/v0/engine/" + a.arg, hdrs);
      if (!res) { say(tr("демон не отвечает"), true); return; }
      if (res->status >= 400) { say(error_message(res->body), true); return; }
      say(tr("движок ") + a.arg + tr(" удалён"));
      open_engine();
      scr = Scr::Engine;
    } else if (a.kind == "sd_install") {
      auto res = cli.Post("/v0/engine/sd", hdrs, "{}", "application/json");
      if (!res) { say(tr("демон не отвечает"), true); return; }
      if (res->status >= 400) { say(error_message(res->body), true); return; }
      say(tr("установка sd-server пошла — прогресс: экран «Изображения» (i)"));
      open_engine();
      scr = Scr::Engine;
    } else if (a.kind == "use") {
      auto res = cli.Post("/v0/engine/build", hdrs,
                          json{{"build", a.arg == "auto" ? "" : a.arg}}.dump(),
                          "application/json");
      if (!res) { say(tr("демон не отвечает"), true); return; }
      if (res->status >= 400) { say(error_message(res->body), true); return; }
      say(a.arg == "auto" ? tr("выбор снят — дети перезапускаются на сборке по железу")
                          : tr("выбрана «") + a.arg + tr("» — дети перезапускаются"));
      engine = get("/v0/engine");
    }
  }

  // Установки: тик раз в секунду — запускает очередь, следит за прогрессом
  // и финалом, держит экран движка живым (иначе панель показывает застывшее
  // «idle», а установка идёт молча — поймано юзером живьём). eng_watch —
  // установка в полёте, даже когда очередь уже пуста.
  void engine_tick() {
    bool on_screen = scr == Scr::Engine || scr == Scr::EngMenu;
    if (!on_screen && eng_queue.empty() && !eng_watch && fam_watch.empty()) return;
    // Прогресс установки descriptor-семьи — раз в секунду, пока идёт.
    if (!fam_watch.empty()) {
      auto s = cli.Get("/v0/engine/" + fam_watch, hdrs);
      if (s && s->status == 200) {
        try {
          auto j = json::parse(s->body);
          const std::string st = j.value("state", "");
          if (st == "downloading" || st == "extracting") {
            uint64_t done = j.value("done", (uint64_t)0),
                     total = j.value("total", (uint64_t)0);
            int pct = total ? (int)(done * 100 / total) : 0;
            say(tr("установка «") + fam_watch + "»: " +
                human_bytes(done) + tr(" из ") + human_bytes(total) +
                " (" + std::to_string(pct) + "%)");
          } else {
            if (st == "idle") say(tr("движок ") + fam_watch + tr(" готов"));
            else say(tr("установка «") + fam_watch + tr("»: ") +
                     j.value("error", st), true);
            fam_watch.clear();
            if (on_screen) open_engine();
          }
        } catch (...) {}
      }
      // llama-тик ниже не нужен, пока семья ставится; выходим.
      if (!fam_watch.empty()) return;
    }
    auto prev = engine.value("state", "idle");
    engine = get("/v0/engine");
    if (engine.is_null()) return;
    if (scr == Scr::Engine && (eng_watch || !fam_watch.empty()))
      open_engine(); // статус движков живёт, пока что-то ставится
    std::string st = engine.value("state", "idle");
    std::string build = engine.value("build", "");
    if (st == "downloading" || st == "extracting") {
      eng_watch = true;
      uint64_t done = engine.value("done", (uint64_t)0),
               total = engine.value("total", (uint64_t)0);
      int pct = total ? (int)(done * 100 / total) : 0;
      say(tr("установка «") + build + "»: " + human_bytes(done) + tr(" из ") +
          human_bytes(total) + " (" + std::to_string(pct) + "%)");
      return;
    }
    if (!eng_queue.empty() && st == "idle") {
      std::string next = eng_queue.front();
      eng_queue.erase(eng_queue.begin());
      auto res = cli.Post("/v0/engine", hdrs, json{{"build", next}}.dump(),
                          "application/json");
      if (res && res->status < 400) {
        say(tr("ставлю «") + next + "»…" +
            (eng_queue.empty()
                 ? ""
                 : tr(" (в очереди ещё ") + std::to_string(eng_queue.size()) + ")"));
      } else {
        say(error_message(res ? res->body : tr("демон не отвечает")), true);
        eng_queue.clear();
        eng_watch = false;
      }
      return;
    }
    if (eng_watch && (st == "idle" || st == "error")) {
      eng_watch = false;
      if (st == "error") {
        std::string e = engine.value("error", std::string());
        say(e.empty() ? tr("ошибка установки") : e, true);
      } else if (prev != "idle") {
        say(tr("✓ сборка «") + build + tr("» установлена"));
      }
    }
  }


  void fetch_credentials() {
    auto c = get("/v0/credentials");
    if (c.is_null()) return;
    std::string url = c.value("openai_base_url", "");
    size_t colon = url.rfind(':');
    if (colon != std::string::npos) openai_port = std::atoi(url.c_str() + colon + 1);
    openai_key = c.value("api_key", std::string());
  }
};

}  // namespace

int run(int port, const std::string& token) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_connection_timeout(std::chrono::seconds(3));
  cli.set_read_timeout(std::chrono::seconds(30));
  httplib::Headers hdrs;
  if (!token.empty()) hdrs = {{"Authorization", "Bearer " + token}};

#ifndef _WIN32
  struct sigaction sa {};
  sa.sa_handler = on_winch;
  sigaction(SIGWINCH, &sa, nullptr);
#endif

  RawTerminal rt;
  Tui t{cli, hdrs, port};
  t.fetch_credentials();
  t.refresh();
  t.collect();
  t.onboard_check();
  t.draw();
  auto last = std::chrono::steady_clock::now();
  for (;;) {
    char ch = 0;
    Key k = read_key(250, ch);
#ifndef _WIN32
    if (g_winch) {
      g_winch = 0;
      t.draw();
      continue;
    }
#endif
    if (k != Key::None) {
      if (t.handle(k, ch)) break;
      t.refresh();
      t.collect();
      t.draw();
      last = std::chrono::steady_clock::now();
      continue;
    }
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count() >= 1000) {
      t.refresh();
      t.collect();
      if (!t.chat_pending.empty()) t.try_send_pending();
      t.engine_tick();
      t.onboard_tick();
      if (t.eng_latest_pending && t.scr == Scr::EngMenu) t.eng_latest_fetch();
      t.draw();
      last = now;
    }
  }
  return 0;
}

}  // namespace lh::tui
