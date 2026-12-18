#include "supervisor.h"
#include "sup_internal.h"

#include <httplib.h>

#include "draft_depth.h"
#include "engine.h"
#include "engine_history.h"
#include "metrics.h"
#include "planner_auto.h"
#include "planner_train.h"
#include "profiles.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace lh::sup {

using clock_ = std::chrono::steady_clock;

using detail::changed;
using detail::HSlot;
using detail::g_mtx;
using detail::g_fp_mtx;
using detail::g_applied_fp;
using detail::g_id_map;
using detail::g_emb;
using detail::g_sys;
using detail::g_slots;
using detail::g_busy_set;
using detail::g_busy_mtx;
using detail::park_before_idle_stop;
using detail::g_apply_mtx;
using detail::g_wake_lot;
using detail::g_shy_drafts;
using detail::g_shy_drafts_mtx;
using detail::g_draft_by_id;
using detail::g_draft_by_id_mtx;
using detail::path_eq;
using detail::steady_ms;
using detail::overrides_conf_path;
using detail::overrides_path;
using detail::harness_registry_maps;
using detail::stop_hslot;
using detail::fetch_child_slot_tokens;
using detail::schedule_form_probe;
using detail::ProbeCtx;
using detail::g_kv_probe;
using detail::save_resident_state;
using detail::wake_notify;
using detail::load_harness;
using detail::harness_unload_models_impl;

static std::thread g_idle;
static std::atomic<bool> g_idle_stop{false};

void start_idle_watchdog() {
  // Как вотчер реестра: joinable, иначе поток переживает деструктор
  // g_wake_lot. Сон кусочками — shutdown не ждёт целых 5 с.
  if (g_idle.joinable()) return;
  g_idle = std::thread([] {
    while (!g_idle_stop) {
      for (int i = 0; i < 50 && !g_idle_stop; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_idle_stop) break;
      config::Config cfg = config::current();
      // Сторож простоя per-слот: занятый слот не выселяется никогда.
      if (cfg.unload_after_min > 0) {
        // Окно простоя per-модельное: precision-first даёт удвоенное окно —
        // «право на неспешность» агента, который думает между шагами. Свойство
        // ФЛАГА, не чекпоинтов: динамика «окно меняется, когда кто-то создал
        // чекпоинт» — худший вид неожиданности.
        // Чекпоинты есть без флага, флаг есть без чекпоинтов — поведение
        // одинаково предсказуемо.
        const auto ov = detail::load_overrides();
        std::set<std::string> busy_snap;
        {
          std::lock_guard lb(g_busy_mtx);
          busy_snap = g_busy_set;
        }
        std::vector<std::string> to_sleep, dead;
        {
          std::lock_guard l(g_mtx);
          for (auto& [id, s] : g_slots) {
            if (s.st != St::Loaded) continue;
            if (!s.child || !s.child->alive()) {
              // Ребёнок умер сам (краш, OOM-killer) — слот в сон, будилка поднимет.
              dead.push_back(id);
              continue;
            }
            if (busy_snap.count(id)) {
              s.last_used = clock_::now(); // идёт генерация — не выгружаем посреди ответа
              continue;
            }
            int win = cfg.unload_after_min;
            const detail::ModelOverrides* o = detail::overrides_for(ov, id, s.path);
            if (o && o->precision_first) win = std::max(win, win * 2);
            auto idle = std::chrono::duration_cast<std::chrono::minutes>(
                            clock_::now() - s.last_used).count();
            if (idle >= win) to_sleep.push_back(id);
          }
        }
        for (auto& id : dead) {
          std::lock_guard l(g_mtx);
          auto it = g_slots.find(id);
          if (it == g_slots.end() || it->second.st != St::Loaded) continue;
          logf("harness: llama-server «%s» умер сам — слот в сон, следующий запрос разбудит",
               id.c_str());
          it->second.child.reset();
          it->second.port = 0;
          it->second.st = St::Asleep;
          changed();
        }
        for (auto& id : to_sleep) {
          // Перепроверка перед выстрелом: запрос мог начаться между снимком
          // и этим местом — выгружать модель посреди генерации нельзя.
          {
            std::lock_guard l2(g_busy_mtx);
            if (g_busy_set.count(id) > 0) continue;
          }
          // Окно для журнала — то же, по которому сработали: у
          // precision-first-моделей оно удвоено.
          int win = cfg.unload_after_min;
          {
            std::lock_guard l(g_mtx);
            auto it = g_slots.find(id);
            if (it != g_slots.end()) {
              const detail::ModelOverrides* o =
                  detail::overrides_for(ov, id, it->second.path);
              if (o && o->precision_first) win = std::max(win, win * 2);
            }
          }
          // Парковка KV слотов перед остановом (best-effort, [general]
          // slot-park): внутри — сохранение достойных слотов и повторная
          // перепроверка занятости/простоя после секундного HTTP. false —
          // модель ожила, останов отменить. Выселение по плану (load_harness)
          // и models_max паркую́т тоже (require_idle=false — вытеснение под
          // память/лимит).
          if (!park_before_idle_stop(id)) continue;
          logf("harness: простой %d+ мин — выгружаю «%s» (запрос к API разбудит автоматически)",
               win, id.c_str());
          // false — запрос начался между перепроверкой и остановом: атомарная
          // проверка занятости внутри stop_hslot отменила останов — слот
          // дорабатывает, сторож вернётся к нему в следующий тик.
          if (!stop_hslot(id, true)) continue;
        }
      }
      // Периодический тычок очереди: на случай потерянного будильника
      // (например, блокер выгружен внешним путём мимо наших нотификаторов).
      if (g_wake_lot.depth_total() > 0) wake_notify();
    }
  });
}

void stop_idle_watchdog() {
  g_idle_stop = true;
  if (g_idle.joinable()) g_idle.join();
}

// ---- вотчер реестра ----------------------------------------------------------
// Пользователь волен добавлять файлы в папку моделей и удалять оттуда — карта
// реестра обязана за этим следовать. Папка сканируется раз в две секунды
// (разбор заголовков кэшируется по размеру и времени — дёшево); изменение
// применяется, когда снимок устоялся: два одинаковых скана подряд означают,
// что файл докопирован, — растущий файл трогать нельзя. При удалениях слоты
// пропавших моделей выселяются (занятые — дорабатывают до выгрузки).

std::string registry_fingerprint() {
  config::Config cfg = config::current();
  auto list = lh::modelreg::scan(config::models_dir_resolved(cfg));
  std::string fp;
  for (auto& m : list) {
    size_t slash = m.path.find_last_of("/\\");
    std::string f = slash == std::string::npos ? m.path : m.path.substr(slash + 1);
    // mtime важен: файл могли заменить другим того же размера.
    fp += f + "|" + std::to_string(m.size) + "|" + m.arch + "|" +
          m.quant + "|" + std::to_string(m.mtime) + "\n";
  }
  // Правки переопределений тоже меняют карту — вотчер должен их замечать
  // (llmhost.conf — основной источник, model_overrides.json — legacy).
  // Хэш КОНТЕНТА, не mtime/размер: записи самого демона (пин, bench, /v0
  // settings) без семантических изменений не должны трогать слоты.
  std::error_code ec;
  for (const std::string& f : {overrides_conf_path(), overrides_path()}) {
    if (!fs::exists(f, ec)) continue;
    fp += "#" + f + "|" +
          std::to_string(std::hash<std::string>{}(lh::read_small_file(f))) + "\n";
  }
  return fp;
}

// [general] из llmhost.conf — глобальные настройки, тот же файл, что и
// per-model переопределения (решение юзера: один источник правды). Вотчер и
// все писатели идут через apply_registry_change, поэтому применяются здесь:
// diff с current() → set_current. Порты/bind/auth/cors живьём не перебиндить
// — их изменение логируется подсказкой, а current() не трогается (он честно
// описывает живой процесс до рестарта). Лупа нет: демон пишет conf только
// после set_current — diff пуст.
static void apply_general_from_conf() {
  config::Config parsed = config::load_from(config::conf_path());
  config::Config cur = config::current();
  auto a = config::settings_table(parsed), b = config::settings_table(cur);
  if (a == b) return;
  std::string hot, cold;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].second == b[i].second) continue;
    std::string& dst = config::needs_daemon_restart(a[i].first) ? cold : hot;
    dst += (dst.empty() ? "" : ", ") + a[i].first;
  }
  if (hot.empty()) {
    logf("config: llmhost.conf [general] изменён (%s) — вступит после рестарта: "
         "systemctl --user restart llmhostd",
         cold.c_str());
    return;
  }
  config::set_current(parsed);
  logf("config: llmhost.conf [general] изменён (%s) — применяю на лету%s",
       hot.c_str(),
       cold.empty() ? "" : ("; «" + cold + "» тоже изменены — проверь после рестарта демона")
                              .c_str());
}

// Тело apply_registry_change без замка: enable_mtp зовёт его под уже взятым
// g_apply_mtx, чтобы догнать свежие overrides ДО собственной загрузки.
void apply_registry_change_locked() {
  std::string fp_now = registry_fingerprint();
  {
    std::lock_guard l(g_fp_mtx);
    if (fp_now == g_applied_fp) return; // уже применено — не перестраиваем зря
  }
  // Сначала глобальные настройки ([general]) — загрузки ниже идут уже с
  // новыми значениями.
  apply_general_from_conf();
  // Догоняем карту id→путь и выселяем слоты моделей, файлы которых исчезли.
  // Занятый слот удалённого файла не убиваем: пусть доработает (загрузить
  // его заново всё равно не выйдет — честный отказ).
  std::map<std::string, std::string> old_map;
  {
    std::lock_guard l(g_mtx);
    old_map = g_id_map;
  }
  std::set<std::string> emb;
  std::map<std::string, std::string> sys;
  auto by_id = harness_registry_maps(emb, sys);
  std::vector<std::string> removed;
  for (auto& [id, p] : old_map) {
    bool still = false;
    for (auto& [i2, p2] : by_id) still = still || path_eq(p2, p);
    if (!still) removed.push_back(id);
  }
  // Снимок до g_mtx: g_busy_set мутируют прокси под g_busy_mtx.
  // Держать оба замка сразу нельзя — сторож берёт их в порядке
  // busy, затем g_mtx.
  std::set<std::string> busy_snap;
  {
    std::lock_guard lb(g_busy_mtx);
    busy_snap = g_busy_set;
  }
  {
    std::lock_guard l(g_mtx);
    g_id_map = by_id;
    g_emb = emb;
    g_sys = std::move(sys);
    for (auto& id : removed) {
      auto it = g_slots.find(id);
      if (it == g_slots.end()) continue;
      if (it->second.st == St::Loaded && busy_snap.count(id) > 0) {
        logf("harness: файл «%s» удалён, но модель занята — работаем до выгрузки",
             id.c_str());
        continue;
      }
      logf("harness: файл модели «%s» удалён — слот выгружен", id.c_str());
    }
  }
  for (auto& id : removed) {
    bool busy;
    {
      std::lock_guard lb(g_busy_mtx);
      busy = g_busy_set.count(id) > 0;
    }
    if (!busy) stop_hslot(id, false);
    std::lock_guard l(g_mtx);
    g_slots.erase(id); // слот без файла не resurrection-кандидат
  }
  logf("harness: реестр изменился — карта обновлена (%zu моделей%s)", by_id.size(),
       removed.empty() ? "" : ", есть удаления");
  changed();
  save_resident_state();
  {
    std::lock_guard l(g_fp_mtx);
    g_applied_fp = registry_fingerprint(); // вотчеру видно: изменения уже применены
  }
}

void apply_registry_change() {
  std::lock_guard apply_l(g_apply_mtx);
  apply_registry_change_locked();
}

static std::thread g_watcher;                 // вотчер реестра — joinable
static std::atomic<bool> g_watch_stop{false}; // флаг останова для shutdown

void start_watcher() {
  {
    std::lock_guard l(g_fp_mtx);
    g_applied_fp = registry_fingerprint();
  }
  // Откреплённый поток пережил бы статические деструкторы при выходе (TSan:
  // гонка деструктора g_applied_fp с живым вотчером) — держим joinable и
  // гасим в stop_watcher() из shutdown().
  if (g_watcher.joinable()) return;
  g_watcher = std::thread([] {
    std::string pending;
    int stable = 0;
    while (!g_watch_stop) {
      // Сон кусочками: shutdown не должен ждать полных 2 с.
      for (int i = 0; i < 20 && !g_watch_stop; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_watch_stop) break;
      std::string fp = registry_fingerprint();
      std::string applied;
      {
        std::lock_guard l(g_fp_mtx);
        applied = g_applied_fp;
      }
      if (fp == applied) {
        pending.clear();
        stable = 0;
        continue;
      }
      if (fp == pending) {
        if (++stable >= 2) { // снимок устоялся — файл докопирован
          apply_registry_change(); // сам обновит g_applied_fp
          pending.clear();
          stable = 0;
        }
      } else {
        pending = std::move(fp); // копируется — ждём устойствия
        stable = 0;
      }
    }
  });
}

void stop_watcher() {
  g_watch_stop = true;
  if (g_watcher.joinable()) g_watcher.join();
}

// ---- Сторож acceptance спекуляции -----------------------------------------
//
// llama-server печатает по завершении запроса «draft acceptance = X
// ( A accepted / B generated)» (формат плавает между пинами — парсер в
// util.cpp понимает несколько вариантов). Сторож раз в 30 с собирает
// последние отчёты в окно ПО СУММЕ СЧЁТЧИКОВ (не среднее rate — среднее
// врёт) и при устойчиво низком приёме отстраняет авто-draft: путь уходит
// в g_shy_drafts, слот в сон — будилка поднимет модель уже без спекуляции.
// До рестарта демона draft не вернётся — как dead-draft.
//
// Предохранители: окно набрало draft-accept-min-tokens черновиков; три
// плохих окна ПОДРЯД с новыми данными между ними (watermark по task-номеру
// — без новых отчётов счётчик не растёт); срабатывание не чаще раза в
// 30 минут. Ручной model-draft не отстраняется никогда (переопределения
// сильнее умной настройки) — одно предупреждение на сеанс ребёнка.

static std::thread g_guard;                    // сторож acceptance — joinable
static std::atomic<bool> g_guard_stop{false};  // флаг останова для shutdown

// ---- Сторож acceptance спекуляции, per-слот ----------------------------------
// Каждый ребёнок — отдельный процесс со своим кольцом stderr: атрибуция
// отчётов точная по слоту. Логика окна — сумма шести отчётов, минимум
// токенов, три плохих окна подряд, не чаще раза в 30 минут. Приговор: путь
// draft'а в g_shy_drafts, слот в сон — будилка поднимет модель уже без
// отстранённого черновика (find_draft shy-пути пропускает), перегружать
// немедленно не нужно.

// Разобрать хвост лога ребёнка: отчёты acceptance (a/b, b>0) и task-номера.
static void parse_acceptance_reports(
    const std::string& tail, std::vector<std::pair<long long, long long>>& reports,
    std::vector<long long>& tasks) {
  size_t pos = 0;
  while (pos <= tail.size()) {
    size_t eol = tail.find('\n', pos);
    std::string line = tail.substr(pos, eol == std::string::npos
                                            ? std::string::npos
                                            : eol - pos);
    pos = eol == std::string::npos ? tail.size() + 1 : eol + 1;
    double r;
    long long a, b;
    if (!lh::parse_draft_acceptance(line, r, a, b) || b <= 0) continue;
    long long task = -1;
    size_t t = line.find("task ");
    if (t != std::string::npos) task = std::atoll(line.c_str() + t + 5);
    reports.push_back({a, b});
    tasks.push_back(task);
  }
}

struct AcceptanceVerdict {
  bool triggered = false; // отстранить draft
  long long A = 0, B = 0; // окно (для логов)
  double acc = 0;
  int taken = 0;          // отчётов в окне
};

// Политика acceptance одна (раньше жила в двух экземплярах — тик по слотам
// и inline-ветка роутера — и молча расходилась).
struct AcceptanceWatch {
  long long pid = -1;            // pid ребёнка: смена — кольцо свежее, с нуля
  long long watermark = -1;      // task последнего разобранного отчёта
  int bad_streak = 0;            // подряд плохих окон с новыми данными
  long long last_trigger_ms = 0; // троттлинг приговора (30 мин)
  std::string manual_warned;     // кому уже предупредили про ручной draft

  AcceptanceVerdict feed(const std::string& who, long long child_pid,
                         const std::string& tail, bool auto_attached,
                         const config::Config& cfg) {
    AcceptanceVerdict v;
    if (child_pid != pid) {
      pid = child_pid;
      watermark = -1;
      bad_streak = 0;
      manual_warned.clear();
    }
    std::vector<std::pair<long long, long long>> reports;
    std::vector<long long> tasks;
    parse_acceptance_reports(tail, reports, tasks);
    if (reports.empty() || tasks.back() == watermark) return v; // нет нового
    watermark = tasks.back();
    long long A = 0, B = 0;
    int taken = 0;
    for (int i = (int)reports.size() - 1; i >= 0 && taken < 6; --i, ++taken) {
      A += reports[i].first;
      B += reports[i].second;
    }
    v.A = A;
    v.B = B;
    v.taken = taken;
    if (B < (long long)cfg.draft_accept_min_tokens) return v; // статистики мало
    v.acc = (double)A / (double)B;
    if (v.acc >= cfg.draft_accept_floor) {
      if (bad_streak)
        logf("acceptance: %s: окно оздоровилось — %d/%d (%.2f)", who.c_str(), (int)A,
             (int)B, v.acc);
      bad_streak = 0;
      return v;
    }
    if (!auto_attached) {
      // Ручной model-draft — юзерское переопределение: предупреждаем раз на
      // сеанс ребёнка, действие не совершаем.
      if (manual_warned != who) {
        manual_warned = who;
        logf("acceptance: %s: приём черновиков %d/%d (%.2f) ниже порога %.2f — "
             "draft задан вручную (model-draft в llmhost.conf), НЕ отстраняю; "
             "уберите ключ, если спекуляция не нужна",
             who.c_str(), (int)A, (int)B, v.acc, cfg.draft_accept_floor);
      }
      return v;
    }
    if (++bad_streak < 3) {
      logf("acceptance: %s: окно %d/%d (%.2f) ниже порога %.2f (%d/3)", who.c_str(),
           (int)A, (int)B, v.acc, cfg.draft_accept_floor, bad_streak);
      return v;
    }
    long long now_ms = steady_ms();
    if (last_trigger_ms && now_ms - last_trigger_ms < 30LL * 60 * 1000) {
      bad_streak = 0; // уже отстраняли недавно — спамить не надо
      return v;
    }
    last_trigger_ms = now_ms;
    bad_streak = 0;
    v.triggered = true;
    return v;
  }
};
std::map<std::string, AcceptanceWatch> g_hguard;
std::mutex g_hguard_mtx;

// Окно глубины черновика (раздел ниже); тот же 30-секундный тик.
void draft_depth_tick(const config::Config& cfg);

void harness_acceptance_tick(const config::Config& cfg) {
  std::map<std::string, HSlot> slots;
  {
    std::lock_guard l(g_mtx);
    slots = g_slots;
  }
  for (auto& [id, s] : slots) {
    if (s.st != St::Loaded || !s.child || !s.child->alive()) continue;
    // Точка кривой покрытия кэша MoE: движок печатает статистику при
    // остановке («llama_moe_cache: ... hit rate = X%»), кольцо ребёнка
    // держит хвост — ловим и учим локальность маршрутизации модели
    // (планировщик выводит a для аналитического выбора размера кэша).
    {
      int cache_mib = 0;
      {
        std::lock_guard pl(lh::sup::detail::g_plan_mtx);
        auto it = lh::sup::detail::g_plan_by_id.find(id);
        if (it != lh::sup::detail::g_plan_by_id.end()) cache_mib = it->second.moe_cache;
      }
      if (cache_mib > 0) {
        const std::string tail = s.child->log_tail();
        size_t pos = tail.find("llama_moe_cache:");
        if (pos != std::string::npos) {
          const size_t hr = tail.find("hit rate = ", pos);
          if (hr != std::string::npos) {
            const double hit = std::atof(tail.c_str() + hr + 11) / 100.0;
            if (hit > 0.0 && hit < 1.0) {
              lh::profiles::note_moe_point(id, cache_mib, hit);
              logf("moe-cache: %s: точка покрытия снята — кэш %d МиБ, "
                   "hit rate %.0f%%", id.c_str(), cache_mib, hit * 100.0);
            }
          }
        }
      }
    }
    std::string draft_path;
    bool auto_attached = false;
    {
      std::lock_guard l(g_draft_by_id_mtx);
      auto it = g_draft_by_id.find(id);
      if (it == g_draft_by_id.end()) continue;
      draft_path = it->second.first;
      auto_attached = it->second.second;
    }
    {
      std::lock_guard l(g_shy_drafts_mtx);
      if (g_shy_drafts.count(draft_path)) continue; // уже отстранён
    }
    std::lock_guard gl(g_hguard_mtx);
    AcceptanceWatch& g = g_hguard[id];
    const auto v =
        g.feed(id, (long long)s.child->pid(), s.child->log_tail(), auto_attached, cfg);
    if (!v.triggered) continue;
    {
      std::lock_guard l(g_shy_drafts_mtx);
      g_shy_drafts.insert(draft_path);
    }
    // Переживёт рестарт: вердикт «приёма нет» вынесен этому движку, но
    // переоткрывать его каждой первой загрузкой после рестарта — зряшный
    // круг slow-сессий и приговоров (так было с Flash-Next).
    lh::profiles::note_bad_draft(draft_path, "shy");
    logf("acceptance: %s: приём черновиков устойчиво низкий (%d/%d = %.2f < %.2f) — "
         "draft «%s» отстранён до рестарта демона; слот в сон, первый запрос "
         "поднимет модель без спекуляции",
         id.c_str(), (int)v.A, (int)v.B, v.acc, cfg.draft_accept_floor,
         draft_path.c_str());
    stop_hslot(id, true);
  }
  // Чистка состояний ушедших слотов, чтобы карта не росла вечно.
  std::lock_guard gl(g_hguard_mtx);
  for (auto it = g_hguard.begin(); it != g_hguard.end();) {
    if (slots.count(it->first)) ++it;
    else it = g_hguard.erase(it);
  }
}

void start_acceptance_guard() {
  if (g_guard.joinable()) return;
  g_guard = std::thread([] {
    while (!g_guard_stop) {
      for (int i = 0; i < 300 && !g_guard_stop; ++i) // 30 с кусочками
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_guard_stop) break;
      config::Config cfg = config::current();
      // Окно глубины черновика — тот же 30-секундный тик, но со своим гейтом
      // ([general] draft-n-max): выключенный сторож приёма не должен глушить
      // сбор точек живого трафика.
      draft_depth_tick(cfg);
      if (cfg.draft_accept_floor <= 0.0) continue;
      harness_acceptance_tick(cfg);
    }
  });
}

void stop_acceptance_guard() {
  g_guard_stop = true;
  if (g_guard.joinable()) g_guard.join();
}

// ---- Сборщик sustained-скоростей --------------------------------------------
//
// Живой трафик — бесплатный бенч на реальном контексте: warmup-замеры слепы
// к нему (128 токенов «Hi» на пустом контексте), а пара «кэш/база» из них
// даёт верное НАПРАВЛЕНИЕ выбора и неверный абсолютный прогноз (замер
// 13.11: a=4.23 сходится на 4k, хвост 260k невидим). Раз в ~10 с опрашиваем
// /metrics живых Loaded-детей (строго на чтение, HTTP вне g_mtx — как
// engine_metrics) и дельта-сэмплним декодирование: прирост ≥128 токенов
// окна даёт sustained-скорость формы фактического спавна — она перезаписывает
// warmup-запись: живой замер важнее,
// warmup остаётся бутстрапом первой загрузки).
//
// Гейты (план): только Loaded (Loading/Stopping не пишем); только слоты без
// draft (форма не несёт draft-состояния — пара честна лишь при одинаковом;
// консервативно не смешиваем). Контекст сэмпла — максимум n_past сессии
// слота на момент сэмпла (/slots ребёнка): едет в
// speed_ctx записи, пару сверяющую, и не трогает калибровочный ctx надбавки.

struct SustainState {
  metrics::SustainDelta delta;
  long long last_log_ms = 0; // троттлинг журнала: длинная сессия не топит log.txt
};
std::map<std::string, SustainState> g_sustain;
std::mutex g_sustain_mtx;

static std::thread g_sustain_thread;          // сборщик sustained — joinable
static std::atomic<bool> g_sustain_stop{false};

void start_sustained_collector() {
  if (g_sustain_thread.joinable()) return;
  g_sustain_thread = std::thread([] {
    while (!g_sustain_stop) {
      for (int i = 0; i < 100 && !g_sustain_stop; ++i) // ~10 с кусочками
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_sustain_stop) break;
      // Снимок слотов под g_mtx; HTTP и профили — вне замка.
      struct Kid {
        std::string id;
        int port = 0;
        std::string key;
        long long pid = 0;
        profiles::Form form{};
      };
      // draft-слоты отпадают до g_mtx: вложенный лок (g_mtx → draft) не нужен.
      std::set<std::string> drafted;
      {
        std::lock_guard ld(g_draft_by_id_mtx);
        for (auto& [id, _] : g_draft_by_id) drafted.insert(id);
      }
      std::vector<Kid> kids;
      {
        std::lock_guard l(g_mtx);
        for (auto& [id, s] : g_slots) {
          // Гейт состояний: пишем только в Loaded; формы нет (слот поднят
          // старым демоном) — замеру некуда ехать честно.
          if (s.st != St::Loaded || !s.child || !s.child->alive() || s.port <= 0 ||
              s.api_key.empty() || !s.spawn_form)
            continue;
          if (drafted.count(id)) continue; // draft не в форме — не смешиваем
          kids.push_back({id, s.port, s.api_key, (long long)s.child->pid(), *s.spawn_form});
        }
      }
      for (auto& k : kids) {
        httplib::Client cli("127.0.0.1", k.port);
        cli.set_connection_timeout(std::chrono::milliseconds(300));
        cli.set_read_timeout(std::chrono::milliseconds(500));
        auto res = cli.Get("/metrics", httplib::Headers{{"Authorization", "Bearer " + k.key}});
        if (!res || res->status != 200 || res->body.empty()) continue;
        const nlohmann::json series = metrics::parse_engine(res->body);
        if (!series.contains("tokens_predicted_total") ||
            !series.contains("tokens_predicted_seconds_total"))
          continue; // эмбеддеры и дети без телеметрии — мимо
        metrics::SustainDelta::Sample sm;
        {
          std::lock_guard ls(g_sustain_mtx);
          sm = g_sustain[k.id].delta.feed(k.pid, series["tokens_predicted_total"].get<double>(),
                                    series["tokens_predicted_seconds_total"].get<double>());
        }
        if (sm.n < metrics::kSustainMinTokens || sm.tps <= 0) continue;
        // Контекст сэмпла: максимум n_past сессии слота.
        uint32_t speed_ctx = 0;
        for (const auto& [sidx, n] : fetch_child_slot_tokens(k.port, k.key))
          if (n > 0 && (uint64_t)n > speed_ctx) speed_ctx = (uint32_t)n;
        profiles::note_speed(k.id, k.form, sm.tps, sm.n, speed_ctx);
        {
          std::lock_guard ls(g_sustain_mtx);
          SustainState& st = g_sustain[k.id];
          const long long now_ms = steady_ms();
          if (!st.last_log_ms || now_ms - st.last_log_ms >= 60 * 1000) {
            st.last_log_ms = now_ms;
            logf("sustain: «%s»: %d токенов окна с %.1f ток/с (ctx %u)%s",
                 k.id.c_str(), sm.n, sm.tps, speed_ctx,
                 speed_ctx ? "" : ", контекст не снялся");
          }
        }
      }
      // Чистка состояний ушедших слотов.
      std::lock_guard ls(g_sustain_mtx);
      for (auto it = g_sustain.begin(); it != g_sustain.end();) {
        bool gone = true;
        for (auto& k : kids)
          if (k.id == it->first) { gone = false; break; }
        if (gone) it = g_sustain.erase(it);
        else ++it;
      }
    }
  });
}

void stop_sustained_collector() {
  g_sustain_stop = true;
  if (g_sustain_thread.joinable()) g_sustain_thread.join();
}

// ---- Исследователь форм -----------------------------------------------------
//
// Проба KV меряет только соседний класс KV. Остальные формы (соседний грант
// кэша, соседний ncmoe) замеряются здесь — обобщение того же цикла
// (schedule_form_probe, параметризация, не копия лестницы). Одно окно
// простоя — один прогон: окно = половина unload-after-min, и отсчёт
// перезапускается пробой (она возвращает слоту свежий last_used), так что
// темп исследования сам следует за простоем.
//
// Гейты (условия AcceptanceWatch + план): резидент ровно один (проба
// спиливает его веса — второй резидент на общих картах получил бы чужую
// загрузку посреди окна), очередь пробуждения пуста, не busy, без живой
// KV-пробы; только MoE-вынос без блоков -ot (правило запасной карты живое —
// не пересобирается). Ручной moe-cache-mib (0/N) — решение юзера: исследо-
// ватель работает только в авто-режиме.
//
// Стоп (план): пара собрана И сетка сошлась (телеметрия потока 1), либо
// шесть форм на модель, либо два окна подряд без улучшения медианы.

struct ExplorerState {
  std::set<std::string> tried;   // кандидаты сеанса: неудача не вечна, но и не повтор
  size_t last_forms = 0;         // осевших форм на прошлом окне (для столлов)
  int stalls = 0;                // окон подряд без улучшения медианы
  long long last_launch_ms = 0;  // темп окна: отменённый прогон тоже потратил окно
};
std::map<std::string, ExplorerState> g_explorer;
std::mutex g_explorer_mtx;

static std::thread g_explorer_thread;         // исследователь форм — joinable
static std::atomic<bool> g_explorer_stop{false};

void start_form_explorer() {
  if (g_explorer_thread.joinable()) return;
  g_explorer_thread = std::thread([] {
    while (!g_explorer_stop) {
      for (int i = 0; i < 300 && !g_explorer_stop; ++i) // 30 с кусочками
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_explorer_stop) break;
      config::Config cfg = config::current();
      if (cfg.moe_cache_mib != -1 || cfg.unload_after_min <= 0) continue;
      if (g_wake_lot.depth_total() > 0) continue; // ждущих будить посреди пересадки нельзя
      const long long window_ms =
          60LL * 1000 * std::max(1, cfg.unload_after_min / 2);
      const auto window = std::chrono::minutes(std::max(1, cfg.unload_after_min / 2));
      // Снимок единственного резидента под g_mtx: busy — под своим замком
      // (порядок busy → g_mtx, как у сторожей).
      std::set<std::string> busy_snap;
      {
        std::lock_guard lb(g_busy_mtx);
        busy_snap = g_busy_set;
      }
      std::string id, key;
      int port = 0, warm_n = 0;
      std::shared_ptr<ProbeCtx> pc;
      profiles::Form f;
      // Гейт единственного резидента с допуском верификатора: проба
      // спиливает веса worker'а — второй резидент на
      // общих картах получил бы чужую загрузку посреди окна; назначенный
      // quality-verifier — штатный второй резидент, проба его не трогает.
      const std::string vmodel = cfg.quality_verifier;
      size_t residents = 0;
      bool verifier_live = false;
      {
        std::lock_guard l(g_mtx);
        for (auto& [sid, s] : g_slots) {
          if (s.st != St::Loaded) continue;
          ++residents;
          if (!vmodel.empty() && sid == vmodel) verifier_live = true;
        }
        if (residents != 1 && !(residents == 2 && verifier_live)) continue;
        for (auto& [sid, s] : g_slots) {
          if (s.st != St::Loaded || !s.child || !s.child->alive()) continue;
          if (busy_snap.count(sid) || g_kv_probe.count(sid)) continue; // занято/проба
          if (!vmodel.empty() && sid == vmodel) continue; // верификатор не пробуем
          if (!s.probe || !s.spawn_form) continue;
          if (clock_::now() - s.last_used < window) continue; // не отгулял окно простоя
          id = sid;
          port = s.port;
          key = s.api_key;
          warm_n = s.warm_n;
          pc = s.probe;
          f = *s.spawn_form;
        }
      }
      if (id.empty() || !pc) continue;
      // Только MoE-вынос без -ot: кандидаты меняют кэш/ncmoe, правило
      // запасной карты живое (свобода карты) — не пересобирается.
      if (!(f.moe_cache > 0 || f.ncmoe > 0 || f.exps_cpu) || f.ot_blocks > 0) continue;
      {
        std::lock_guard le(g_explorer_mtx);
        ExplorerState& st = g_explorer[id];
        const long long now_ms = steady_ms();
        if (st.last_launch_ms && now_ms - st.last_launch_ms < window_ms) continue;
        st.last_launch_ms = now_ms; // окно потрачено, чем бы прогон ни кончился
      }
      // Гейт холодного промпта — тот же, что внутри пробы (n > хвоста
      // прогрева): тёплый слот проба всё равно отменит; не жечь окно на
      // заведомую отмену (завершённый ход диалога держит n_past до выгрузки).
      {
        bool warm = false;
        for (const auto& [sidx, n] : fetch_child_slot_tokens(port, key))
          if (n > warm_n) {
            warm = true;
            break;
          }
        if (warm) continue;
      }

      profiles::LoopState ls = profiles::loop_of(id);
      {
        std::lock_guard le(g_explorer_mtx);
        ExplorerState& st = g_explorer[id];
        // Стоп: петля сошлась (пара есть, сетка вынесла вердикт) или форм
        // достаточно — план исследователя исполнен.
        // Стоп: петля сошлась (пара есть, сетка вынесла вердикт), вердикт
        // «качество» (форма отставлена гейтом — до смены резидента/движка,
        // вердикт сносится note_engine) или форм достаточно — план
        // исследователя исполнен.
        if ((ls.pair && ls.verdict == "grid") || ls.verdict == "quality" ||
            ls.forms >= 6) {
          if (ls.verdict == "quality")
            logf("explore: «%s»: сетка отставила кандидата гейтом качества — "
                 "петля остановлена (эскалация человеку — карточка модели)",
                 id.c_str());
          g_explorer.erase(id);
          continue;
        }
        // Новая осевшая форма с прошлого окна — улучшила медиану остальных?
        if (ls.speed_pts.size() > st.last_forms && st.last_forms > 0) {
          std::vector<double> others;
          for (size_t i = 0; i + 1 < ls.speed_pts.size(); ++i)
            others.push_back(ls.speed_pts[i].second); // свежайшая — последняя
          std::sort(others.begin(), others.end());
          const double med = others.empty()
                                 ? 0.0
                                 : (others.size() % 2 ? others[others.size() / 2]
                                                      : (others[others.size() / 2 - 1] +
                                                         others[others.size() / 2]) / 2.0);
          const double newest = ls.speed_pts.back().second;
          if (newest <= med) {
            if (++st.stalls >= 2) {
              logf("explore: «%s»: два окна без улучшения медианы — исследователя "
                   "форм остановил (%zu форм осело)", id.c_str(), (size_t)ls.forms);
              g_explorer.erase(id);
              continue;
            }
          } else {
            st.stalls = 0;
          }
        }
        st.last_forms = ls.speed_pts.size();

        // Кандидаты: соседний грант кэша (±шаг сетки), соседний ncmoe (±4).
        // Базовую форму не плодим — для моделей без пары её меряет
        // чередующаяся проба авто-ветки plan_for.
        const int layers = (int)pc->meta.n_layers;
        struct Cand {
          profiles::Form form;
          int ncmoe, cache;
          std::string what;
        };
        std::vector<Cand> cands;
        auto push = [&](profiles::Form c, int ncmoe, int cache, std::string what) {
          if (profiles::make_key(id, c) == profiles::make_key(id, f)) return;
          if (profiles::speed_settled(id, c)) return; // форма уже осела
          if (st.tried.count(profiles::make_key(id, c))) return;
          cands.push_back({c, ncmoe, cache, std::move(what)});
        };
        if (f.moe_cache > 0) {
          const int step = std::max(512, f.moe_cache / 4);
          if (f.moe_cache - step >= 512)
            push(profiles::Form{f.out_gpu, f.kv_q8, f.ubatch, f.cuda, f.exps_cpu, f.ncmoe,
                                f.ngl, f.moe_cache - step, f.ot_blocks},
                 -1, f.moe_cache - step, "кэш " + std::to_string(f.moe_cache - step) + " МиБ");
          push(profiles::Form{f.out_gpu, f.kv_q8, f.ubatch, f.cuda, f.exps_cpu, f.ncmoe,
                              f.ngl, f.moe_cache + step, f.ot_blocks},
               -1, f.moe_cache + step, "кэш " + std::to_string(f.moe_cache + step) + " МиБ");
        }
        if (f.ncmoe > 0) {
          if (f.ncmoe - 4 >= 0)
            push(profiles::Form{f.out_gpu, f.kv_q8, f.ubatch, f.cuda, f.exps_cpu, f.ncmoe - 4,
                                f.ngl, f.moe_cache, f.ot_blocks},
                 f.ncmoe - 4, -1, "ncmoe " + std::to_string(f.ncmoe - 4));
          if (f.ncmoe + 4 < layers)
            push(profiles::Form{f.out_gpu, f.kv_q8, f.ubatch, f.cuda, f.exps_cpu, f.ncmoe + 4,
                                f.ngl, f.moe_cache, f.ot_blocks},
                 f.ncmoe + 4, -1, "ncmoe " + std::to_string(f.ncmoe + 4));
        }
        if (cands.empty()) {
          g_explorer.erase(id); // соседей нет (или все осели) — делать нечего
          continue;
        }
        const Cand& c = cands.front();
        st.tried.insert(profiles::make_key(id, c.form));
        logf("explore: «%s»: окно простоя — замеряю соседнюю форму (%s)",
             id.c_str(), c.what.c_str());
        schedule_form_probe(id, port, pc,
                            {/*cand=*/c.form, /*ncmoe=*/c.ncmoe, /*cache=*/c.cache,
                             /*kv_q8=*/f.kv_q8, /*keep_on_win=*/false});
      }
    }
  });
}

void stop_form_explorer() {
  g_explorer_stop = true;
  if (g_explorer_thread.joinable()) g_explorer_thread.join();
}

// ---- Окно глубины черновика ---------------------------------------------------
//
// Точка базовой глубины снимается с живого трафика (бесплатный бенч): разности
// счётчиков /metrics ребёнка за тик (30 с, тот же поток, что сторож приёма)
// копятся по текущей глубине; окно 2048 токенов генерации даёт точку —
// токенов на шаг декодирования и микросекунд на шаг. Тот же источник, что у
// пробы глубины (schedule_form_probe): по строкам журнала движка число шагов
// восстанавливается только приблизительно, для точек они не используются.
// Смена глубины или ребёнка (другой pid) — окно заново; отскок счётчиков
// назад — ребёнок свежий, база с нуля.
//
// Сторож приёма тут же отстраняет черновик с плохим приёмом (draft-accept-
// floor) — с приёмом ниже порога отдельно разбираться не нужно.

struct DepthWin {
  long long pid = -1;
  int depth = 0;
  bool has = false;                                // база снята
  double tok = 0, secs = 0, steps = 0;             // база прошлого тика
  double sum_tok = 0, sum_secs = 0, sum_steps = 0; // окно (сумма дельт)
};
std::map<std::string, DepthWin> g_dwin;
std::mutex g_dwin_mtx;

void draft_depth_tick(const config::Config& cfg) {
  // Выключено ключом — окна не собираются, точки не пишутся.
  if (cfg.draft_n_max <= 0) return;
  struct Kid {
    std::string id;
    int port = 0;
    std::string key;
    long long pid = 0;
    int depth = 0;
  };
  std::vector<Kid> kids;
  {
    std::lock_guard l(g_mtx);
    for (auto& [id, s] : g_slots)
      if (s.st == St::Loaded && s.child && s.child->alive() && s.port > 0 &&
          !s.api_key.empty() && s.draft_n_max > 0)
        kids.push_back({id, s.port, s.api_key, (long long)s.child->pid(),
                        s.draft_n_max});
  }
  std::set<std::string> seen;
  for (auto& k : kids) {
    seen.insert(k.id);
    httplib::Client cli("127.0.0.1", k.port);
    cli.set_connection_timeout(std::chrono::milliseconds(300));
    cli.set_read_timeout(std::chrono::milliseconds(500));
    auto res =
        cli.Get("/metrics", httplib::Headers{{"Authorization", "Bearer " + k.key}});
    if (!res || res->status != 200 || res->body.empty()) continue;
    const nlohmann::json s = metrics::parse_engine(res->body);
    auto num = [&](const char* key) -> double {
      return s.contains(key) && s[key].is_number() ? s[key].get<double>() : -1.0;
    };
    const double tok = num("tokens_predicted_total");
    const double secs = num("tokens_predicted_seconds_total");
    const double steps = num("n_decode_total");
    if (tok < 0 || secs < 0 || steps < 0) continue; // телеметрии нет — мимо
    bool point_ready = false;
    double tok_ps = 0, us_ps = 0;
    {
      std::lock_guard lw(g_dwin_mtx);
      DepthWin& w = g_dwin[k.id];
      if (w.pid != k.pid || w.depth != k.depth) {
        w = DepthWin{}; // новый ребёнок/глубина — счётчики несравнимы
        w.pid = k.pid;
        w.depth = k.depth;
      }
      if (!w.has || tok < w.tok || secs < w.secs || steps < w.steps) {
        // Первая база или отскок назад (ребёнок свежий): считаем с этого
        // момента, старое окно в мусор.
        w.tok = tok;
        w.secs = secs;
        w.steps = steps;
        w.sum_tok = w.sum_secs = w.sum_steps = 0;
        w.has = true;
      } else {
        // Дельты тика дополняют окно.
        w.sum_tok += tok - w.tok;
        w.sum_secs += secs - w.secs;
        w.sum_steps += steps - w.steps;
        w.tok = tok;
        w.secs = secs;
        w.steps = steps;
      }
      if (w.sum_tok >= (double)lh::sup::detail::kDraftWindowTokens &&
          w.sum_steps >= 1.0 &&
          w.sum_secs > 0.0) {
        tok_ps = w.sum_tok / w.sum_steps;
        us_ps = w.sum_secs / w.sum_steps * 1e6;
        point_ready = true;
        w.sum_tok = w.sum_secs = w.sum_steps = 0; // окно началось заново
      }
    }
    if (!point_ready) continue;
    profiles::note_draft_depth(k.id, k.depth, tok_ps, us_ps);
    logf("draft-depth: «%s»: точка живого трафика — глубина %d: %.2f ток/шаг, "
         "%.1f мс/шаг",
         k.id.c_str(), k.depth, tok_ps, us_ps / 1000.0);
    // Правило выбора по измеренным точкам; вердикт оседает в профиле.
    std::vector<lh::sup::detail::DraftPoint> pts;
    for (auto& [depth, p] : profiles::draft_depth_of(k.id).pts)
      pts.push_back({depth, p.first, p.second});
    auto v = lh::sup::detail::draft_depth_decide(pts, k.depth);
    if (v) {
      profiles::note_draft_depth_state(k.id, v->found ? "found" : "flat", v->n);
      logf("draft-depth: «%s»: вердикт: %s, глубина %d%s",
           k.id.c_str(), v->found ? "найдена" : "flat (остаёмся на базовой)",
           v->n,
           v->found && v->n != k.depth ? " — калибровщик пересадит в простое"
                                       : "");
    }
  }
  // Чистка состояний ушедших слотов.
  std::lock_guard lw(g_dwin_mtx);
  for (auto it = g_dwin.begin(); it != g_dwin.end();) {
    if (seen.count(it->first)) ++it;
    else it = g_dwin.erase(it);
  }
}

// ---- Калибровщик глубины черновика ---------------------------------------------
//
// Добор точек в простое: лестница глубин снимается по одной за окно простоя
// через schedule_form_probe (тот же цикл «мерить форму в простое», правило
// конвейеров). Точка пробы — счётчики сразу после warmup (ребёнок свежий,
// его прогон и есть окно; снимает schedule_form_probe). Вердикт выносит
// правило draft_depth.h по накопленным точкам; найденная глубина сильнее
// стартовой: после вердикта модель пересаживается тем же циклом (keep=true).
//
// Гейты (по образцу исследователя форм): общий ключ draft-n-max > 0, у
// модели MTP-черновик (ребёнок едет с --spec-draft-n-max), ручной ключ
// секции не задан; очередь пробуждения пуста, резидент один (с допуском
// назначенного верификатора качества); модель не занята, живого промпта в
// слоте нет, прошло не меньше половины unload-after-min с последнего
// использования; другая проба не идёт; вердикт ещё не вынесен.

struct DepthTuneState {
  long long last_launch_ms = 0; // одно окно простоя — одна проба
  std::set<int> sent;           // глубины, уже посланные в этом сеансе:
                                // неудача не вечна, но и не повтор сеанса
};
std::map<std::string, DepthTuneState> g_ddepth;
std::mutex g_ddepth_mtx;

static std::thread g_ddepth_thread;          // калибровщик глубины — joinable
static std::atomic<bool> g_ddepth_stop{false};

void start_draft_depth_tuner() {
  if (g_ddepth_thread.joinable()) return;
  g_ddepth_thread = std::thread([] {
    while (!g_ddepth_stop) {
      for (int i = 0; i < 300 && !g_ddepth_stop; ++i) // 30 с кусочками
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_ddepth_stop) break;
      const config::Config cfg = config::current();
      if (cfg.draft_n_max <= 0 || cfg.unload_after_min <= 0) continue;
      if (g_wake_lot.depth_total() > 0) continue; // ждущих будить посреди пересадки нельзя
      const int half_idle = std::max(1, cfg.unload_after_min / 2);
      const auto window = std::chrono::minutes(half_idle);
      const long long window_ms = 60LL * 1000 * half_idle;
      // Снимок единственного резидента под g_mtx; busy — под своим замком
      // (порядок busy → g_mtx, как у сторожей).
      std::set<std::string> busy_snap;
      {
        std::lock_guard lb(g_busy_mtx);
        busy_snap = g_busy_set;
      }
      const std::string vmodel = cfg.quality_verifier;
      size_t residents = 0;
      bool verifier_live = false;
      std::string id, path, key;
      int port = 0, warm_n = 0, depth_now = 0;
      std::shared_ptr<ProbeCtx> pc;
      {
        std::lock_guard l(g_mtx);
        for (auto& [sid, s] : g_slots) {
          if (s.st != St::Loaded) continue;
          ++residents;
          if (!vmodel.empty() && sid == vmodel) verifier_live = true;
        }
        if (residents != 1 && !(residents == 2 && verifier_live)) continue;
        for (auto& [sid, s] : g_slots) {
          if (s.st != St::Loaded || !s.child || !s.child->alive()) continue;
          if (busy_snap.count(sid) || g_kv_probe.count(sid)) continue; // занято/проба
          if (!vmodel.empty() && sid == vmodel) continue; // верификатор не пробуем
          // MTP-черновик с глубиной: поле ставит load_harness только для
          // draft-mtp; у прочих типов кривая не измерялась.
          if (s.draft_n_max <= 0 || !s.probe) continue;
          if (clock_::now() - s.last_used < window) continue; // не отгулял окно простоя
          id = sid;
          path = s.path;
          port = s.port;
          key = s.api_key;
          warm_n = s.warm_n;
          depth_now = s.draft_n_max;
          pc = s.probe;
        }
      }
      if (id.empty() || !pc) continue;
      // Ручной ключ секции сильнее автоматики: подбор для модели не работает.
      {
        const auto ov = detail::load_overrides();
        const detail::ModelOverrides* o = detail::overrides_for(ov, id, path);
        if (o && o->draft_n_max_set) continue;
      }
      // Гейт холодного промпта — тот же, что внутри пробы: тёплый слот
      // проба всё равно отменит; не жечь окно на заведомую отмену.
      {
        bool warm = false;
        for (const auto& [sidx, n] : fetch_child_slot_tokens(port, key))
          if (n > warm_n) {
            warm = true;
            break;
          }
        if (warm) continue;
      }
      const profiles::DraftDepth dd = profiles::draft_depth_of(id);
      if (profiles::draft_depth_decided(id)) {
        // Вердикт вынесен: нечего мерять. Осталась пересадка на найденную
        // глубину, если она отличается от текущей (тот же цикл проб,
        // keep = true оставит победителя; попытка одна на сеанс).
        std::lock_guard lt(g_ddepth_mtx);
        DepthTuneState& st = g_ddepth[id];
        if (dd.n > 0 && dd.n != depth_now && !st.sent.count(-dd.n)) {
          const long long now_ms = steady_ms();
          if (st.last_launch_ms && now_ms - st.last_launch_ms < window_ms) continue;
          st.last_launch_ms = now_ms;
          st.sent.insert(-dd.n); // отрицательные — метки пересадки
          logf("draft-depth: «%s»: пересаживаю на найденную глубину %d (сейчас %d)",
               id.c_str(), dd.n, depth_now);
          schedule_form_probe(id, port, pc,
                              {/*cand=*/pc->form, /*ncmoe=*/-1, /*cache=*/-1,
                               /*kv_q8=*/pc->kv_q8, /*keep_on_win=*/true,
                               /*draft_n_max=*/dd.n});
        } else {
          g_ddepth.erase(id); // делать нечего — состояние сеанса не нужно
        }
        continue;
      }
      // Следующая глубина лестницы: измеренные и уже посланные в этом сеансе
      // пропускаются. Точку текущей (базовой) глубины даст живой трафик.
      int next = -1;
      for (int d : lh::sup::detail::kDraftLadder) {
        if (dd.pts.count(d)) continue;
        std::lock_guard lt(g_ddepth_mtx);
        if (g_ddepth.count(id) && g_ddepth[id].sent.count(d)) continue;
        next = d;
        break;
      }
      if (next < 0) {
        // Лестница исчерпана без вердикта (базовая точка живого трафика
        // ещё не набрана) — делать нечего до появления данных.
        std::lock_guard lt(g_ddepth_mtx);
        g_ddepth.erase(id);
        continue;
      }
      {
        std::lock_guard lt(g_ddepth_mtx);
        DepthTuneState& st = g_ddepth[id];
        const long long now_ms = steady_ms();
        if (st.last_launch_ms && now_ms - st.last_launch_ms < window_ms) continue;
        st.last_launch_ms = now_ms; // окно потрачено, чем бы прогон ни кончился
        st.sent.insert(next);
      }
      logf("draft-depth: «%s»: окно простоя — замеряю глубину %d (сейчас %d)",
           id.c_str(), next, depth_now);
      schedule_form_probe(id, port, pc,
                          {/*cand=*/pc->form, /*ncmoe=*/-1, /*cache=*/-1,
                           /*kv_q8=*/pc->kv_q8, /*keep_on_win=*/false,
                           /*draft_n_max=*/next});
    }
  });
}

void stop_draft_depth_tuner() {
  g_ddepth_stop = true;
  if (g_ddepth_thread.joinable()) g_ddepth_thread.join();
}

// ---- Проверка живости набора на новом пине -----------------------------------
//
// Установка другого релиза сносит замеры и просит проверку
// (engine::request_etalon_check, install). Модели набора [general]
// pin-etalon-models загружаются по одной — каждая загрузившаяся и
// декодирующая (warmup ≥128 токенов) модель отвечает «пин парк не сломал»,
// отказ записывается с причиной («unknown model architecture» = архитектуры
// нет в этом пине — нужен более свежий). Ток/с — справка рядом с записью,
// не гейт: сравнения со старыми замерами нет, пин ничем не блокируется —
// важно, что парк жив на релизе, а не что старые замеры верны.
// Запись — engine-history.json (engine_history.h). До прогона и
// между моделями — гейты тихой системы, как у исследователя форм: очередь
// пробуждения пуста, занятых нет, пробы форм не идут, image-ребёнок не
// генерирует; под трафиком прогон ждёт, а начатый — оборвает остаток.

namespace {

// Тихая система одним снимком: и для старта прогона, и для abort посреди.
bool etalon_quiet() {
  if (g_wake_lot.depth_total() > 0) return false;
  {
    std::lock_guard lb(g_busy_mtx);
    if (!g_busy_set.empty()) return false;
  }
  {
    std::lock_guard l(g_mtx);
    if (!g_kv_probe.empty()) return false;
  }
  return !image_generating();
}

} // namespace

static std::thread g_etalon_thread;   // проверка живости набора — joinable
static std::atomic<bool> g_etalon_stop{false};

void start_pin_etalon_runner() {
  if (g_etalon_thread.joinable()) return;
  g_etalon_thread = std::thread([] {
    while (!g_etalon_stop) {
      for (int i = 0; i < 100 && !g_etalon_stop; ++i) // 10 с кусочками
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_etalon_stop) break;
      if (!engine::take_etalon_check()) continue;
      config::Config cfg = config::current();
      std::vector<std::string> ids;
      { // список набора — id через запятую (check_setting уже нормализовал)
        size_t pos = 0;
        while (pos != std::string::npos) {
          size_t comma = cfg.pin_etalon_models.find(',', pos);
          std::string tok = cfg.pin_etalon_models.substr(
              pos, comma == std::string::npos ? std::string::npos : comma - pos);
          if (!tok.empty()) ids.push_back(tok);
          pos = comma == std::string::npos ? std::string::npos : comma + 1;
        }
      }
      if (ids.empty()) {
        logf("etalon: pin-etalon-models пуст — проверка не назначена "
             "(состав набора задаёт пользователь)");
        continue;
      }
      // Под трафиком прогон ждёт: система после установки и так пуста,
      // ждать приходится только если установка совпала с работой.
      while (!g_etalon_stop && !etalon_quiet())
        for (int i = 0; i < 100 && !g_etalon_stop; ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (g_etalon_stop) break;
      const std::string pin = engine::pinned_release();
      logf("etalon: проверяю набор на пине %s: %zu моделей", pin.c_str(),
           ids.size());
      engine_history::Etalon et;
      et.pin = pin;
      et.date = (long long)std::time(nullptr);
      bool aborted = false;
      for (auto& id : ids) {
        if (g_etalon_stop || !etalon_quiet()) {
          // Трафик пришёл посреди прогона — остаток набора не трогаем:
          // главное свойство прогона «не мешать работе»; допишет следующим
          // (запись того же пина заменяется).
          if (!g_etalon_stop) {
            logf("etalon: остаток набора оборван трафиком");
            aborted = true;
          }
          break;
        }
        engine_history::EtalonModel em;
        em.id = id;
        std::string path;
        {
          std::lock_guard l(g_mtx);
          auto it = g_id_map.find(id);
          if (it != g_id_map.end()) path = it->second;
        }
        if (path.empty()) {
          em.error = "нет в реестре моделей";
          logf("etalon: «%s»: %s", id.c_str(), em.error.c_str());
          et.models.push_back(std::move(em));
          continue;
        }
        engine::GateTicket t;
        std::string terr;
        if (!t.acquire(engine::GateTicket::Kind::Load, terr)) {
          // Чужая загрузка держит билет: вердикта модели в этом нет —
          // «не работает» в истории пина было бы ложью (17.12: Flash-Next
          // «не работает — a load is already running» рядом с бенчем).
          // Набор обрывается и переназначается целиком: запись того же
          // пина заменяется, частичный прогон истории не пишет.
          logf("etalon: «%s»: билет загрузки не взят (%s) — набор оборван",
               id.c_str(), terr.c_str());
          aborted = true;
          break;
        }
        std::vector<std::string> blockers;
        std::string lerr;
        if (load_harness(path, id, lerr, &blockers)) {
          em.ok = true;
          // Ток/с-справка — warmup-замер, который load_harness уже записал
          // в профиль формы фактического спавна; отдельного замера нет.
          profiles::Form f;
          bool have_form = false;
          {
            std::lock_guard l(g_mtx);
            auto sit = g_slots.find(id);
            if (sit != g_slots.end() && sit->second.spawn_form) {
              f = *sit->second.spawn_form;
              have_form = true;
            }
          }
          double tps = 0;
          int n = 0;
          if (have_form) profiles::speed_of(id, f, tps, n);
          em.tps = tps;
          logf("etalon: «%s»: работает%s", id.c_str(),
               tps > 0 ? "" : " (ток/с не снялся — на вердикт не влияет)");
        } else if (!blockers.empty()) {
          logf("etalon: «%s»: мешают занятые загрузки — набор оборван",
               id.c_str());
          aborted = true;
          break;
        } else {
          em.error = lerr;
          logf("etalon: «%s»: не работает — %s", id.c_str(), lerr.c_str());
        }
        et.models.push_back(std::move(em));
        // Система снова пуста для следующей модели набора.
        std::string uerr;
        harness_unload_models_impl(id, uerr, false);
      }
      if (aborted) {
        // Частичный прогон историю не пишет вовсе: переназначенная проверка
        // перепишет запись пина целиком. Пауза — чтобы не молотить билет
        // каждые 10 с под длинным бенчем (проверка возобновится при тишине,
        // гейт тишины выше).
        logf("etalon: набор оборван занятой системой — переназначаю "
             "(продолжит при тишине)");
        engine::request_etalon_check();
        for (int i = 0; i < 60 && !g_etalon_stop; ++i)
          std::this_thread::sleep_for(std::chrono::seconds(1));
        continue;
      }
      if (et.models.empty()) {
        logf("etalon: ни одной модели набора не проверено — записи нет");
        continue;
      }
      std::string werr;
      if (engine_history::record_etalon(et, werr)) {
        const size_t ok =
            std::count_if(et.models.begin(), et.models.end(),
                          [](const engine_history::EtalonModel& m) { return m.ok; });
        logf("etalon: пин %s: %zu из %zu работают — запись в engine-history.json%s",
             pin.c_str(), ok, et.models.size(), aborted ? " (оборван)" : "");
      } else {
        logf("etalon: запись не удалась: %s", werr.c_str());
      }
    }
  });
}

void stop_pin_etalon_runner() {
  g_etalon_stop = true;
  if (g_etalon_thread.joinable()) g_etalon_thread.join();
}

// ---- автожизненный цикл корректора (planner = auto) --------------------------
// Восьмой фоновый поток. Проход раз в ~10 минут: обучение — файлы и
// линейная алгебра на сотнях пар (миллисекунды), ни спавнов, ни VRAM, —
// поэтому гейт тихой системы etalon_quiet() не нужен. Пары пишутся
// record_profile в любом режиме ключа; поток только решает судьбу модели
// при planner = auto и молчит при heuristic/hybrid.
namespace {

// Дообучение при active, когда пары подросли на столько с последней модели.
constexpr int kRetrainGrow = 8;
// Попытка выпуска не чаще, чем раз в столько новых пар (иначе один и тот же
// отказ печатается в журнал каждые 10 минут).
constexpr int kRetryGrow = 5;

// Один проход обучателя. Все решения и их причины — в planner_auto.json,
// журнал — только смена фазы и вердикты попыток.
void planner_auto_pass() {
  config::Config cfg = config::current();
  if (cfg.planner != "auto") return; // heuristic копит пары, hybrid — ручной
  const std::string pin = engine::pinned_release();
  std::string aerr;
  planner_auto::State st = planner_auto::load(aerr);
  if (!aerr.empty()) return; // fail-closed: битое состояние не перезаписываем
  if (st.eng != pin) {
    // Смена релиза: применимость прошлой модели кончилась — цикл заново
    // (терминальный откат тоже снимается: новый релиз — новые данные).
    if (!st.eng.empty())
      logf("planner-auto: релиз %s → %s: цикл заново (пары релиза копятся)",
           st.eng.c_str(), pin.c_str());
    st = planner_auto::State{};
    st.eng = pin;
    st.date = (long long)std::time(nullptr);
    std::string werr;
    if (!planner_auto::save(st, werr)) logf("planner-auto: %s", werr.c_str());
  }
  std::string perr;
  const std::vector<planner_pairs::Pair> mine =
      planner_pairs::of_engine(planner_pairs::load(perr), pin);
  if (!perr.empty()) return; // битый датасет — тихий проход без решений
  const size_t n = mine.size();
  if (st.phase == "rollback") return; // терминальная фаза пина
  if (st.phase == "active") {
    // Самопроверка: модель удалили руками или она перестала применяться —
    // фаза вниз, пары копятся дальше (план и так fail-open, но фаза обязана
    // называть вещи своими именами).
    planner_ml::Model m;
    if (!m.load(config::planner_model_path(), pin)) {
      logf("planner-auto: модель не читается (%s) — фаза collecting",
           m.error.c_str());
      st.phase = "collecting";
      st.reason = "planner.model не читается: " + m.error;
      st.date = (long long)std::time(nullptr);
      std::string werr;
      if (!planner_auto::save(st, werr)) logf("planner-auto: %s", werr.c_str());
      return;
    }
    // Автооткат: скользящее MAE корректора на последних загрузках хуже
    // базовой ошибки аналитики на том же окне.
    const planner_train::LiveMae lm =
        planner_train::live_mae(mine, st.trained);
    if (lm.judge && lm.ml > lm.base) {
      char b[160];
      std::snprintf(b, sizeof(b),
                    "скользящее MAE корректора %.0f МиБ хуже аналитики %.0f "
                    "(%zu загрузок) — откат на эвристики",
                    lm.ml, lm.base, lm.n);
      logf("planner-auto: %s", b);
      st.phase = "rollback";
      st.reason = b;
      st.date = (long long)std::time(nullptr);
      std::string werr;
      if (!planner_auto::save(st, werr)) logf("planner-auto: %s", werr.c_str());
      return;
    }
    // Дообучение на подросших парах: planner.model перечитывается планом
    // на вызове — рестарт не нужен.
    const int base_n = std::max(st.trained_pairs, st.tried_pairs);
    if ((int)n - base_n >= kRetrainGrow) {
      st.tried_pairs = (int)n; // отказ гейтится так же, как выпуск
      const planner_train::TrainOut r = planner_train::train(mine);
      if (!r.ok) {
        // Критерии уже когда-то прошли; отказ дообучения — число к числу,
        // модель предыдущего обучения остаётся действующей.
        logf("planner-auto: дообучение отложено: %s", r.err.c_str());
        std::string werr;
        if (!planner_auto::save(st, werr)) logf("planner-auto: %s", werr.c_str());
        return;
      }
      std::string werr;
      if (!planner_train::write_model(config::planner_model_path(), r.model,
                                      pin, werr)) {
        logf("planner-auto: %s", werr.c_str());
        std::string serr; // попытка учтена и не повторяется каждый проход
        if (!planner_auto::save(st, serr)) logf("planner-auto: %s", serr.c_str());
        return;
      }
      st.trained = (long long)std::time(nullptr);
      st.trained_pairs = (int)n;
      st.pairs = (int)n;
      st.holdout_mae = r.holdout_mae;
      st.base_mae = r.base_mae;
      st.reason.clear();
      logf("planner-auto: дообучен на %zu парах: holdout MAE %.0f МиБ "
           "(аналитика %.0f)",
           n, r.holdout_mae, r.base_mae);
      std::string serr;
      if (!planner_auto::save(st, serr)) logf("planner-auto: %s", serr.c_str());
    }
    return;
  }
  // collecting: пары копятся; выпуск — когда данных достаточно и прошло
  // достаточно новых пар с прошлой попытки.
  if ((int)n < (int)planner_train::kMinPairs) return;
  if ((int)n - st.tried_pairs < kRetryGrow) return;
  st.tried_pairs = (int)n;
  const planner_train::TrainOut r = planner_train::train(mine);
  if (!r.ok) {
    logf("planner-auto: выпуск отложен (%zu пар, %zu форм): %s", n, r.forms,
         r.err.c_str());
    std::string werr;
    if (!planner_auto::save(st, werr)) logf("planner-auto: %s", werr.c_str());
    return;
  }
  std::string werr;
  if (!planner_train::write_model(config::planner_model_path(), r.model, pin,
                                  werr)) {
    logf("planner-auto: %s", werr.c_str());
    std::string serr; // попытка учтена — не повторяется каждый проход
    if (!planner_auto::save(st, serr)) logf("planner-auto: %s", serr.c_str());
    return;
  }
  st.phase = "active";
  st.pairs = (int)n;
  st.forms = (int)r.forms;
  st.trained = (long long)std::time(nullptr);
  st.trained_pairs = (int)n;
  st.holdout_mae = r.holdout_mae;
  st.base_mae = r.base_mae;
  st.reason.clear();
  st.date = (long long)std::time(nullptr);
  char b[160];
  std::snprintf(b, sizeof(b),
                "holdout MAE %.0f МиБ против аналитики %.0f (%.2f×), %zu пар, "
                "%zu форм",
                r.holdout_mae, r.base_mae,
                r.base_mae / std::max(r.holdout_mae, 1.0), n, r.forms);
  logf("planner-auto: выпущен на пине %s: %s — корректор включён "
       "(гейт доверия и кламп действуют)",
       pin.c_str(), b);
  std::string serr;
  if (!planner_auto::save(st, serr)) logf("planner-auto: %s", serr.c_str());
}

std::thread g_planner_thread;         // обучатель корректора — joinable
std::atomic<bool> g_planner_stop{false};

} // namespace

void start_planner_trainer() {
  if (g_planner_thread.joinable()) return;
  g_planner_thread = std::thread([] {
    // Первый проход скоро после старта (20 с): фаза пина и выпуск при
    // накопленном датасете не ждут первых десяти минут.
    for (int i = 0; i < 2 && !g_planner_stop; ++i)
      std::this_thread::sleep_for(std::chrono::seconds(10));
    while (!g_planner_stop) {
      if (!g_planner_stop) planner_auto_pass();
      for (int i = 0; i < 60 && !g_planner_stop; ++i) // ~10 мин кусочками
        std::this_thread::sleep_for(std::chrono::seconds(10));
    }
  });
}

void stop_planner_trainer() {
  g_planner_stop = true;
  if (g_planner_thread.joinable()) g_planner_thread.join();
}

} // namespace lh::sup
