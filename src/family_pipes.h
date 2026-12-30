// family_pipes — драйвер резидентного движка basalt по пайп-протоколу
// (этап D2 плана docs/plan-basalt-daemon-serve.md): демон сам играет роль
// управляющего слоя — спавн `--serve` с пайпами, насос строк, FIFO-очередь
// запросов, STOP при уходе клиента, разбор PT/RT/DONE/ERR.
//
// Протокол (serve/engine/process.py:1, src/program/serve):
//   запрос  — «GENT <max_new> [k=v ...] <nbytes>\n» + nbytes raw UTF-8;
//             STOP — досрочное завершение активного запроса; STATS — включить
//             консоль движка (периодные INFO-факты карт и планировщика —
//             источник метрик формы; шлётся драйвером сразу после READY);
//   ответы  — INFO k=v … (факты, в любое время), READY <ctx> [stop] (один раз
//             в начале), PT <n> <max_new>, RT <nbytes>\n<nbytes> (текст дельтой,
//             наш аддитивный глагол форка), T/P (токены и logprobs — текст
//             едет RT'ом, эти строки драйвер пропускает), XSLOT/XMAP/XGAP
//             (поток STATS — пропускаются), DONE <числа…> <слово завершения> …,
//             ERR <вид> … (in-band отказ), CONV … (кэш).
// Неизвестные строки — в журнал (их питоновский слой тоже кладёт в ответ и
// игнорирует, так что глагол RT безопасен для апстрима).
//
// Треды: один поток-читатель (насос stdout) и один поток-писатель (FIFO
// запросов в stdin — строгий порядок прихода, паритет service FIFO питона).
// Метрика requests_running — собственная правда демона (активный + очередь).

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <string_view>
#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "proc.h"

namespace lh::fpipe {

using Info = std::map<std::string, std::string>; // факты строки «INFO k=v …»

// Мажор пайп-протокола, который понимает этот демон (токен `INFO protocol=N`
// движка, план docs/plan-basalt-protocol-token.md). Движок без токена —
// protocol=0: принимается по политике совместимости (все живые сборки на
// одной линии). Аддитивные изменения мажор не поднимают; несовместимые —
// поднимают, и такой движок отвергается на спавне с честной причиной.
inline constexpr int kProtocolMajor = 2;

// Один вызов инструмента из ответа движка (протокол T2): TCS <id> <name>
// открывает, куски TCA конкатенируются в arguments, TCD закрывает — с него
// arguments целиком валидный JSON. Порядок — порядок TCS.
struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;
  bool closed = false;   // TCD увиден; без него вызов срезан (кап/смерть) — паритет питона: он не вызов
};

struct Reply {
  std::string text;       // склеенные RT-дельты (полный текст ответа)
  std::string reasoning;  // склеенные RTT-дельты (F3: размышление до </think>)
  std::vector<ToolCall> tools;  // вызовы из TCS/TCA/TCD (T3), в порядке TCS
  bool call_truncated = false;  // был вызов, срезанный капом (TCD не приехал)
  long long produced = 0; // 1-е число DONE (токенов сгенерировано)
  long long prompt = 0;   // PT (и 2-е число DONE)
  long long reused = 0;   // 8-е число DONE: промпт-токены из кэша разговора
                          // (usage.prompt_tokens_details.cached_tokens)
  long long thinking = 0; // токены запусков декода, чей текст ушёл кадром RTT
                          // (usage.completion_tokens_details.reasoning_tokens)
  bool think = false;     // PT ` think=1`: промпт открыл <think> (F3)
  std::string finish;     // слово завершения DONE (поле 5: stop, length, cancel, …)
  std::string err;        // payload in-band ERR или причина смерти/таймаута/ухода клиента
  std::string err_kind;   // первый токен ERR (context_overflow, …); пусто — успех;
                          // таймаут — «timeout», клиент ушёл — «client_gone»
  bool ok() const { return err.empty(); }
};

// Проба «запрос ещё нужен» (Alive): общий форвард передаёт флаг dead, который
// ставит stream_reply (клиент ушёл, истёк срок) — решение об уходе клиента и
// о сроке принимается в одном месте, на отдаче; драйвер слушается. Проба
// вернула false — запрос снимается с тем же эпилогом, что у таймаута: ещё не
// начатый уходит из очереди (чужой активный не трогает), активный получает
// STOP; ждущему — отказ err_kind «client_gone», finish=«cancel». Без пробы
// (пустая) — как прежде.
using Alive = std::function<bool()>;

class Engine {
 public:
  ~Engine();

  // Привязка к ребёнку, уже запущенному start_pipes (владелец — слот: его
  // Child держит процесс, pid/alive/stop_tree работает как у всех детей).
  // Драйвер заводит насос stdout и FIFO-писателя stdin и ждёт READY.
  // false — ребёнок умер до READY (err — журнал/причина).
  bool attach(proc::Child* child, int ready_timeout_ms, std::string& err);

  // Останов потоков драйвера: зовётся ВЛАДЕЛЬЦЕМ после того, как ребёнку
  // послан stop_tree (смерть процесса даёт EOF — насос выходит сам). До
  // stop_tree звать нельзя: насос заблокирован в чтении, join висел бы.
  void stop_streams();

  bool ready() const;        // READY увиден и ребёнок жив
  long long ctx() const;     // контекст из READY (0 — не готов)
  int protocol() const;      // мажор протокола движка: из токена; 0 — движок без токена
  Info info() const;         // факты INFO (копия под замком; растут по ходу жизни)
  bool alive();
  bool exited(int& code);
  pid_t pid();
  std::string log_tail();

  // Запрос GENT. kwargs — хвост k=v сэмплинга (temperature, seed, …).
  // on_delta — дельта текста (для SSE); false от колбэка значит «клиент ушёл»
  // — драйвер шлёт STOP (если READY обещал stop) и завершает запрос с
  // finish=«cancel». timeout_ms — потолок на весь запрос (0 — без потолка);
  // по истечении — STOP и err. FIFO: запросы обслуживаются в порядке вызова.
  // alive — проба сокета клиента (см. выше), по умолчанию нет.
  bool generate(const std::string& text, long long max_new,
                const std::vector<std::pair<std::string, std::string>>& kwargs,
                const std::function<bool(const std::string&)>& on_delta,
                int timeout_ms, Reply& out, std::string& err,
                const Alive& alive = {});
  bool generate(const std::string& text, long long max_new,
                const std::vector<std::pair<std::string, std::string>>& kwargs,
                const std::function<bool(const std::string&)>& on_delta,
                const std::function<bool(const std::string&)>& on_reason,
                int timeout_ms, Reply& out, std::string& err,
                const Alive& alive = {});
  // Вариант с on_tool (T3): start=true — это TCS (call несёт id/name; index —
  // позиция в Reply.tools), иначе кусок аргументов TCA (piece). false от
  // колбэка — «клиент ушёл», как у дельт текста.
  bool generate(const std::string& text, long long max_new,
                const std::vector<std::pair<std::string, std::string>>& kwargs,
                const std::function<bool(const std::string&)>& on_delta,
                const std::function<bool(const std::string&)>& on_reason,
                const std::function<bool(size_t, const ToolCall&, bool,
                                         std::string_view)>& on_tool,
                int timeout_ms, Reply& out, std::string& err,
                const Alive& alive = {});

  // Запрос MSG (F2): тело — JSON {messages, tools?, add_generation_prompt?,
  // kwargs?} — движок рендерит chat-шаблон пака и токенизирует сам. kwargs —
  // хвост k=v сэмплинга на строке запроса (temperature/seed/…), не шаблонные.
  // on_reason — дельта размышления (RTT, F3); null — копится в Reply.reasoning.
  bool generate_msg(const std::string& json_body, long long max_new,
                    const std::vector<std::pair<std::string, std::string>>& kwargs,
                    const std::function<bool(const std::string&)>& on_delta,
                    const std::function<bool(const std::string&)>& on_reason,
                    int timeout_ms, Reply& out, std::string& err,
                    const Alive& alive = {});
  // MSG с on_tool (T3) — семантика как у generate с on_tool.
  bool generate_msg(const std::string& json_body, long long max_new,
                    const std::vector<std::pair<std::string, std::string>>& kwargs,
                    const std::function<bool(const std::string&)>& on_delta,
                    const std::function<bool(const std::string&)>& on_reason,
                    const std::function<bool(size_t, const ToolCall&, bool,
                                             std::string_view)>& on_tool,
                    int timeout_ms, Reply& out, std::string& err,
                    const Alive& alive = {});

  // Активный + ждущие в очереди — метрика requests_running демона.
  int running() const;

  // Отмена всех живых запросов — принудительная выгрузка занятого резидента
  // (POST /v0/unload с force). Эпилог тот же, что у ухода клиента: не начатые
  // уходят из очереди, активный получает STOP (если READY обещал stop) и
  // закрывается своим DONE; каждому — err_kind «<kind>», err «<why>»,
  // finish=«cancel». Возвращает число снятых. Драйвер и движок живы —
  // следующие запросы обслуживаются.
  int cancel_all(const std::string& kind, const std::string& why);

 private:
  struct Task; // один запрос в очереди писателя

  void pump_loop(int fd);
  void writer_loop();
  // Общий хвост generate/generate_msg: verb («GENT»/«MSG») + тело строки.
  bool run_task(const std::string& verb, std::string body, long long max_new,
                const std::vector<std::pair<std::string, std::string>>& kwargs,
                const std::function<bool(const std::string&)>& on_delta,
                const std::function<bool(const std::string&)>& on_reason,
                const std::function<bool(size_t, const ToolCall&, bool,
                                         std::string_view)>& on_tool,
                int timeout_ms, Reply& out, std::string& err,
                const Alive& alive);
  void finish_task(Task& t);           // DONE/ERR/смерть/отмена: уведомить ждущего
  // Эпилог смерти диалога — общий для насоса (EOF, протокольная смерть) и
  // писателя (исключение — аудит 25.12, С2): cause попадает в dead_err_
  // первым записавшим, активная задача и очередь получают честный отказ,
  // все ждущие разбужены.
  void die(const std::string& cause);
  bool write_all(const std::string& bytes, std::string& err);

  proc::Child* child_ = nullptr;       // не владеем: Child держит слот
  bool attached_ = false;
  std::thread pump_, writer_;
  mutable std::mutex m_;
  std::condition_variable cv_;
  bool ready_ = false;                 // READY увиден
  long long ctx_ = 0;
  int protocol_ = 0;                   // мажор протокола движка (токен INFO до READY; 0 — нет токена)
  bool can_stop_ = false;              // READY обещал «stop»
  bool dead_ = false;                  // stdout закрылся — движка больше нет
  std::string dead_err_;               // хвост журнала при смерти (диагностика)
  Info info_;
  // Задачи — в куче с раздельным владением (находка 25.12: стековый Task
  // уничтожался по таймауту раньше, чем насос и писатель отпускали его
  // указатели — detached-хвост читал освобождённое): очередь, current_ и
  // местные копии потоков держат доли — объект жив, пока он кому-нибудь нужен.
  std::deque<std::shared_ptr<Task>> queue_; // FIFO писателя
  std::shared_ptr<Task> current_;      // запрос, чьи строки едет читать насос
  std::atomic<int> generation_{0};     // поколение pump/writer для останова
};

} // namespace lh::fpipe
