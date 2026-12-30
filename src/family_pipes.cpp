#include "family_pipes.h"

#include <chrono>
#include <thread>
#include <cstdio>
#include <fstream>
#include <cstring>

#include "util.h"

namespace lh::fpipe {

namespace {

// Чтение строки (до \n) из fd по одному байту — протокол движка неширокий,
// скорость не важна; framed-тела (RT) читает вызывающий по nbytes.
// Потолки живучести: легитимные кадры — окна декода (сотни КБ), строки
// протокола — заголовки и INFO. Сверх потолка — смерть драйвера с честной
// причиной (аудит 25.12: bad_alloc в насосе умирал процессом, а не слотом).
constexpr size_t kLineBytesMax = 1 << 20;
constexpr size_t kFrameBytesMax = 16 << 20;

bool read_line(int fd, std::string& line, bool& eof, bool& over) {
  line.clear();
  eof = false;
  over = false;
  char c;
  for (;;) {
    ssize_t n = ::read(fd, &c, 1);
    if (n == 0) { eof = true; return !line.empty(); }
    if (n < 0) {
      if (errno == EINTR) continue;
      eof = true;
      return !line.empty();
    }
    if (c == '\n') return true;
    if (line.size() >= kLineBytesMax) { over = true; return false; }
    line.push_back(c);
  }
}

// Ровно nbytes сырых байт (тело RT).
bool read_exact(int fd, size_t n, std::string& out, bool& eof) {
  out.clear();
  out.resize(n);
  size_t done = 0;
  while (done < n) {
    ssize_t got = ::read(fd, out.data() + done, n - done);
    if (got == 0) { eof = true; out.resize(done); return false; }
    if (got < 0) {
      if (errno == EINTR) continue;
      eof = true;
      out.resize(done);
      return false;
    }
    done += (size_t)got;
  }
  return true;
}

bool write_all_fd(int fd, const char* p, size_t n) {
  while (n > 0) {
    ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += w;
    n -= (size_t)w;
  }
  return true;
}

// Поля DONE (src/program/serve/request_finish.cpp): <произведено> <промпт>
// <мс префилла> <мс декода> <завершение> <черновики принято> <черновики
// предложено> <из кэша разговора> …. Читаются 1, 2, 5 и 8-е. Отказоустойчиво:
// формат движка живой, незнакомые позиции не роняют разбор.
void parse_done(const std::string& payload, Reply& r) {
  std::string f[8];
  size_t pos = 0;
  for (int i = 0; i < 8 && pos <= payload.size(); ++i) {
    const size_t sp = payload.find(' ', pos);
    f[i] = payload.substr(pos, sp == std::string::npos ? std::string::npos : sp - pos);
    if (sp == std::string::npos) break;
    pos = sp + 1;
  }
  const auto num = [&](int i) {
    try {
      return std::stoll(f[i]);
    } catch (...) {
      return 0LL;
    }
  };
  r.produced = num(0);
  r.prompt = num(1);
  r.finish = f[4];
  r.reused = num(7);
}

} // namespace

struct Engine::Task {
  // Запрос.
  std::string body;           // GENT/MSG-строка целиком (голова + тело)
  std::function<bool(const std::string&)> on_delta;
  std::function<bool(const std::string&)> on_reason;
  std::function<bool(size_t, const ToolCall&, bool, std::string_view)> on_tool;
  int timeout_ms = 0;
  // Результат (под m_).
  Reply reply;
  bool done = false;
  bool abandoned = false;     // клиент ушёл/таймаут: STOP и приём хвоста без колбэка
  bool detached = false;      // таймаут-отказ уже отдан: поздние строки задачи игнорируются
};

Engine::~Engine() { stop_streams(); }

bool Engine::attach(proc::Child* child, int ready_timeout_ms, std::string& err) {
  child_ = child;
  if (child_->out_fd() < 0 || child_->in_fd() < 0) {
    err = "ребёнок запущен не в пайповом режиме (start_pipes)";
    child_ = nullptr;
    return false;
  }
  const int gen = ++generation_;
  pump_ = std::thread([this, gen] { pump_loop(child_->out_fd()); });
  writer_ = std::thread([this, gen] { writer_loop(); });
  attached_ = true;

  // READY с потолком: смерть ребёнка до READY — честная причина из журнала.
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(ready_timeout_ms);
  std::unique_lock l(m_);
  bool ok = cv_.wait_until(l, deadline, [&] { return ready_ || dead_; });
  if (!ok) err = "движок не ответил READY за " + std::to_string(ready_timeout_ms) + " мс";
  else if (dead_) err = "движок умер до READY: " + dead_err_;
  if (!ok || dead_) {
    l.unlock();
    // Порядок контракта: сначала останов ребёнка — смерть даёт EOF, и насос
    // выйдет из блокирующего чтения (join до него на живом ребёнке висел бы).
    child_->stop_tree();
    stop_streams();
    child_ = nullptr;
    return false;
  }
  // Токен протокола: движок печатает INFO protocol=N до READY; факт собран
  // насосом независимо от READY. Чужой мажор — честный отказ спавна без
  // молчаливого respawn-цикла (причина одна и та же на каждый запрос);
  // отсутствие токена = protocol=0 — принять по политике совместимости.
  // (l держит m_ — читаем под ним, unlock перед остановом ребёнка.)
  {
    const auto it = info_.find("protocol");
    protocol_ = 0;
    if (it != info_.end()) {
      try {
        protocol_ = std::stoi(it->second);
      } catch (...) {
        protocol_ = 0;
      }
    }
    if (protocol_ != 0 && protocol_ != kProtocolMajor) {
      err = "движок говорит протоколом " + std::to_string(protocol_) +
            ", демон понимает {" + std::to_string(kProtocolMajor) + "}";
      l.unlock();
      // Порядок контракта: останов ребёнка, останов потоков, отвязка.
      child_->stop_tree();
      stop_streams();
      child_ = nullptr;
      return false;
    }
  }
  l.unlock();
  // Глагол STATS (их питон шлёт его же): включает консоль движка — периодные
  // INFO-факты карт (KV-часть) и планировщика (running), source метрик формы.
  // Ребёнок умер сразу после READY — записи больше нет, это не ошибка attach.
  std::string werr;
  (void)write_all("STATS\n", werr);
  return true;
}

int Engine::protocol() const {
  std::lock_guard l(m_);
  return protocol_;
}

void Engine::stop_streams() {
  if (!attached_) return;
  ++generation_; // будит писателя; насос выходит на EOF (ребёнку уже послан stop_tree)
  cv_.notify_all();
  if (pump_.joinable()) pump_.join();
  if (writer_.joinable()) writer_.join();
  attached_ = false;
}

// Первые слова строк stdout движка, которые сервер-оракул читает или
// сознательно игнорирует (process_lines.py PROTOCOL_LINES + CONSOLE_LINES);
// драйвер разбирает из них INFO, READY, T, PT, DONE, ERR, RT/RTT, TCS/TCA/TCD,
// остальные пропускает. PL и P — logprobs (оракул применяет, драйвер пока
// пропускает — «Отложенное»); PROMPT/PMATCH/BADM/BWAIT/WAIT/BT/BP/BDONE —
// пакетные и held-промпты, которых демон не шлёт. CONSOLE — строка стаба
// движка (tests/pipe_engine_stub.py), в списке была и прежде. Список читается
// ПОСЛЕ разбираемых глаголов: PT и P есть и в нём.
static bool known_ignored(const std::string& line) {
  static const char* const kKnown[] = {
      "auto flags:", "CONV ",     "CONSOLE", "XSLOT",    "XMAP",   "XGAP",
      "REUSED ",     "RESUME ",   "PP ",     "PL ",      "PT ",    "T ",
      "P ",          "PROMPT ",   "PMATCH ", "BADM ",    "BWAIT ", "WAIT ",
      "BT ",         "BP ",       "BDONE ",  "YIELDED ", "VRAM ",  "TRACE ",
      "CACHE ",      "ENC ",      "VIDEO "};
  for (const char* p : kKnown)
    if (line.rfind(p, 0) == 0) return true;
  return false;
}

bool Engine::ready() const {
  std::lock_guard l(m_);
  return ready_ && !dead_;
}

long long Engine::ctx() const {
  std::lock_guard l(m_);
  return ctx_;
}

Info Engine::info() const {
  std::lock_guard l(m_);
  return info_;
}

bool Engine::alive() { return child_ && child_->alive(); }

bool Engine::exited(int& code) { return child_ ? child_->exited(code) : (code = 0, true); }

pid_t Engine::pid() { return child_ ? child_->pid() : -1; }

std::string Engine::log_tail() { return child_ ? child_->log_tail() : std::string(); }

int Engine::running() const {
  std::lock_guard l(m_);
  return (current_ ? 1 : 0) + (int)queue_.size();
}

int Engine::cancel_all(const std::string& kind, const std::string& why) {
  bool stop = false;
  int n = 0;
  {
    std::lock_guard l(m_);
    if (current_ && !current_->done) {
      auto& cur = *current_;
      if (cur.reply.err.empty()) {
        cur.reply.err = why;
        cur.reply.err_kind = kind;
      }
      cur.reply.finish = "cancel";
      // Кадры активного дальше не читаются и клиенту не едут (идиома отмены
      // по уходу клиента). Из очереди писателя он не выходит: DONE от движка
      // закрывает его в насосе — раньше писатель не двинется дальше.
      cur.abandoned = true;
      cur.detached = true;
      stop = can_stop_;
      ++n;
    }
    for (const std::shared_ptr<Task>& t : queue_) {
      if (t->done) continue;
      if (t->reply.err.empty()) {
        t->reply.err = why;
        t->reply.err_kind = kind;
      }
      t->reply.finish = "cancel";
      finish_task(*t);
      ++n;
    }
    queue_.clear();
    cv_.notify_all();
  }
  if (stop) {
    std::string werr;
    write_all("STOP\n", werr);
  }
  return n;
}

bool Engine::write_all(const std::string& bytes, std::string& err) {
  int fd = child_ ? child_->in_fd() : -1;
  if (fd < 0) {
    err = "stdin движка закрыт";
    return false;
  }
  if (!write_all_fd(fd, bytes.data(), bytes.size())) {
    err = "запись в stdin движка не удалась: " + std::string(std::strerror(errno));
    return false;
  }
  return true;
}

void Engine::finish_task(Task& t) {
  t.done = true;
  cv_.notify_all();
}

// Смерть драйвера по протоколу: причина едет в dead_err_ (эпилог насоса),
// не перекрывая журнал ребёнка.
void pump_protocol_death(std::string& reason, const std::string& what) {
  if (reason.empty()) reason = what;
  logf("fpipe: %s", what.c_str());
}

// Эпилог смерти диалога — общий для насоса (EOF, протокольная смерть) и
// писателя (исключение — аудит 25.12, С2): throw в любом из потоков —
// смерть диалога, не процесса. Причина в dead_err_ — первым записавшим;
// активная задача и очередь получают честный отказ, все разбужены.
void Engine::die(const std::string& cause) {
  std::lock_guard l(m_);
  if (!cause.empty() && dead_err_.empty()) dead_err_ = cause;
  dead_ = true;
  if (current_) {
    if (current_->reply.err.empty()) {
      current_->reply.err = "движок умер посреди запроса: " + dead_err_;
      current_->reply.err_kind = "engine_died";
    }
    finish_task(*current_);
    current_ = nullptr;
  }
  for (const std::shared_ptr<Task>& t : queue_) {
    if (t->reply.err.empty()) {
      t->reply.err = "движок умер до начала запроса: " + dead_err_;
      t->reply.err_kind = "engine_died";
    }
    finish_task(*t);
  }
  queue_.clear();
  cv_.notify_all();
}

void Engine::pump_loop(int fd) {
  const int gen = generation_.load();
  std::string line;
  bool eof = false;
  std::string death;   // причина протокольной смерти (пусто — EOF/журнал ребёнка)
  long long t_batch = 0; // строки T с прошлой отдачи текста: токены одного запуска декода
  const bool trace = std::getenv("LH_FPIPE_TRACE") != nullptr;
  try {
  while (!eof) {
    bool over = false;
    if (!read_line(fd, line, eof, over)) {
      if (over) { pump_protocol_death(death, "строка движка сверх потолка 1 МиБ — диалог рассинхронизирован"); break; }
      if (eof) break;
      continue;
    }
    if (trace) logf("fpipe: << %s", line.c_str());

    if (line.rfind("T ", 0) == 0) {
      // Один токен ответа (T <id>): движок печатает строки токенов запуска
      // декода подряд, текст запуска следует кадрами — счёт читает ветка RT/RTT.
      ++t_batch;
      continue;
    }
    if (line.rfind("RTT ", 0) == 0 || line.rfind("RT ", 0) == 0) {
      // Framed-дельта: RT/RTT <nbytes>\n + тело. Тело может нести любые байты.
      const bool reasoning = line[2] == 'T';
      size_t n = 0;
      try {
        n = (size_t)std::stoull(line.substr(reasoning ? 4 : 3));
      } catch (...) {
        pump_protocol_death(death, "кривой заголовок framed-кадра «" + line.substr(0, 40) + "» — ресинк невозможен, останавливаю диалог");
        break;
      }
      if (n > kFrameBytesMax) {
        pump_protocol_death(death, "кадр объявляет " + std::to_string((unsigned long long) n) +
                            " байт — сверх потолка 16 МиБ");
        break;
      }
      std::string body;
      if (!read_exact(fd, n, body, eof)) break;
      std::lock_guard l(m_);
      // Токены запуска, чей текст ушёл кадром размышления, — счётчик
      // reasoning_tokens (оракул считает токены, выданные в состоянии
      // reasoning). Без спекуляции запуск — один токен, и счёт точный; при
      // спекуляции запуск с закрывающим </think> относится к размышлению целиком.
      if (reasoning && current_ && !current_->done) current_->reply.thinking += t_batch;
      if (current_ && !current_->abandoned && !current_->detached) {
        if (reasoning) current_->reply.reasoning += body;
        else current_->reply.text += body;
      }
      std::string delta = body;
      auto cur = current_;   // доля shared_ptr: задача жива и вне лока
      bool alive_cb = true;
      if (cur && !cur->abandoned && !cur->detached) {
        const auto& cb = reasoning ? (cur->on_reason ? cur->on_reason : cur->on_delta)
                                   : cur->on_delta;
        const bool is_reason = reasoning && cur->on_reason;
        if (cb) {
          m_.unlock();
          alive_cb = cb(delta);
          m_.lock();
          if (!alive_cb && cur == current_ && !cur->done) {
            cur->abandoned = true;
            cur->reply.finish = "cancel";
          }
        }
      }
      if (cur && cur->abandoned && can_stop_ && !cur->done) {
        std::string werr;
        write_all("STOP\n", werr);
      }
      t_batch = 0; // текст запуска отдан — следующие строки T принадлежат новому
      continue;
    }
    if (line.rfind("TCS ", 0) == 0 || line.rfind("TCA ", 0) == 0 ||
        line == "TCD") {
      // Строки вызова (протокол T2): TCS <id> <name> открывает, TCA <nbytes>\n
      // + тело несёт кусок аргументов (framed, как RT), TCD закрывает. С TCD
      // конкатенация кусков — валидный JSON вызова; разбор самим демоном
      // ничего не решает — аргументы едут клиенту строкой, как у OpenAI.
      if (line == "TCD") {           // закрытие данных не несёт, но оно — признак целого вызова
        std::lock_guard l(m_);
        if (current_ && !current_->reply.tools.empty()) current_->reply.tools.back().closed = true;
        continue;
      }
      const bool open = line[2] == 'S';
      size_t n = 0;
      if (!open) {
        try {
          n = (size_t)std::stoull(line.substr(4));
        } catch (...) {
          pump_protocol_death(death, "кривой заголовок TCA «" + line.substr(0, 40) + "» — останавливаю диалог");
          break;
        }
        if (n > kFrameBytesMax) {
          pump_protocol_death(death, "TCA объявляет " + std::to_string((unsigned long long) n) +
                              " байт — сверх потолка 16 МиБ");
          break;
        }
      }
      std::string piece;
      if (!open && !read_exact(fd, n, piece, eof)) break;
      std::lock_guard l(m_);
      if (current_ && !current_->abandoned && !current_->detached) {
        auto cur = current_;   // доля shared_ptr: задача жива и вне лока
        if (open) {
          const size_t sp = line.find(' ', 4);
          ToolCall call;
          call.id = line.substr(4, sp == std::string::npos ? std::string::npos : sp - 4);
          if (sp != std::string::npos) call.name = line.substr(sp + 1);
          cur->reply.tools.push_back(std::move(call));
        } else if (!cur->reply.tools.empty()) {
          cur->reply.tools.back().arguments += piece;
        }
        if (cur->on_tool && !cur->reply.tools.empty()) {
          const size_t index = cur->reply.tools.size() - 1;
          const ToolCall& call = cur->reply.tools.back();
          // Колбэк вне лока (идиома RT-ветки): клиентская запись — сеть.
          m_.unlock();
          const bool alive_cb = open ? cur->on_tool(index, call, true, {})
                                     : cur->on_tool(index, call, false, piece);
          m_.lock();
          if (!alive_cb && cur == current_ && !cur->done) {
            cur->abandoned = true;
            cur->reply.finish = "cancel";
            if (can_stop_) {
              std::string werr;
              write_all("STOP\n", werr);
            }
          }
        }
      }
      continue;
    }
    if (line.rfind("INFO ", 0) == 0) {
      Info facts;
      size_t pos = 5;
      while (pos < line.size()) {
        size_t sp = line.find(' ', pos);
        std::string kv = line.substr(pos, sp == std::string::npos ? std::string::npos : sp - pos);
        size_t eq = kv.find('=');
        if (eq != std::string::npos) facts[kv.substr(0, eq)] = kv.substr(eq + 1);
        if (sp == std::string::npos) break;
        pos = sp + 1;
      }
      std::lock_guard l(m_);
      for (auto& [k, v] : facts) info_[k] = v;
      continue;
    }
    if (line.rfind("READY", 0) == 0) {
      std::lock_guard l(m_);
      ready_ = true;
      can_stop_ = line.find(" stop") != std::string::npos;
      // READY <ctx> [stop]
      size_t sp = line.find(' ');
      if (sp != std::string::npos) {
        size_t sp2 = line.find(' ', sp + 1);
        try {
          ctx_ = std::stoll(line.substr(sp + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp - 1));
        } catch (...) {
          ctx_ = 0;
        }
      }
      cv_.notify_all();
      continue;
    }
    if (line.rfind("PT ", 0) == 0) {
      size_t sp = line.find(' ', 3);
      try {
        long long n = std::stoll(line.substr(3, sp == std::string::npos ? std::string::npos : sp - 3));
        std::lock_guard l(m_);
        if (current_) {
          current_->reply.prompt = n;
          current_->reply.think = line.find("think=1") != std::string::npos;
        }
      } catch (...) {
      }
      continue;
    }
    if (line.rfind("DONE ", 0) == 0) {
      std::lock_guard l(m_);
      if (current_) {
        if (!current_->detached) {
          parse_done(line.substr(5), current_->reply);
          if (current_->reply.finish.empty()) current_->reply.finish = "stop";
          // Паритет api/openai.py: вызов, срезанный капом/смертью (TCD не
          // приехал), в итоговом списке не вызов — отбрасываем хвост; факт
          // обрыва едет клиенту нотой (не тишина).
          if (!current_->reply.tools.empty() && !current_->reply.tools.back().closed)
            current_->reply.call_truncated = true;
          while (!current_->reply.tools.empty() && !current_->reply.tools.back().closed)
            current_->reply.tools.pop_back();
        }
        finish_task(*current_);
        current_ = nullptr;
      }
      continue;
    }
    if (line.rfind("ERR", 0) == 0) {
      std::string payload = line.size() > 4 ? line.substr(4) : std::string();
      std::string kind = payload.substr(0, payload.find(' '));
      std::lock_guard l(m_);
      if (current_) {
        if (!current_->detached) {
          current_->reply.err = payload;
          current_->reply.err_kind = kind;
        }
        finish_task(*current_);
        current_ = nullptr;
      } else {
        // ERR вне запроса: движок звал о чём-то сам — в журнал и ждём.
        logf("fpipe: ERR вне запроса: %s", payload.c_str());
      }
      continue;
    }
    // Строки протокола, которые драйвер знает и не разбирает, — список
    // оракула (serve/engine/process_lines.py PROTOCOL_LINES: первые слова
    // строк, что сервер читает или сознательно игнорирует). Проверка стоит
    // ПОСЛЕ разбираемых глаголов: в списке есть и PT, и P — они выше уже
    // разобраны. «auto flags: …» и «VIDEO off …» читались как неизвестные —
    // строка в журнале на каждой загрузке.
    if (known_ignored(line)) continue;
    // Неизвестная строка — журнал (питоновский слой делает так же).
    logf("fpipe: неизвестная строка движка: %s", line.c_str());
  }
  } catch (const std::exception& e) {
    pump_protocol_death(death, std::string("исключение насоса: ") + e.what());
  } catch (...) {
    pump_protocol_death(death, "исключение насоса (не std::exception)");
  }
  // EOF/смерть диалога: без протокольной причины — хвост журнала ребёнка;
  // эпилог общий с писателем (причина — первым записавшим). Гонка stdout-EOF
  // против stderr-ридера: строка ошибки могла ещё не доехать до кольца —
  // короткая грация на дозапись (до ~1 с), иначе причина смерти теряется
  // (пустое «умер до READY: » на загруженной машине).
  std::string tail = child_ ? child_->log_tail() : std::string();
  for (int grace = 0; death.empty() && tail.empty() && grace < 10; ++grace) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    tail = child_ ? child_->log_tail() : std::string();
    if (const char* dbg = std::getenv("LH_RING_DEBUG")) {
      std::ofstream df(dbg, std::ios::app);
      df << "GRACE " << grace << ": [" << tail << "]\n";
    }
  }
  die(!death.empty() ? death : tail);
}

void Engine::writer_loop() {
  const int gen = generation_.load();
  const bool trace = std::getenv("LH_FPIPE_TRACE") != nullptr;
  try {
  for (;;) {
    std::shared_ptr<Task> t;   // доля shared_ptr: задача переживёт отсоединённого ждущего
    {
      std::unique_lock l(m_);
      cv_.wait(l, [&] {
        return generation_.load() != gen || dead_ || !queue_.empty();
      });
      if (generation_.load() != gen || dead_) return;
      t = queue_.front();
      queue_.pop_front();
      current_ = t;
    }
    std::string werr;
    if (trace) {
      // Первая строка тела запроса (голова GENT/MSG + kwargs; сырое тело не
      // логируем — в нём разговор).
      const size_t eol = t->body.find('\n');
      logf("fpipe: >> %s", t->body.substr(0, eol == std::string::npos ? 100
                                                                      : std::min(eol, (size_t) 100))
                                     .c_str());
    }
    if (!write_all(t->body, werr)) {
      std::lock_guard l(m_);
      if (t->reply.err.empty()) {
        t->reply.err = werr;
        t->reply.err_kind = "write_failed";
      }
      finish_task(*t);
      current_ = nullptr;
    }
    // Ждать исхода запроса писателю не нужно: насос завершит задачу уведомлением;
    // писатель берёт следующий, когда current_ освободился (строго один активный).
    {
      std::unique_lock l(m_);
      cv_.wait(l, [&] { return generation_.load() != gen || current_ != t || t->done; });
    }
  }
  } catch (const std::exception& e) {
    const std::string what = std::string("исключение писателя: ") + e.what();
    logf("fpipe: %s", what.c_str());
    die(what);
  } catch (...) {
    logf("fpipe: исключение писателя (не std::exception)");
    die("исключение писателя (не std::exception)");
  }
}

// Общий хвост generate/generate_msg: тело строки уже собрано (GENT-текст или
// MSG-JSON), дальше — очередь, ожидание, таймаут с STOP.
bool Engine::run_task(const std::string& verb, std::string body, long long max_new,
                      const std::vector<std::pair<std::string, std::string>>& kwargs,
                      const std::function<bool(const std::string&)>& on_delta,
                      const std::function<bool(const std::string&)>& on_reason,
                      const std::function<bool(size_t, const ToolCall&, bool,
                                               std::string_view)>& on_tool,
                      int timeout_ms, Reply& out, std::string& err,
                      const Alive& alive) {
  constexpr auto kProbeSlice = std::chrono::milliseconds(500); // как срез пути llama-server
  // Задача — в куче под shared_ptr (находка 25.12: стековый Task по таймауту
  // умирал раньше насоса и писателя, державших его указатели): доли держат
  // очередь, current_ и местные копии потоков — объект жив, пока он нужен.
  auto t = std::make_shared<Task>();
  t->on_delta = on_delta;
  t->on_reason = on_reason;
  t->on_tool = on_tool;
  t->timeout_ms = timeout_ms;
  std::string head = verb + " " + std::to_string(max_new);
  for (const auto& [k, v] : kwargs) head += " " + k + "=" + v;
  head += " " + std::to_string(body.size()) + "\n";
  t->body = head + body;
  out = Reply();
  {
    std::lock_guard l(m_);
    if (!ready_ || dead_) {
      err = dead_ ? "движок не готов (умер): " + dead_err_ : "движок не готов (нет READY)";
      out.err = err;
      out.err_kind = dead_ ? "engine_died" : "not_ready";
      return false;
    }
    queue_.push_back(t);
    cv_.notify_all(); // разбудить писателя
  }
  auto deadline = timeout_ms > 0
                      ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                      : std::chrono::steady_clock::time_point::max();
  // С пробой клиента ожидание идёт срезами: в паузах сокет опрашивается.
  // Потолок ответа стал остатком контекста — генерация живёт минутами, и
  // не-стрим молчит до её конца: без пробы клиент, ушедший по своему таймауту,
  // оставлял движок думать в пустоту, а очередь той же модели — ждать.
  bool gone = false;      // проба сообщила: клиент ушёл
  const bool ok = [&] {
    std::unique_lock l(m_);
    for (;;) {
      if (t->done) return true;
      if (!alive) {        // как прежде: до исхода или до потолка времени
        if (timeout_ms <= 0) {
          cv_.wait(l, [&] { return t->done; });
          return true;
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        cv_.wait_for(l, deadline - now, [&] { return t->done; });
        continue;
      }
      auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      const auto until = std::min(deadline, now + kProbeSlice);
      cv_.wait_until(l, until, [&] { return t->done; });
      if (t->done) return true;
      l.unlock();          // проба — обращение к сокету: вне замка
      const bool live = alive();
      l.lock();
      if (!live) {
        gone = true;
        return false;
      }
    }
  }();
  if (!ok) {
    bool abandoned = false;
    bool need_stop = false;
    {
      std::lock_guard l(m_);
      if (!t->done) {
        abandoned = true;
        t->abandoned = true;
        t->detached = true;
        t->reply.finish = "cancel";
        if (gone) {
          t->reply.err = "клиент оборвал соединение";
          t->reply.err_kind = "client_gone";
        } else {
          t->reply.err = "запрос не уложился в " + std::to_string(timeout_ms) + " мс";
          t->reply.err_kind = "timeout";
        }
        // Задача, ещё не взятая писателем, снимается с очереди — к движку она
        // не едет вовсе, STOP не нужен (и не должен трогать чужой активный
        // запрос). Не снялась — значит уже активна: STOP.
        bool queued = false;
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
          if (*it == t) { queue_.erase(it); queued = true; break; }
        }
        need_stop = can_stop_ && !queued;
      }
    }
    if (need_stop) {
      std::string werr;
      write_all("STOP\n", werr);
    }
    out = std::move(t->reply);
    // Исход пришёл в тот же миг, что истёк срок (или проба увидела уход):
    // запрос выполнен — отдать его результат, а не отказ с пустым текстом.
    if (!abandoned && out.ok()) return true;
    if (!out.ok()) err = out.err;
    return false;
  }
  out = std::move(t->reply);
  if (!out.ok()) err = out.err;
  return out.ok();
}

bool Engine::generate(const std::string& text, long long max_new,
                      const std::vector<std::pair<std::string, std::string>>& kwargs,
                      const std::function<bool(const std::string&)>& on_delta,
                      int timeout_ms, Reply& out, std::string& err,
                      const Alive& alive) {
  return run_task("GENT", text, max_new, kwargs, on_delta, nullptr, {}, timeout_ms, out, err,
                  alive);
}

bool Engine::generate(const std::string& text, long long max_new,
                      const std::vector<std::pair<std::string, std::string>>& kwargs,
                      const std::function<bool(const std::string&)>& on_delta,
                      const std::function<bool(const std::string&)>& on_reason,
                      int timeout_ms, Reply& out, std::string& err,
                      const Alive& alive) {
  return run_task("GENT", text, max_new, kwargs, on_delta, on_reason, {}, timeout_ms, out, err,
                  alive);
}

bool Engine::generate(const std::string& text, long long max_new,
                      const std::vector<std::pair<std::string, std::string>>& kwargs,
                      const std::function<bool(const std::string&)>& on_delta,
                      const std::function<bool(const std::string&)>& on_reason,
                      const std::function<bool(size_t, const ToolCall&, bool,
                                               std::string_view)>& on_tool,
                      int timeout_ms, Reply& out, std::string& err,
                      const Alive& alive) {
  return run_task("GENT", text, max_new, kwargs, on_delta, on_reason, on_tool, timeout_ms, out,
                  err, alive);
}

bool Engine::generate_msg(const std::string& json_body, long long max_new,
                          const std::vector<std::pair<std::string, std::string>>& kwargs,
                          const std::function<bool(const std::string&)>& on_delta,
                          const std::function<bool(const std::string&)>& on_reason,
                          int timeout_ms, Reply& out, std::string& err,
                          const Alive& alive) {
  return run_task("MSG", json_body, max_new, kwargs, on_delta, on_reason, {}, timeout_ms, out,
                  err, alive);
}

bool Engine::generate_msg(const std::string& json_body, long long max_new,
                          const std::vector<std::pair<std::string, std::string>>& kwargs,
                          const std::function<bool(const std::string&)>& on_delta,
                          const std::function<bool(const std::string&)>& on_reason,
                          const std::function<bool(size_t, const ToolCall&, bool,
                                                   std::string_view)>& on_tool,
                          int timeout_ms, Reply& out, std::string& err,
                          const Alive& alive) {
  return run_task("MSG", json_body, max_new, kwargs, on_delta, on_reason, on_tool, timeout_ms,
                  out, err, alive);
}


} // namespace lh::fpipe
