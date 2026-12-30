#include "proxy.h"
#include "i18n.h"

#include "config.h"
#include "checkpoint.h"
#include "metrics.h"
#include "chat_kwargs.h"
#include "pipe_cap.h"
#include "pipe_sampling.h"
#include "pipe_stop.h"
#include "pipe_logit_bias.h"
#include "pipe_markup.h"
#include "family.h"
#include "family_pipes.h"
#include "family_runtime.h"
#include "supervisor.h"
#include "tokens.h"
#include "util.h"

#include <future>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <strings.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <set>
#include <vector>

using lh::i18n::tr;

namespace lh::proxy {

namespace {

// Доверенный ли источник для CORS-эха: localhost/127.0.0.1 (локальные
// дев-серверы, file:// со своим Origin «null» не относится) плюс явный
// список cors_origins из config.json. Произвольный сайт в браузере не
// должен ни читать ответы локального API, ни — при выключенной
// авторизации — молча гонять локальную модель.
bool trusted_origin(const std::string& origin, const std::vector<std::string>& extra) {
  for (const std::string& o : extra)
    if (strcasecmp(o.c_str(), origin.c_str()) == 0) return true;
  static const char* schemes[] = {"http://", "https://"};
  for (const char* sch : schemes) {
    size_t n = std::strlen(sch);
    if (origin.size() <= n || strncasecmp(origin.c_str(), sch, n) != 0) continue;
    std::string rest = origin.substr(n);
    size_t cut = rest.find_first_of("/?#");
    if (cut != std::string::npos) rest = rest.substr(0, cut);
    std::string host;
    if (!rest.empty() && rest[0] == '[') {
      // IPv6-литерал: «[::1]:8080» и голый «[::1]» — хост до закрывающей
      // скобки (rfind(':') тут резал по последнему :: в адресе).
      size_t rb = rest.find(']');
      if (rb == std::string::npos) return false;
      host = rest.substr(0, rb + 1);
    } else {
      std::transform(rest.begin(), rest.end(), rest.begin(),
                     [](unsigned char c) { return (char)std::tolower(c); });
      size_t port = rest.rfind(':');
      host = port == std::string::npos ? rest : rest.substr(0, port);
    }
    if (host == "localhost" || host == "127.0.0.1" || host == "[::1]") return true;
  }
  return false;
}

// Очередь кусков от upstream-потока в chunked-провайдер ответа.
// С верхней границей: медленный клиент не раздувает память — upstream
// встаёт в backpressure (а при обрыве клиента просыпается по close()).
struct Chan {
  static constexpr size_t CAP = 8u << 20; // 8 МиБ буфера
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::string> q;
  size_t buffered = 0;
  bool closed = false;

  bool push(std::string s) {
    std::unique_lock l(m);
    cv.wait(l, [&] { return closed || buffered < CAP; });
    if (closed) return false;
    buffered += s.size();
    q.push_back(std::move(s));
    cv.notify_one();
    return true;
  }
  void close() {
    { std::lock_guard l(m); closed = true; }
    cv.notify_all();
  }
  bool pop(std::string& out) {
    std::unique_lock l(m);
    cv.wait(l, [&] { return closed || !q.empty(); });
    if (q.empty()) return false;
    out = std::move(q.front());
    q.pop_front();
    buffered -= out.size();
    cv.notify_all(); // освободили место — ждущий push проснётся
    return true;
  }

  // Исходы таймированного pop: данные / тишина (канал жив, upstream молчит) /
  // закрыт (upstream закончил). Тишина — окно для пробы клиента: до первого
  // куска (префилл) и между кусками обрыв иначе не виден.
  enum class Pop { data, timeout, closed };
  Pop pop_for(std::string& out, std::chrono::milliseconds slice) {
    std::unique_lock l(m);
    if (!cv.wait_for(l, slice, [&] { return closed || !q.empty(); }))
      return Pop::timeout;
    if (q.empty()) return Pop::closed;
    out = std::move(q.front());
    q.pop_front();
    buffered -= out.size();
    cv.notify_all();
    return Pop::data;
  }
};

struct Upstream {
  std::mutex m;
  std::condition_variable cv;
  bool headers_done = false;
  bool failed = false;
  std::string fail_why;   // весь текст 502 («… недоступен: …») — называет бэкенд
  int status = 200;
  std::string ctype;
  // Нота бэкенда — известна ему к моменту заголовков (пайповый движок видит
  // обрыв вызова только по готовом ответе); stream_reply отдаёт её как ноту
  // будилки: заголовок X-Llmhost-Note и llmhost_note в JSON.
  std::string note;
};

// Стабильный конверт ошибок для внешних клиентов: {"error":{message,type,code}}.
// Тип — словарь OpenAI (invalid_request_error / authentication_error / api_error),
// код всегда равен HTTP-статусу. Этот формат — часть контракта llmhost.
void json_error(httplib::Response& res, int status, const std::string& msg) {
  const char* type = status == 401 ? "authentication_error"
                   : status < 500 ? "invalid_request_error"
                                  : "api_error";
  nlohmann::json j = {{"error", {{"message", msg}, {"type", type}, {"code", status}}}};
  res.status = status;
  res.set_content(j.dump(), "application/json");
}

// Тело ошибки upstream пересобирается в тот же стабильный конверт. Роутер
// (llama.cpp) относит json-ошибки разбора запроса к server_error(500) — для
// клиента это ошибка его запроса: такие переводим в 400. Всё остальное
// передаём как есть, только выравниваем форму; смыслы (501 not_supported и
// т.п.) не выдумываем.
void json_error_upstream(httplib::Response& res, int status, const std::string& body) {
  std::string msg, utype;
  try {
    auto j = nlohmann::json::parse(body);
    if (j.is_object() && j.contains("error")) {
      auto& e = j["error"];
      if (e.is_object()) {
        if (e.contains("message") && e["message"].is_string()) msg = e["message"];
        if (e.contains("type") && e["type"].is_string()) utype = e["type"];
      } else if (e.is_string()) {
        msg = e.get<std::string>();
      }
    }
  } catch (...) {}
  int code = status;
  if (status >= 500) {
    // Разбор/типы тела запроса — на совести клиента, что бы ни писал роутер.
    if (msg.rfind("[json.exception.parse_error", 0) == 0 ||
        msg.rfind("[json.exception.type_error", 0) == 0 ||
        msg.rfind("[json.exception.out_of_range", 0) == 0 ||
        msg.rfind("Failed to parse", 0) == 0)
      code = 400;
  }
  if (msg.empty()) msg = "upstream ответил " + std::to_string(status);
  // llama-server в parallel-режиме (-np N) делит общий контекст на слоты:
  // на запрос доступно c/N, и честный 400 за длинный промпт клиенты читают
  // как «модель урезали» (заморозка beta 12, наблюдение 3.2: будилка ни при
  // чём — слот всегда имел c/N). Код и текст движка не меняем, объяснение
  // подмешиваем.
  if (msg.find("exceeds the available context size") != std::string::npos)
    msg += " — это контекст одного параллельного слота: llama-server делит "
           "общий контекст (-c) на число слотов (-np); уменьшите промпт, "
           "число параллельных слотов (-np) или увеличьте общий контекст (-c)";
  const char* type;
  if (code < 500 && (utype == "invalid_request_error" || utype == "not_found_error" ||
                     utype == "authentication_error" || utype == "permission_error" ||
                     utype == "rate_limit_error"))
    type = utype.c_str();
  else
    type = code == 401 ? "authentication_error"
         : code == 404 ? "not_found_error"
         : code < 500  ? "invalid_request_error"
                       : "api_error";
  nlohmann::json j = {{"error", {{"message", msg}, {"type", type}, {"code", code}}}};
  res.status = code;
  res.set_content(j.dump(), "application/json");
}

// Валидация обязательных полей OpenAI-запроса — ДО подсказки модели и будилки:
// кривое тело не должно будить резидентов и висеть в ожидании upstream
// (пустой messages: llama-server b11429 принимает соединение и молчит —
// клиент висел до read-таймаута, 600 с; e2e test_chat_bad_messages).
// Проверки по типам, не по значениям: специфику значений держит на себе
// движок. Незнакомые поля не трогаем — совместимость с клиентами шире
// нашего словаря. Пустая строка — ок, иначе текст для 400.
std::string validate_openai_request(const std::string& target, const std::string& body) {
  const bool chat = target.rfind("/v1/chat/completions", 0) == 0;
  // Не «compl»: альтернативный токен C++ (compl ≡ ~), ломает парсинг.
  const bool legacy = !chat && target.rfind("/v1/completions", 0) == 0;
  const bool emb = target.rfind("/v1/embeddings", 0) == 0;
  if (!chat && !legacy && !emb) return {}; // прочие пути — как раньше

  nlohmann::json j;
  try {
    j = nlohmann::json::parse(body);
  } catch (...) {
    return tr("тело запроса — не корректный JSON");
  }
  if (!j.is_object()) return tr("тело запроса — не JSON-объект");

  // Общие поля: проверяем тип, если поле присутствует (обязательность —
  // только у endpoint-специфичного ядра: messages/prompt/input). Явный null
  // приравнивается к отсутствию: клиенты сериализуют «не названо» и так,
  // подстановку модели делает роутер (поймано e2e test_chat_no_model).
  auto named = [&j](const char* k) { return j.contains(k) && !j[k].is_null(); };
  if (named("model") && !j["model"].is_string())
    return "\"model\" должен быть строкой";
  if (named("stream") && !j["stream"].is_boolean())
    return "\"stream\" должен быть булевым";
  if (named("user") && !j["user"].is_string())
    return "\"user\" должен быть строкой";
  for (const char* k : {"temperature", "top_p", "presence_penalty", "frequency_penalty"})
    if (named(k) && !j[k].is_number())
      return std::string("\"") + k + "\" должен быть числом";
  for (const char* k : {"max_tokens", "max_completion_tokens", "n", "seed"})
    if (named(k) && !j[k].is_number_integer())
      return std::string("\"") + k + "\" должен быть целым числом";

  if (chat) {
    if (!j.contains("messages") || !j["messages"].is_array())
      return "\"messages\" обязателен и должен быть массивом";
    if (j["messages"].empty())
      return "\"messages\" не может быть пустым";
    for (size_t i = 0; i < j["messages"].size(); ++i) {
      auto& m = j["messages"][i];
      if (!m.is_object())
        return "messages[" + std::to_string(i) + "] — не объект";
      if (!m.contains("role") || !m["role"].is_string() ||
          m["role"].get<std::string>().empty())
        return "messages[" + std::to_string(i) +
               "]: \"role\" обязателен и должен быть непустой строкой";
      // content может отсутствовать (assistant с tool_calls), быть строкой,
      // массивом частей или null — остальное не осмысленно.
      if (m.contains("content") && !m["content"].is_string() &&
          !m["content"].is_array() && !m["content"].is_null())
        return "messages[" + std::to_string(i) +
               "]: \"content\" должен быть строкой, массивом частей или null";
    }
    return {};
  }
  if (legacy) {
    if (!j.contains("prompt")) return "\"prompt\" обязателен";
    auto& p = j["prompt"];
    if (p.is_string() || p.is_number_integer()) return {};
    if (p.is_array()) {
      for (auto& x : p)
        if (!x.is_string() && !x.is_number_integer())
          return tr("элементы \"prompt\" — строки или целые токен-идентификаторы");
      return {};
    }
    return "\"prompt\" должен быть строкой или массивом строк/токенов";
  }
  // embeddings
  if (!j.contains("input")) return "\"input\" обязателен";
  auto& in = j["input"];
  if (in.is_string()) return {};
  if (in.is_array()) {
    for (auto& x : in)
      if (!x.is_string() && !(x.is_array()))
        return tr("элементы \"input\" — строки или массивы токенов");
    return {};
  }
  return "\"input\" должен быть строкой или массивом";
}

// ---- стадии handle(): auth → harness-интерсепты → резолв+будилка → форвард --

// Запрос к пайповому движку (бэкенд общего форварда): собран из тела
// OpenAI-запроса до старта форварда (pipe_request_prepare).
struct PipeRequest {
  std::shared_ptr<fpipe::Engine> eng; // доля владения драйвером: объект жив, пока жив воркер
  bool chat = false;                  // chat → MSG-JSON; иначе completions → GENT-текст
  bool stream = false;
  bool include_usage = false;         // stream_options.include_usage
  std::string gent_text;
  nlohmann::json msg_body;
  long long max_new = 0;              // потолок ответа — pipe_cap.h
  std::vector<std::pair<std::string, std::string>> kwargs; // хвост сэмплинга строки запроса
  std::vector<std::string> stops;     // stop-строки запроса (pipe_stop.h)
  nlohmann::json logit_bias;          // поле запроса (проверка при живом движке — pipe_logit_bias.h)
  std::set<std::string> offered_tools; // имена инструментов запроса, как их читает движок
  std::vector<std::string> offered_tool_list; // те же в порядке запроса (для поправки оракула)
  std::string cmpl_id;                // идентификатор ответа OpenAI
  long long created = 0;
};
// Контекст одного запроса для метрик и форензики.
struct Rq {
  std::string model;
  std::atomic<uint64_t> bytes{0};
  metrics::UsageSniffer sniff;
  // Descriptor-семья: ретрай решает семейный upstream (не upstream_for чата),
  // перезагрузка — конвейер семьи по пути пака.
  bool family = false;
  family::FamilyDesc family_desc;
  std::string family_path;
  // Пайповый движок семьи — бэкенд общего форварда (непустой — форвард ведёт
  // pipe_forward_worker); собран в resolve_and_wake до старта форварда.
  std::shared_ptr<PipeRequest> pipe;
};
using Done = std::function<void(const char*, int)>;

// Метрики: одно время старта, один done() на каждый исход handle. Счётчик
// байт — по байтам, ПРИНЯТЫМ от upstream (при обрыве клиента чуть больше
// отданного — для наблюдаемости несущественно).
Done make_done(const char* endpoint, std::shared_ptr<Rq> rq) {
  const auto t0 = std::chrono::steady_clock::now();
  return [rq, endpoint, t0](const char* kind, int status) {
    metrics::Outcome o;
    o.endpoint = endpoint;
    o.kind = kind;
    o.status = status;
    o.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    o.bytes = rq->bytes.load();
    o.usage = rq->sniff.finish();
    metrics::observe(rq->model, o);
  };
}

// Auth на /v1: общий ключ openai_auth, ЛИБО именованные токены из БД
// (lhctl tokens). БД с активными токенами тоже форсирует проверку —
// раз ключи созданы, анонимный доступ закрывается.
// true — пускаем; false — ответ уже записан (401/503) и done вызван.
bool check_auth(const httplib::Request& req, httplib::Response& res, const Done& done) {
  bool auth_required = config::current().openai_auth || lh::tokens::count() > 0;
  if (!auth_required) return true;
  // Значение после "Bearer " — общий ключ или один из именованных токенов.
  std::string auth = req.get_header_value("Authorization");
  std::string presented =
      auth.rfind("Bearer ", 0) == 0 ? auth.substr(7) : std::string();
  if (!presented.empty() && lh::tokens::verify(presented))
    return true; // именованный токен принят (last_used обновлён)
  // Fail-closed: токен не создался — API закрыт, а не «пускаем всех».
  switch (config::check_bearer(auth)) {
    case config::BearerVerdict::Ok:
      return true;
    case config::BearerVerdict::Wrong:
      done("auth", 401);
      json_error(res, 401, tr("нужен Bearer-токен (lhctl tokens — как выдать)"));
      return false;
    case config::BearerVerdict::NoToken:
      done("auth", 503);
      json_error(res, 503,
                 "Bearer-токен не создался — API закрыт (подробности в журнале)");
      return false;
  }
  return true;
}

// harness: единого upstream нет — список моделей и health отвечает сам
// прокси (список — из карты реестра, health — из живого слота или «демон
// здоров»). Вызывается ПОСЛЕ auth: авторизация обязательна для всего /v1.
// true — ответ уже записан; false — ехать в upstream (живой /health
// пробрасывается ребёнку — честный статус его слота).
bool handle_harness_get(const httplib::Request& req, httplib::Response& res,
                        const Done& done) {
  if (req.method != "GET") return false;
  if (req.target.rfind("/v1/models", 0) == 0) {
    nlohmann::json j = {{"object", "list"}, {"data", nlohmann::json::array()}};
    // Descriptor-семьи здесь же: chat_models() выдаёт паки реестра с
    // префиксом семьи (b-...) и состоянием из семейного слота. Прежний
    // второй цикл по scan_models выдавал их повторно (20 записей вместо 16,
    // замер 26.12); остаётся только пометка kind семьи по префиксу.
    for (auto& m : sup::chat_models()) {
      nlohmann::json e = {{"id", m.id},
                          {"object", "model"},
                          {"created", 0},
                          {"owned_by", "llmhost"},
                          {"state", m.state}};
      for (auto& fd : family::all())
        if (fd.impl == family::Impl::Descriptor && !fd.id_prefix.empty() &&
            m.id.rfind(fd.id_prefix, 0) == 0) {
          e["kind"] = fd.id;
          break;
        }
      j["data"].push_back(std::move(e));
    }
    // Художники — с префиксом «img-»: клиент фильтрует image-модели
    // («id.starts_with("img-")»), не путая их с чат-моделями. Префикс —
    // только на выдаче: внутрь контура (селектор/load/remove) снимается
    // image_canonical_id.
    const nlohmann::json img_st = sup::image_status_json();
    for (const auto& m : img_st["models"])
      j["data"].push_back({{"id", "img-" + m.value("id", "")},
                           {"object", "model"},
                           {"created", 0},
                           {"owned_by", "llmhost"},
                           {"state", "image"},
                           {"kind", "image"}});
    done("ok", 200);
    res.set_content(j.dump(), "application/json");
    return true;
  }
  if (req.target.rfind("/health", 0) == 0) {
    int p = 0;
    std::string k;
    if (!sup::upstream_for({}, p, k)) {
      // Ни один ребёнок не жив — прокси здоров, моделей в памяти нет.
      done("ok", 200);
      res.set_content(nlohmann::json{{"status", "ok"}}.dump(), "application/json");
      return true;
    }
    // Есть живой слот — пробросим его health (честный статус ребёнка).
  }
  return false;
}

// Резолв модели: валидация тела, подсказка «model» (роутер), занятость и
// будилка. true — можно ехать в upstream; false — ответ уже записан.
// body может быть переписан (route_request/inject_system). busy_model
// создаётся ДО чтения порта: проба KV останавливает ребёнка только когда
// модель не занята; пометь занятость после upstream_for — проба успевает
// снять процесс, и запрос уходит в мёртвый порт.
// Пайповый путь descriptor-семьи (basalt-pipes, D3): completions — GENT
// движку через family_pipes; chat/embeddings — честный 501 (рендер приходит
// в движок с F2). Возврат false — ответ собран в res, форвард не нужен.
// F3 (путь А): разделение think-блока в RT-тексте движка.  Движок (с
// kwarg'ами think_temp/think_close_seq или просто с reasoning-инструкциями
// шаблона) несёт размышление в тексте ответа; демоновский сплиттер режет его
// в reasoning_content, не теряя дельты на границах тегов (хвост буферизуется).
struct ThinkSplit {
  bool in_think = false, decided = false, done_think = false;
  std::string tail;
  std::string::size_type scan(const std::string & s, std::string::size_type from,
                              const std::string & tag) {
    return s.find(tag, from);
  }
  // на входе — дельта; на выходе — (reasoning_delta, content_delta)
  std::pair<std::string, std::string> feed(std::string d) {
    std::string reasoning, content;
    if (done_think) return {std::string(), d};
    tail += d;
    if (!decided) {
      // решение: ответ начинается с <think> (допускаем пробелы до тега)?
      auto t = tail;
      auto first_nonspace = t.find_first_not_of(" \t\r\n");
      if (first_nonspace == std::string::npos) return {{}, {}};   // ждём ещё
      if (t.compare(first_nonspace, 7, "<think>") != 0) {
        decided = true;
        content += t;   // не думание — весь буфер в content
        tail.clear();
        return {std::string(), content};
      }
      decided = true;
      in_think = true;
      tail.erase(0, first_nonspace + 7);   // тег долой
    }
    if (in_think) {
      const auto close = scan(tail, 0, "</think>");
      if (close == std::string::npos) {
        // отдаём всё, кроме возможного хвоста незавершённого тега
        const size_t keep = 8 < tail.size() ? 8 : tail.size();
        reasoning = tail.substr(0, tail.size() - keep);
        tail.erase(0, tail.size() - keep);
        return {reasoning, std::string()};
      }
      reasoning = tail.substr(0, close);
      tail.erase(0, close + 8);
      in_think = false;
      done_think = true;
      content += tail;   // хвост (обычно пуст или перевод строки) — в content
      tail.clear();
      return {reasoning, content};
    }
    content += tail;
    tail.clear();
    return {std::string(), content};
  }
};
// Имена инструментов запроса — как их читает движок (обёртка function или
// плоский инструмент). Не массив — пусто: такую форму движок откажет сам.
static std::set<std::string> offered_tool_names(const nlohmann::json& j) {
  std::set<std::string> out;
  if (!j.contains("tools") || !j["tools"].is_array()) return out;
  for (const auto& t : j["tools"]) {
    const nlohmann::json* fn =
        t.is_object() && t.contains("type") && t["type"] == "function" &&
                t.contains("function")
            ? &t["function"]
            : &t;
    if (fn->is_object() && fn->contains("name") && (*fn)["name"].is_string())
      out.insert((*fn)["name"].get<std::string>());
  }
  return out;
}
// Текст отказа — тот же, что движок печатает в ERR tool_call (род отказа с
// текста снимается ниже, у обоих путей).
static std::string unoffered_call_text(const std::string& name) {
  return "the model named a tool the request does not offer: " + name;
}
// Род отказа tool_call так, как его хранит насос: первое слово текста кадра
// до пробела, двоеточие входит (у «msg render: …» словом без двоеточия
// оказывается «msg» — поэтому та проверка пишется без знака, а эта с ним).
static constexpr const char* kToolCallErrKind = "tool_call:";
// ---- Пайповый бэкенд общего форварда (basalt-pipes, D3+слои 10/11) ----
// Движок семьи, говорящий по пайп-протоколу, стоит в общем пути там же, где
// llama-server: Pass → pipe_forward_worker → Chan/Upstream → stream_reply.
// Отдача клиенту, пробы сокета, сроки, конверт ошибок, ноты и метрики — общие
// (stream_reply); здесь только два дела, которых нет у HTTP-ребёнка: разобрать
// тело OpenAI-запроса в строку движка и собрать из кадров движка байты ответа
// OpenAI. Потолок ответа и причина завершения — pipe_cap.h (правило оракула).

// Ответ OpenAI из кадров движка — порт serve/api/openai.py (openai_collect
// собирает не-стрим, openai_chunks режет те же данные на SSE-куски). Один
// экземпляр на запрос.
struct PipeOpenAI {
  bool chat = false;
  std::string id, model;
  long long created = 0;

  static std::string sse(const nlohmann::json& j) {
    return "data: " + j.dump() + "\n\n";
  }
  static std::string error(const std::string& message) {
    return sse(nlohmann::json({{"error", {{"message", message}}}}));
  }
  // usage — паритет api/openai.py:152–157: токены промпта из кэша разговора
  // (8-е число DONE движка, не больше промпта) и токены размышления (счётчик
  // драйвера по кадрам RTT). Прежде подробностей не было: клиенты агентов
  // показывали reasoning tokens = 0.
  static nlohmann::json usage_of(const fpipe::Reply& r) {
    return {{"prompt_tokens", r.prompt},
            {"completion_tokens", r.produced},
            {"total_tokens", r.prompt + r.produced},
            {"prompt_tokens_details",
             {{"cached_tokens", std::min<long long>(r.reused, r.prompt)}}},
            {"completion_tokens_details", {{"reasoning_tokens", r.thinking}}}};
  }
  // finish_reason — слово DONE движка (pipe_cap.h): «tool_calls» при целых
  // вызовах, кончившихся сами; «length» — потолок или место в контексте.
  // Прежде выводился сравнением с потолком запроса: ответ, срезанный движком
  // по месту (clip=1), читался «stop».
  static const char* finish_of(const fpipe::Reply& r) {
    return pipe_cap::finish_reason(r.finish, !r.tools.empty());
  }

  // Не-стрим: chat.completion / text_completion — одно тело.
  nlohmann::json whole(const fpipe::Reply& r) const {
    if (!chat)
      return {{"id", id},
              {"object", "text_completion"},
              {"created", created},
              {"model", model},
              {"choices",
               nlohmann::json::array({
                   {{"index", 0}, {"text", r.text}, {"logprobs", nullptr},
                    {"finish_reason", finish_of(r)}}})},
              {"usage", usage_of(r)}};
    // F3: размышление — RTT-дельты движка (промпт открыл <think>), content —
    // остальное; старый сплиттер по тексту — fallback для движков без RTT
    std::string think = r.reasoning, body = r.text;
    if (think.empty() && !body.empty()) {
      ThinkSplit ts;
      auto [t2, b2] = ts.feed(r.text);
      think = t2;
      body = b2;
    }
    nlohmann::json message = {{"role", "assistant"}, {"content", body}};
    if (!think.empty()) message["reasoning_content"] = think;
    if (!r.tools.empty()) {
      // T3: вызовы движка — message.tool_calls (arguments строкой, как у
      // OpenAI); content уже несёт только текст вне вызовов (движок сам
      // маршрутизирует).
      nlohmann::json calls = nlohmann::json::array();
      for (const auto& c : r.tools)
        calls.push_back({{"id", c.id},
                         {"type", "function"},
                         {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
      message["tool_calls"] = calls;
    }
    return {{"id", id},
            {"object", "chat.completion"},
            {"created", created},
            {"model", model},
            {"choices",
             nlohmann::json::array({
                 {{"index", 0},
                  {"message", message},
                  {"logprobs", nullptr},
                  {"finish_reason", finish_of(r)}}})},
            {"usage", usage_of(r)}};
  }

  // SSE. Паритет api/openai.py: первый чанк несёт role (клиенты ждут его).
  std::string role() const {
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices",
                                nlohmann::json::array({
                                    {{"index", 0},
                                     {"delta", {{"role", "assistant"}, {"content", ""}}},
                                     {"logprobs", nullptr},
                                     {"finish_reason", nullptr}}})}}));
  }
  // Дельта текста; reasoning — канал размышления (RTT). Legacy-completions
  // несут «text».
  std::string delta(const std::string& t, bool reasoning) const {
    if (!chat)
      return sse(nlohmann::json({{"id", id},
                                 {"object", "text_completion"},
                                 {"created", created},
                                 {"model", model},
                                 {"choices",
                                  nlohmann::json::array({
                                      {{"index", 0}, {"text", t}, {"logprobs", nullptr},
                                       {"finish_reason", nullptr}}})}}));
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices",
                                nlohmann::json::array({
                                    {{"index", 0},
                                     {"delta", nlohmann::json(
                                           {{reasoning ? "reasoning_content" : "content", t}})},
                                     {"logprobs", nullptr},
                                     {"finish_reason", nullptr}}})}}));
  }
  // T3: события вызова — delta.tool_calls (паритет api/openai.py:129–144):
  // TCS — кусок с index/id/type/function.name, TCA — кусок arguments.
  std::string tool_delta(size_t index, const fpipe::ToolCall& call, bool start,
                         const std::string& piece) const {
    const nlohmann::json tc =
        start ? nlohmann::json({{"index", index},
                                {"id", call.id},
                                {"type", "function"},
                                {"function", {{"name", call.name}, {"arguments", ""}}}})
              : nlohmann::json({{"index", index},
                                {"function", {{"arguments", piece}}}});
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices",
                                nlohmann::json::array({
                                    {{"index", 0},
                                     {"delta", {{"tool_calls", nlohmann::json::array({tc})}}},
                                     {"logprobs", nullptr},
                                     {"finish_reason", nullptr}}})}}));
  }
  // Терминальный кусок с finish_reason (пустая delta у чата, пустой text у
  // completions); с usage на куске — без include_usage (наш монитор читает
  // его оттуда), usage-only кусок — с ним.
  std::string finish(const char* reason) const {
    if (!chat)
      return sse(nlohmann::json({{"id", id},
                                 {"object", "text_completion"},
                                 {"created", created},
                                 {"model", model},
                                 {"choices",
                                  nlohmann::json::array({
                                      {{"index", 0}, {"text", ""}, {"logprobs", nullptr},
                                       {"finish_reason", reason}}})}}));
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices",
                                nlohmann::json::array({
                                    {{"index", 0},
                                     {"delta", nlohmann::json::object()},
                                     {"logprobs", nullptr},
                                     {"finish_reason", reason}}})}}));
  }
  std::string finish_with_usage(const char* reason, const fpipe::Reply& r) const {
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices",
                                nlohmann::json::array({
                                    {{"index", 0},
                                     {"delta", nlohmann::json::object()},
                                     {"logprobs", nullptr},
                                     {"finish_reason", reason},
                                     {"usage", usage_of(r)}}})}}));
  }
  std::string usage_only(const fpipe::Reply& r) const {
    return sse(nlohmann::json({{"id", id},
                               {"object", "chat.completion.chunk"},
                               {"created", created},
                               {"model", model},
                               {"choices", nlohmann::json::array()},
                               {"usage", usage_of(r)}}));
  }
};

// Проверка параметров запроса семьи ДО загрузки движка: сэмплинг, n и
// stream_options — правила, которым движок не нужен (serve/config.py
// checked_sampling, api/openai.py checked_n и checked_stream_options). Так
// неверный запрос не поднимает резидента — обещание API («некорректный запрос
// не вызывает загрузки моделей»): прежде проверка шла после конвейера семьи,
// и запрос с n = 2 грузил пак (7,1 с на стенде) и только затем получал 400.
// Потолок ответа проверяется после загрузки — правилу нужен контекст движка.
// Отказ — false и текст в err (клиенту 400).
bool pipe_request_precheck(const std::string& body, std::string& err) {
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(body.empty() ? "{}" : body);
  } catch (...) {
    err = tr("тело запроса — не корректный JSON");
    return false;
  }
  if (!j.is_object()) {
    err = tr("тело запроса — не JSON-объект");
    return false;
  }
  if (!pipe_sampling::checked(j, err) || !pipe_sampling::checked_n(j, err))
    return false;
  // stop: строка или массив строк, не больше четырёх (pipe_stop.h) —
  // в порядке оракула: тело (сэмплинг, n, stream_options) раньше слоя
  // сервиса, где оракул валидирует стоп-строки.
  if (!pipe_stop::checked(j, err)) return false;
  // stream_options.include_usage: usage-only чанк в конце потока (паритет
  // api/openai.py); без него usage едет на finish-чуке. null — как отсутствие.
  if (j.contains("stream_options") && !j["stream_options"].is_null()) {
    if (!j["stream_options"].is_object()) {
      err = "stream_options: expected an object, not " + j["stream_options"].dump();
      return false;
    }
    if (j["stream_options"].contains("include_usage") &&
        !j["stream_options"]["include_usage"].is_null() &&
        !j["stream_options"]["include_usage"].is_boolean()) {
      err = "stream_options.include_usage: expected a boolean, not " +
            j["stream_options"]["include_usage"].dump();
      return false;
    }
  }
  return true;
}

// Разбор тела OpenAI-запроса в запрос движка — до старта форварда: отказ
// записывается в res (400, как валидация общего пути — до будки лишних
// движков); true — preq собран, дальше общий путь.
// Тело к движку: completions — GENT-текст; chat — MSG-JSON (рендер в движке,
// F2). Правила тела — порты оракула: сэмплинг и n (pipe_sampling.h), потолок
// ответа (pipe_cap.h: запрос без потолка и с 0 / -1 получает остаток контекста
// — движок укорачивает его до места после промпта, clip=1; прежде было 1024
// токена), настройки думания (chat_kwargs.h).
bool pipe_request_prepare(const std::string& target, const std::string& body,
                          const std::string& family_path, fpipe::Engine* eng,
                          PipeRequest& preq, httplib::Response& res,
                          const Done& done) {
  const bool chat = target.rfind("/v1/chat/completions", 0) == 0;
  const bool legacy = !chat && target.rfind("/v1/completions", 0) == 0;
  if (!legacy && !chat) {
    done("unavailable", 501);
    json_error(res, 501,
               tr("пайповый транспорт семьи обслуживает /v1/completions и "
                  "/v1/chat/completions"));
    return false;
  }
  preq.chat = chat;
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(body.empty() ? "{}" : body);
  } catch (...) {
    done("bad_request", 400);
    json_error(res, 400, tr("тело запроса — не корректный JSON"));
    return false;
  }
  preq.stream = j.contains("stream") && j["stream"].is_boolean() &&
                j["stream"].get<bool>();
  // Сэмплинг, n и stream_options — правила оракула дословно (src/pipe_sampling.h);
  // до загрузки движка та же проверка уже прошла (resolve_and_wake), здесь
  // повторяется — функция самодостаточна.
  {
    std::string serr;
    if (!pipe_request_precheck(body, serr)) {
      done("bad_request", 400);
      json_error(res, 400, serr);
      return false;
    }
  }
  // include_usage проверен выше (булево или null): usage-only чанк в конце потока
  if (j.contains("stream_options") && j["stream_options"].is_object() &&
      j["stream_options"].contains("include_usage") &&
      j["stream_options"]["include_usage"].is_boolean())
    preq.include_usage = j["stream_options"]["include_usage"].get<bool>();
  // Стоп-строки (pipe_stop.h): проверены выше — строки, не больше четырёх;
  // пустые отброшены. Режутся на отдаче демоном: GEN-строка движка стоп-строк
  // не несёт (sampling_keys оракула), оракул режет их же в слое сервиса.
  preq.stops = pipe_stop::extract(j);
  // logit_bias (pipe_logit_bias.h): проверка — при живом движке (нужен
  // размер словаря из INFO), в начале форварда.
  preq.logit_bias = j.contains("logit_bias") ? j["logit_bias"] : nlohmann::json();
  // Потолок ответа — правило оракула (pipe_cap.h): запрос без потолка (и с
  // 0 / -1) получает остаток контекста — движок укорачивает его до места после
  // промпта (clip=1). Прежде было 1024 токена. Проверяется после сэмплинга —
  // в порядке оракула: при нескольких неверных полях называется первое.
  std::string cap_err;
  if (!pipe_cap::request(j, chat, eng->ctx(), preq.max_new, cap_err)) {
    done("bad_request", 400);
    json_error(res, 400, cap_err);
    return false;
  }
  // Вызов в ответе обязан назвать инструмент запроса. Движок проверяет то же
  // (ERR tool_call); эта проверка — страховка для любой сборки движка:
  // выдуманное моделью имя клиент иначе выполнил бы как настоящий инструмент.
  preq.offered_tools = chat ? offered_tool_names(j) : std::set<std::string>();
  if (chat && j.contains("tools") && j["tools"].is_array())
    for (const auto& t : j["tools"]) {
      const nlohmann::json* fn =
          t.is_object() && t.contains("type") && t["type"] == "function" && t.contains("function")
              ? &t["function"]
              : &t;
      if (fn->is_object() && fn->contains("name") && (*fn)["name"].is_string())
        preq.offered_tool_list.push_back((*fn)["name"].get<std::string>());
    }
  // Хвост строки запроса движка — sampling_keys оракула: температура, top_p,
  // top_k, min_p, штрафы повторов (нейтральные не передаются; с включённым
  // штрафом едет окно penalty_last_n), seed; clip=1 — остаток контекста.
  preq.kwargs = pipe_sampling::keys(j);
  preq.kwargs.push_back({"clip", "1"});

  if (chat) {
    if (!j.contains("messages") || !j["messages"].is_array()) {
      done("bad_request", 400);
      json_error(res, 400,
                 tr("\"messages\" обязателен и должен быть массивом"));
      return false;
    }
    preq.msg_body["messages"] = j["messages"];
    // tools едут как отправлены (пустой массив — инструментов нет); форму
    // проверяет движок отказом с текстом оракула (ERR msg render → 400), а не
    // молчаливое отбрасывание
    if (j.contains("tools") && (!j["tools"].is_array() || !j["tools"].empty()))
      preq.msg_body["tools"] = j["tools"];
    // tool_choice едет как отправлен: применяет его движок по правилам
    // оракула («none» — в промпте нет инструментов; «required» и именованный
    // выбор — вызов в ответе). Отказ оракула — тем же путём, что отказ
    // рендера (ERR msg render → 400)
    if (j.contains("tool_choice") && !j["tool_choice"].is_null())
      preq.msg_body["tool_choice"] = j["tool_choice"];
    preq.msg_body["add_generation_prompt"] = true;
    // Настройки думания из запроса — правила оракула (openai_to_messages); отказ
    // оракула — 400 до движка
    nlohmann::json tkwargs;
    std::string kerr;
    if (!chat_kwargs::request(j, tkwargs, kerr)) {
      done("bad_request", 400);
      json_error(res, 400, kerr);
      return false;
    }
    // Настройка секции модели — как --reasoning-effort сервера оракула: действует,
    // когда запрос не назвал ни усилия, ни переключателя (Service.thinking_kwargs)
    const std::string re = sup::family_setting_for_path(family_path, "reasoning-effort");
    if (!re.empty() && !tkwargs.contains("reasoning_effort") &&
        !tkwargs.contains("enable_thinking"))
      tkwargs["reasoning_effort"] = re;
    if (!tkwargs.empty()) preq.msg_body["kwargs"] = tkwargs;
  } else if (j.contains("prompt")) {
    if (j["prompt"].is_string()) {
      preq.gent_text = j["prompt"].get<std::string>();
    } else if (j["prompt"].is_array()) {
      for (auto& x : j["prompt"]) {
        if (x.is_string()) {
          if (!preq.gent_text.empty()) preq.gent_text += '\n';
          preq.gent_text += x.get<std::string>();
        }
      }
    }
  }
  preq.cmpl_id = chat ? "chatcmpl-" + lh::random_hex(12) : "cmpl-" + lh::random_hex(12);
  preq.created = (long long)time(nullptr);
  return true;
}


bool resolve_and_wake(const httplib::Request& req, httplib::Response& res,
                      const Done& done, std::shared_ptr<Rq> rq, std::string& body,
                      std::string& model_id, int& up_port, std::string& up_key,
                      std::shared_ptr<sup::BusyModel>& busy_model,
                      std::string* note_out = nullptr) {
  body = req.body;
  {
    std::string bad = validate_openai_request(req.target, body);
    if (!bad.empty()) {
      done("bad_request", 400);
      json_error(res, 400, bad);
      return false;
    }
  }
  model_id = sup::route_request(body);
  if (model_id.empty() && !body.empty()) {
    // Роутим по полю model ЛЮБОЙ запрос (у эмбеддингов подсказки нет
    // сознательно — но порт ребёнка выбрать надо): достаём id сами.
    try {
      auto j = nlohmann::json::parse(body);
      if (j.is_object() && j.contains("model") && j["model"].is_string())
        model_id = j["model"].get<std::string>();
    } catch (...) {}
  }
  if (model_id.empty() && !req.body.empty()) {
    // Ни клиент, ни подсказка не назвали модель — сырой 400 ребёнка
    // («model name is missing») ни о чём не скажет; объясняем сами.
    try {
      auto j = nlohmann::json::parse(body);
      if (j.is_object() && !j.contains("model")) {
        done("bad_request", 400);
        json_error(res, 400,
                   tr("модель не выбрана: укажите \"model\": <id> в запросе — "
                      "список id: GET /v1/models"));
        return false;
      }
    } catch (...) {}
  }
  // Ключ model есть, но пуст (null): правило общее — «любая загруженная».
  // Загруженные — живой слот llama-server (последний использованный), а при
  // его отсутствии — резидент семьи. Без второй половины запрос уходил в
  // будилку llama, которая семей не видит, и ждал до её срока (300 с)
  // отказом «ни одна модель не загружена» при готовом резиденте.
  if (model_id.empty() && !req.body.empty()) {
    int p = 0;
    std::string k;
    if (!sup::upstream_for(std::string{}, p, k))
      for (auto& fd : family::all()) {
        if (fd.impl != family::Impl::Descriptor) continue;
        const nlohmann::json rj = family_rt::resident_json(fd);
        if (rj.value("state", "") != "Loaded") continue;
        const std::string rid = rj.value("model", "");
        if (!rid.empty()) {
          model_id = rid;
          break;
        }
      }
  }
  rq->model = model_id;

  // Переопределение «system» из model_overrides.json: подложить, если клиент
  // своего не прислал. model_id пуст — вызов no-op.
  sup::inject_system(model_id, body);

  // Контракт демона: чат всегда кэширует промпт. Клиенты встречаются разные —
  // часть шлёт cache_prompt=false (или не знает о поле), и каждый ход агента
  // перекачивает весь контекст заново (урок 30.10: диалог с 80B — 61k токенов
  // префилла при нуле попаданий). Перекрываем клиентское значение; эмбеддерам
  // и прочим без messages не трогаем — их кэш всё равно stateless.
  // Подсказка состояния: имя чекпоинта из
  // заголовка X-Llmhost-Restore и хэш канонизированных messages этого
  // запроса — оба едут в будилку: холодная загрузка вернёт запрошенный
  // снимок (restore-by-name), иначе — чекпоинт с совпавшим префиксом
  // (restore-by-hash). Хэш считается на КАЖДОМ чат-ходе: клиент не может
  // знать, какой именно запрос переживёт выселение — «всегда» единственная
  // честная семантика; цена осознанная (sha256 ≈ ГиБ/с, сотни кБ —
  // миллисекунды), канонизация не парсит тело глубже, чем его уже разобрал
  // прокси. Хэш штампуется на слот после успешной будилки — save записывает
  // его в каталог чекпоинтов.
  std::string restore_hint = req.get_header_value("X-Llmhost-Restore");
  std::string phash;
  if (body.find("\"messages\"") != std::string::npos) {
    try {
      auto j = nlohmann::json::parse(body);
      if (j.is_object() && j.contains("messages") && j["messages"].is_array()) {
        if (j.value("cache_prompt", true) == false) {
          j["cache_prompt"] = true;
          body = j.dump();
        }
        phash = lh::checkpoint::prefix_hash(j["messages"]);
      }
    } catch (...) {}
  }

  // Descriptor-семья: префикс id — маркер семьи (b-...). Голые стемы в /v1
  // не выдаются — ambiguity с llama-картой не возникает. Конвейер семьи
  // грузит пак синхронно (до 300 с, как llama-будилка), апстрим — ребёнок
  // семьи; занятость — общий g_busy_set (эвикция и выгрузка честно отказывают).
  {
    family::FamilyDesc fam;
    bool is_family = false;
    for (auto& fd : family::all())
      if (fd.impl == family::Impl::Descriptor && !fd.id_prefix.empty() &&
          model_id.rfind(fd.id_prefix, 0) == 0) {
        fam = fd;
        is_family = true;
        break;
      }
    if (is_family) {
      std::string bpath = family_rt::resolve_model(fam, model_id);
      if (bpath.empty()) {
        done("not_found", 404);
        json_error(res, 404,
                   tr("в каталоге нет модели «") + model_id +
                       tr("» — lhctl pull или положите пак в каталог моделей"));
        return false;
      }
      // Неверный запрос не поднимает резидента: сэмплинг, n и stream_options
      // проверяются до конвейера семьи (потолок ответа — после: правилу нужен
      // контекст движка).
      {
        std::string perr;
        if (!pipe_request_precheck(body, perr)) {
          done("bad_request", 400);
          json_error(res, 400, perr);
          return false;
        }
      }
      busy_model = std::make_shared<sup::BusyModel>(model_id);
      std::string berr;
      int fst = 503; // очередь будки семьи: 504 по TTL, 503 — остальные отказы
      if (!family_rt::load_pipeline(fam, bpath, berr, &fst)) {
        done(fst == 504 ? "queue_timeout" : "unavailable", fst);
        json_error(res, fst, berr);
        return false;
      }
      if (std::shared_ptr<fpipe::Engine> eng = family_rt::pipe_upstream(fam)) {
        // Пайповый движок — бэкенд общего форварда: тело разбирается в строку
        // движка здесь (отказы подготовки — 400 до старта), отдача — общая.
        rq->family = true;
        rq->family_desc = fam;
        rq->family_path = bpath;
        auto preq = std::make_shared<PipeRequest>();
        preq->eng = std::move(eng);
        if (!pipe_request_prepare(req.target, body, bpath, preq->eng.get(), *preq, res, done))
          return false;
        rq->pipe = std::move(preq);
        return true;
      }
      if (!family_rt::upstream(fam, up_port, up_key, berr)) {
        done("unavailable", 503);
        json_error(res, 503, berr);
        return false;
      }
      rq->family = true;
      rq->family_desc = fam;
      rq->family_path = bpath;
      return true;
    }
  }

  // Занятость — до чтения порта (см. шапку функции).
  busy_model = std::make_shared<sup::BusyModel>(model_id);

  if (!sup::upstream_for(model_id, up_port, up_key)) {
    // Не загружена — будим и ждём; иначе честная ошибка. Будилка сама
    // выселит незанятых, а при занятых блокерах — запаркует запрос
    // (TTL очереди); истечение — честный 504 с причиной, не 502. Подсказка
    // состояния едет с запросом; не нашлась — честный 400 (клиент явно
    // попросил), не тихое «продолжаем без restore».
    sup::WakeResult wr = sup::ensure_model_ex(model_id, 300000, restore_hint, phash);
    if (!wr.ok) {
      const int status = wr.not_found    ? 404
                         : wr.bad_request ? 400
                         : wr.queued_timeout ? 504
                                             : 503;
      done(wr.not_found     ? "not_found"
               : wr.bad_request ? "bad_restore_hint"
                                : wr.queued_timeout ? "queue_timeout"
                                                    : "unavailable",
           status);
      json_error(res, status,
                 wr.err.empty() ? tr("модель недоступна") : wr.err);
      return false;
    }
    sup::upstream_for(model_id, up_port, up_key);
  }
  // Штамп префикса последнего чат-хода: save чекпоинта записывает его в
  // каталог — restore-by-hash находит снимок, KV которого покрывает префикс
  // этого запроса (ретрай шага агента после выселения греется снимком).
  if (!phash.empty()) sup::note_request_prefix(model_id, phash);
  // Нота деградации — по слоту уже загруженной модели (обе ветки выше).
  if (note_out) *note_out = sup::model_note(model_id);
  return true;
}

// Форензика ≥400: точное тело запроса (можно переиграть curl'ом) и хвост
// вывода llama-server (голый 500 httplib = исключение в его обработчике).
// Тело — не длиннее 1 МиБ: это промпты пользователя, тонну вложений на диск
// вываливать не стоит.
void dump_failed_request(const std::string& req_body, const std::string& model,
                         int status) {
  constexpr size_t kDumpLimit = 1u << 20;
  std::string dump = req_body;
  if (dump.size() > kDumpLimit)
    dump = dump.substr(0, kDumpLimit) +
           "\n…[обрезано, всего " + std::to_string(req_body.size()) + " байт]\n";
  std::string dir = lh::app_dir();
  lh::write_small_file(dir + "/failed_request.json", dump);
  lh::restrict_file_permissions(dir + "/failed_request.json");
  std::string tail = sup::server_log_tail_for(model);
  if (!tail.empty()) {
    lh::write_small_file(dir + "/failed_server_tail.txt", tail);
    lh::restrict_file_permissions(dir + "/failed_server_tail.txt");
  }
  logf("proxy: upstream %d — тело запроса (%zu байт) в failed_request.json%s",
       status, req_body.size(),
       tail.empty() ? "" : " и failed_server_tail.txt");
}

// Heap-пакет воркера: клиент может уйти посреди генерации, а заголовочный
// таймаут — вернуть handler раньше ответа upstream. Всё, что нужно воркеру
// после запуска, едет в heap: захват по ссылке из стека handle —
// use-after-return (поймано ASan-ом живьём: retry-петля «upstream переехал»
// читала up_port мёртвого кадра — SEGV из реального прогона).
struct Pass {
  std::string method, target, body, ctype, accept;
  std::string model; // селектор: имя модели (harness-ретрай) / id художника
                     // (image-ретрай, пусто — автостарт)
  int port = 0;
  std::string key;
  bool image = false; // image-пасс: ретрай решает image_upstream (с селектором
                      // pass->model), а не upstream_for чат-слота
  // Descriptor-семья: ретрай поднимает резидента конвейером семьи.
  bool family = false;
  family::FamilyDesc family_desc;
  std::string family_path;
  // Пайповый бэкенд: непустой — форвард ведёт pipe_forward_worker (тело уже
  // разобрано в строку движка), иначе — HTTP-ребёнку (forward_worker).
  std::shared_ptr<PipeRequest> pipe;
};

// Форвард в llama-server: retry гонки первого форварда (будилка отчиталась
// «жив», но роутер мог переехать на новый порт — пауза, перечитали порт,
// повтор; третий отказ честно уходит клиенту 502-м). Статус и ошибки — в
// Upstream, тело — в канал.
void forward_worker(std::shared_ptr<Pass> pass, std::shared_ptr<Chan> chan,
                    std::shared_ptr<std::atomic<bool>> dead,
                    std::shared_ptr<Upstream> up, std::shared_ptr<Rq> rq) {
  httplib::Client cli("127.0.0.1", pass->port);
  cli.set_connection_timeout(std::chrono::seconds(3));
  cli.set_read_timeout(std::chrono::seconds(600));
  cli.set_write_timeout(std::chrono::seconds(30));

  httplib::Request r;
  r.method = pass->method;
  r.path = pass->target; // raw путь вместе с query
  r.body = pass->body;
  r.headers.emplace("Authorization", "Bearer " + pass->key);
  if (!pass->ctype.empty())
    r.headers.emplace("Content-Type", pass->ctype);
  if (!pass->accept.empty())
    r.headers.emplace("Accept", pass->accept);

  r.response_handler = [up, dead](const httplib::Response& resp) {
    {
      std::lock_guard l(up->m);
      up->status = resp.status;
      up->ctype = resp.get_header_value("Content-Type");
      up->headers_done = true;
    }
    up->cv.notify_all();
    return !dead->load();
  };
  r.content_receiver = [chan, dead, rq](const char* d, size_t n, uint64_t, uint64_t) {
    if (dead->load()) return false;
    rq->bytes += n;
    rq->sniff.feed(d, n);
    return chan->push(std::string(d, n)); // false — очередь закрыта/переполнена
  };

  httplib::Result rr = cli.send(r);
  for (int attempt = 0; !rr && !dead->load() && attempt < 2; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    if (dead->load()) break;
    int p2 = 0;
    if (pass->image) {
      // Image-ребёнок мог умереть на запросе: image_upstream с селектором
      // перезапустит НАЗВАННУЮ модель на её карте и отдаст новый порт.
      // upstream_for сюда ходить не должен — для пустого model он возвращает
      // ЧАТ-слот, и image-запрос уезжал llama-server'у (инцидент 09.11:
      // «переехал 8200 → 8100»). Селектор потерять нельзя (27.11): без него
      // автостарт сажал чужого художника на чужую карту, и повтор того же
      // неподъёмного запроса добивал вторую карту — драйвер в перезагрузке.
      std::string ierr;
      if (!sup::image_upstream(p2, ierr, pass->model) || p2 <= 0) continue;
    } else if (pass->family) {
      // Ребёнок семьи мог умереть на запросе: конвейер поднимает ту же модель
      // (идемпотентно при живом резиденте) и отдаёт порт.
      std::string ferr;
      if (!family_rt::load_pipeline(pass->family_desc, pass->family_path, ferr))
        continue;
      std::string k2;
      if (!family_rt::upstream(pass->family_desc, p2, k2, ferr) || p2 <= 0)
        continue;
      pass->key = k2;
      r.headers.erase("Authorization");
      r.headers.emplace("Authorization", "Bearer " + pass->key);
    } else {
      std::string k2;
      if (!sup::upstream_for(pass->model, p2, k2) || p2 <= 0) continue;
      pass->key = k2;
      r.headers.erase("Authorization");
      r.headers.emplace("Authorization", "Bearer " + pass->key);
    }
    if (p2 != pass->port)
      logf("proxy: upstream переехал %d → %d — повтор форварда", pass->port, p2);
    pass->port = p2;
    // Клиент привязан к порту конструктором (set_port у httplib нет):
    // без пересоздания повтор форварда стучался в МЁРТВЫЙ порт — «переехал
    // 8200 → 8203» и следующий send по-прежнему уходил в 8200 (27.11,
    // поймано живьём на ретрае image-ребёнка; страдал и harness-переезд).
    cli = httplib::Client("127.0.0.1", pass->port);
    cli.set_connection_timeout(std::chrono::seconds(3));
    cli.set_read_timeout(std::chrono::seconds(600));
    cli.set_write_timeout(std::chrono::seconds(30));
    rr = cli.send(r);
  }
  if (rr && rr->status >= 400)
    dump_failed_request(r.body, rq->model, rr->status);
  if (!rr) {
    std::lock_guard l(up->m);
    up->failed = true;
    up->fail_why = "llama-server недоступен: " + httplib::to_string(rr.error());
    up->headers_done = true;
  }
  up->cv.notify_all();
  chan->close();
}

// Бэкенд общего форварда для пайпового движка — контракт forward_worker:
// статус и ошибки — в Upstream, тело — в канал. Флаг dead ставит stream_reply
// (клиент ушёл, истёк срок): насос получает его пробой и снимает запрос (ещё
// не начатый — из очереди, активному — STOP) — решения об уходе клиента и о
// сроке остаются в одном месте, на отдаче. У потока заголовки и кадр роли
// уходят сразу на старте — как у llama-server и как прежде: клиент видит
// начало потока до обработки промпта, и общий срок заголовков не тратится
// на префилл. У не-стрима заголовки заявлены готовым телом. Повтор при
// смерти движка возможен, пока клиенту не ушёл кадр с содержанием (как
// «upstream переехал — повтор форварда» у HTTP-ребёнка), после — только
// кадр ошибки в поток.
void pipe_forward_worker(std::shared_ptr<Pass> pass, std::shared_ptr<Chan> chan,
                         std::shared_ptr<std::atomic<bool>> dead,
                         std::shared_ptr<Upstream> up, std::shared_ptr<Rq> rq,
                         std::shared_ptr<sup::BusyModel> busy_model) {
  PipeRequest& preq = *pass->pipe;
  const PipeOpenAI oa{preq.chat, preq.cmpl_id, pass->model, preq.created};
  // Общий флаг вместо отдельной пробы сокета: решает stream_reply, насос
  // слушается.
  const fpipe::Alive keep = [dead] { return !dead->load(); };
  bool headers = false;   // заголовки upstream заявлены (у потока — сразу на старте)
  bool content = false;   // клиенту ушёл кадр с содержанием — повтор невозможен
  std::string last_err;   // причина последнего отказа движка (текст 502)
  const auto begin = [&](int status, const char* ctype, const std::string& note = {}) {
    std::lock_guard l(up->m);
    up->status = status;
    up->ctype = ctype;
    up->note = note;
    up->headers_done = true;
    headers = true;
    up->cv.notify_all();
  };
  // Байты ответа в канал; метрики — как content_receiver пути llama-server.
  const auto emit = [&](std::string bytes) -> bool {
    if (bytes.empty()) return true;
    if (dead->load()) return false;
    rq->bytes += bytes.size();
    rq->sniff.feed(bytes.data(), bytes.size());
    return chan->push(std::move(bytes)); // false — канал закрыт (клиент ушёл, срок истёк)
  };
  const auto begin_stream = [&] {
    begin(200, "text/event-stream");
    if (preq.chat) emit(oa.role());
  };
  // Текст отказа движка без служебного префикса
  const auto error_text = [](const fpipe::Reply& r, const std::string& gerr) {
    std::string msg = r.err.empty() ? gerr : r.err;
    if (r.err_kind == "msg" && msg.rfind("msg render: ", 0) == 0) msg.erase(0, 12);
    if (r.err_kind == kToolCallErrKind && msg.rfind("tool_call: ", 0) == 0)
      msg.erase(0, 11);
    return msg;
  };
  // Отказ: до заголовков — статус и тело в форме upstream-ошибки (stream_reply
  // переложит его в стабильный конверт, json_error_upstream); после (SSE
  // начат) — кадр ошибки в поток.
  const auto refuse = [&](int status, const std::string& msg) {
    if (headers) {
      emit(PipeOpenAI::error(msg));
    } else {
      begin(status, "application/json");
      emit(nlohmann::json({{"error", {{"message", msg}}}}).dump());
    }
    chan->close();
  };
  const auto fail = [&](const std::string& why) {
    std::lock_guard l(up->m);
    up->failed = true;
    up->fail_why = why;
    up->headers_done = true;
  };

  // Порт serve/markup.py оракула: текст ответа от открывающей разметки
  // вызова в начале строки держится до исхода запроса. Ответ, кончившийся
  // разметкой без вызова (имя — не инструмент, блок оборван, блок в
  // незакрытом фенсе), пишется заново один раз: поправка оракула — ходом
  // пользователя, повтор в том же запросе (кэш разговора делает его
  // дешёвым). Задача — случай Muse-Glimmer 26.12: модель
  // назвала «Bash.Bash», агентский ход пал на кадре ошибки.
  pipe_markup::Hold markup_hold(!preq.offered_tools.empty());
  size_t client_content = 0;  // символы контента, ушедшие клиенту (стрим)
  bool markup_retry_used = false;  // повтор с поправкой — один на запрос

  enum class Flow { done, retry, gone };
  const auto run = [&]() -> Flow {
    if (!preq.eng->ready()) {
      last_err = "движок не готов (нет READY)";
      return Flow::retry;
    }
    if (preq.stream && !headers)
      // Начало потока — до префилла: клиент не ждёт обработки промпта,
      // чтобы увидеть, что ответ пошёл (прежний путь и llama-server так же)
      begin_stream();
    fpipe::Reply r;
    std::string gerr;
    std::string bad_call; // инструмент, которого запрос не предлагал
    markup_hold.reset();
    // logit_bias: проверка при живом движке (нужен размер словаря из INFO
    // «logit_bias=N»; сборка без поддержки ненулевой bias отказывает текстом
    // оракула). До начала потока — 400 телом, как у проверок тела.
    std::vector<std::pair<std::string, std::string>> gen_kwargs = preq.kwargs;
    if (!preq.logit_bias.is_null()) {
      const fpipe::Info info = preq.eng->info();
      const bool started = info.count("context") > 0;
      long long vocab = 0;
      bool known = false;
      const auto vit = info.find("logit_bias");
      if (started && vit != info.end()) {
        vocab = std::atoll(vit->second.c_str());
        known = vocab > 1;
      }
      pipe_logit_bias::Bias bias;
      std::string berr;
      if (!pipe_logit_bias::checked(preq.logit_bias, started, known, vocab,
                                    bias, berr)) {
        refuse(400, berr);
        return Flow::done;
      }
      if (!bias.empty())
        gen_kwargs.emplace_back("logit_bias", pipe_logit_bias::engine_key(bias));
    }
    // Стоп-матчер — на попытку: hit не переживает повтор (кадр роли
    // повторного запроса уходит заново).
    pipe_stop::Matcher stop_matcher(preq.stops);
    const bool has_stops = !preq.stops.empty();
    std::string stop_text; // не-стрим: собранный порезанный текст
    // Кадр с содержанием — граница повтора: после него умерший движок
    // заканчивает поток кадром ошибки
    const auto on_delta = [&](const std::string& d) {
      if (has_stops) {
        // Порядок оракула: стоп-порезка до разметочного удержания. После
        // попадания клиенту ничего (движок получает STOP через false).
        if (stop_matcher.hit()) return false;
        const std::string safe = stop_matcher.push(d);
        if (stop_matcher.hit()) markup_hold.disarm(); // повтор после стопа не бывает
        const std::string out = markup_hold.filter(safe);
        if (!out.empty()) {
          if (!headers) begin_stream();
          const bool sent = emit(oa.delta(out, false));
          content = content || sent;
          client_content += out.size();
          if (!sent) return false;
        }
        return !stop_matcher.hit(); // попадание в этом куске — STOP движку
      }
      const std::string out = markup_hold.filter(d);
      if (out.empty()) return true;
      if (!headers) begin_stream();
      const bool sent = emit(oa.delta(out, false));
      content = content || sent;
      client_content += out.size();
      return sent;
    };
    const auto on_reason = [&](const std::string& d) {
      if (has_stops) {
        // Стоп-строка не переходит через размышление: придержанное
        // содержание уходит текстом до кадра размышления (оракул: flush).
        if (!stop_matcher.hit()) {
          const std::string held = stop_matcher.flush();
          if (!held.empty()) {
            const std::string out = markup_hold.filter(held);
            if (!out.empty()) {
              if (!headers) begin_stream();
              const bool sent = emit(oa.delta(out, false));
              content = content || sent;
              client_content += out.size();
              if (!sent) return false;
            }
          }
        } else {
          markup_hold.disarm();
          return false;
        }
      }
      if (!headers) begin_stream();
      const bool sent = emit(oa.delta(d, true));
      content = content || sent;
      return sent;
    };
    const auto on_tool = [&](size_t index, const fpipe::ToolCall& call, bool start,
                             std::string_view piece) {
      if (has_stops) {
        // Стоп-строка не переходит через вызов: придержанное содержание
        // уходит текстом до кадра вызова; после попадания клиенту ничего
        // (движок получает STOP через false) — оракул: cut() обрывает поток
        // событий на попадании.
        if (!stop_matcher.hit()) {
          const std::string held = stop_matcher.flush();
          if (!held.empty()) {
            const std::string out = markup_hold.filter(held);
            if (!out.empty()) {
              if (!headers) begin_stream();
              const bool sent = emit(oa.delta(out, false));
              content = content || sent;
              client_content += out.size();
              if (!sent) return false;
            }
          }
        } else {
          markup_hold.disarm();
          return false;
        }
      }
      if (start) {
        // Оракул: событие вызова освобождает удержанное (был пример текста)
        markup_hold.set_calls();
        if (preq.stream) {
          const std::string rel = markup_hold.release();
          if (!rel.empty()) {
            if (!headers) begin_stream();
            const bool rs = emit(oa.delta(rel, false));
            content = content || rs;
            client_content += rel.size();
            if (!rs) return false;
          }
        }
      }
      if (start && bad_call.empty() && !preq.offered_tools.count(call.name)) {
        // Не вызов клиента: ничего не уходит, поток закончится причиной; false —
        // клиент для насоса ушёл, движок получает STOP
        bad_call = call.name;
        return false;
      }
      if (!headers) begin_stream();
      const bool sent = emit(oa.tool_delta(index, call, start, std::string(piece)));
      content = content || sent;
      return sent;
    };
    // Нестрим со стоп-строками: текст копится колбэком через матчер (движок
    // получает STOP на попадании), r.text переписывается собранным после.
    const auto on_delta_cut = [&](const std::string& d) {
      if (stop_matcher.hit()) return false;
      stop_text += stop_matcher.push(d);
      if (stop_matcher.hit()) markup_hold.disarm();
      return !stop_matcher.hit();
    };
    const auto on_reason_cut = [&](const std::string&) {
      // Размышление не матчится: стоп-строки — только про содержание;
      // придержанное содержание уходит в текст (оракул: flush).
      if (stop_matcher.hit()) return false;
      stop_text += stop_matcher.flush();
      return true;
    };
    const bool ok = preq.stream
        ? (preq.chat
               ? preq.eng->generate_msg(preq.msg_body.dump(), preq.max_new, gen_kwargs,
                                        on_delta, on_reason, on_tool, 0, r, gerr, keep)
               : preq.eng->generate(preq.gent_text, preq.max_new, gen_kwargs, on_delta, 0,
                                    r, gerr, keep))
        : (preq.chat
               ? preq.eng->generate_msg(preq.msg_body.dump(), preq.max_new, gen_kwargs,
                                        has_stops ? std::function<bool(const std::string&)>(on_delta_cut) : nullptr,
                                        has_stops ? std::function<bool(const std::string&)>(on_reason_cut) : nullptr,
                                        0, r, gerr, keep)
               : preq.eng->generate(preq.gent_text, preq.max_new, gen_kwargs,
                                    has_stops ? std::function<bool(const std::string&)>(on_delta_cut) : nullptr,
                                    has_stops ? std::function<bool(const std::string&)>(on_reason_cut) : nullptr,
                                    0, r, gerr, keep));
    if (dead->load()) return Flow::gone; // stream_reply уже ответил и закрыл канал
    const bool unusable = r.err_kind == "not_ready" || r.err_kind == "engine_died" ||
                          r.err_kind == "write_failed";
    if (!ok && unusable && !content) {
      last_err = error_text(r, gerr);
      return Flow::retry;
    }
    // Стоп-строка: клиент получил текст до вхождения, движок остановлен
    // (finish «cancel» → finish_reason «stop»). Придержанное разметкой —
    // до-попадный текст, уже прошедший стоп-порезку (оракул: hold.release()
    // доезжает и после попадания); «length», полученный движком после точки
    // попадания, читается «stop» (svc: finish override). Без попадания
    // придержанный хвост — не стоп-строка, уходит текстом (svc: flush).
    if (has_stops) {
      if (stop_matcher.hit()) {
        markup_hold.disarm();
        if (preq.stream) {
          const std::string rel = markup_hold.release();
          if (!rel.empty()) {
            if (!headers) begin_stream();
            const bool sent = emit(oa.delta(rel, false));
            content = content || sent;
          }
        } else {
          r.text = stop_text + stop_matcher.flush(); // попадание: flush пуст
        }
        if (r.finish == "length") r.finish = "stop";
      } else if (preq.stream) {
        const std::string held = stop_matcher.flush();
        if (!held.empty()) {
          const std::string out = markup_hold.filter(held);
          if (!out.empty()) {
            if (!headers) begin_stream();
            const bool sent = emit(oa.delta(out, false));
            content = content || sent;
          }
        }
      } else {
        r.text = stop_text + stop_matcher.flush();
      }
    }
    // Разметка вызова (порт оракула): ответ кончился разметкой без вызова —
    // один повтор с поправкой, иначе удержанное уходит текстом. Два случая.
    // ERR tool_call: движок по правилу форка глотает разметку вызова
    // (decode_loop.hpp: unoffered_call обрывает ответ на tool_start) — имени
    // в тексте нет, оно в самом ERR; удержанного тоже нет. Разметка,
    // прочитанная текстом (пример в фенсе, кривой блок), стоит в удержании
    // стрима — или в r.text у не-стрима, где колбэков нет вовсе.
    const bool tool_err = !r.ok() && r.err_kind == kToolCallErrKind;
    const bool markup_candidate = markup_hold.armed() && !markup_hold.calls() &&
                                  !markup_retry_used && (r.ok() || tool_err) &&
                                  (preq.stream ? (markup_hold.holding() || tool_err) : true);
    if (markup_candidate) {
      size_t dead_at = 0;
      std::string dead_reason;
      std::vector<std::string> names;
      std::string kind;
      if (tool_err) {
        // Имя — из ERR: «tool_call: the model named a tool the request does
        // not offer: <имя>» (текст движка, request_finish.cpp)
        const std::string& pay = r.err;
        const std::string mark = "does not offer: ";
        const size_t at = pay.rfind(mark);
        if (at != std::string::npos) names.push_back(pay.substr(at + mark.size()));
        kind = "rejected";
      } else {
        const std::string& src = preq.stream ? markup_hold.held() : r.text;
        if (pipe_markup::dead_markup_tail(src, &dead_at, &dead_reason)) {
          for (const auto& n : pipe_markup::markup_names(src))
            if (!preq.offered_tools.count(n)) names.push_back(n);
          kind = names.empty() ? dead_reason : std::string("rejected");
        } else if (preq.stream) {
          // Держали, а мёртвого хвоста нет: отпустить удержанное как текст
          const std::string rel = markup_hold.release();
          if (!rel.empty()) {
            if (!headers) begin_stream();
            const bool sent = emit(oa.delta(rel, false));
            content = content || sent;
            client_content += rel.size();
          }
        }
      }
      if (!kind.empty()) {
        std::vector<std::string> note_names(
            names.begin(), names.begin() + std::min<size_t>(names.size(), 3));
        const std::string note =
            pipe_markup::retry_note(kind, note_names, preq.offered_tool_list);
        // Первый проход ERR вместо DONE не пишет: потолок считается по
        // символам (кириллица ~2–3 символа на токен — с запасом)
        const long long made = r.produced > 0
                                   ? r.produced
                                   : (long long)((r.text.size() + r.reasoning.size()) / 2 + 1);
        const long long left =
            preq.max_new - made - (long long)(note.size() / 2 + 1);
        if (left >= pipe_markup::kRetryMinRoom) {
          // Проза перед мёртвым хвостом — клиенту, хвост выброшен (только
          // случай текстовой разметки: при ERR разметки у клиента нет)
          if (preq.stream && !tool_err) {
            const std::string prose = markup_hold.split(dead_at);
            if (!prose.empty()) {
              if (!headers) begin_stream();
              const bool sent = emit(oa.delta(prose, false));
              content = content || sent;
              client_content += prose.size();
            }
            markup_hold.drop();
          } else if (preq.stream && markup_hold.holding()) {
            const std::string rel = markup_hold.release();
            if (!rel.empty()) {
              if (!headers) begin_stream();
              const bool sent = emit(oa.delta(rel, false));
              content = content || sent;
              client_content += rel.size();
            }
          }
          markup_hold.disarm();
          markup_retry_used = true;
          std::string who;
          for (size_t i = 0; i < note_names.size(); ++i)
            who += (i ? ", " : "") + note_names[i];
          logf("proxy: ответ «%s» кончился разметкой вызова (%s%s%s) — повтор с поправкой оракула",
               pass->model.c_str(), kind.c_str(), who.empty() ? "" : ": ", who.c_str());
          // Ход ассистента — ответ целиком, как сгенерирован (оракул
          // продолжает сырые токены), поправка — ход пользователя; промпт
          // повтора прикончает кэш разговора движка
          nlohmann::json msgs = preq.msg_body["messages"];
          msgs.push_back({{"role", "assistant"}, {"content", r.text}});
          msgs.push_back({{"role", "user"}, {"content", note}});
          nlohmann::json body2 = preq.msg_body;
          body2["messages"] = msgs;
          const size_t r1_visible =
              preq.stream ? client_content : (tool_err ? r.text.size() : dead_at);
          fpipe::Reply r2;
          const bool ok2 = preq.stream
                               ? preq.eng->generate_msg(body2.dump(), left, gen_kwargs,
                                                        on_delta, on_reason, on_tool, 0, r2,
                                                        gerr, keep)
                               : preq.eng->generate_msg(body2.dump(), left, gen_kwargs,
                                                        nullptr, nullptr, nullptr, 0, r2,
                                                        gerr, keep);
          if (dead->load()) return Flow::gone;
          if (ok2 || r2.err_kind == kToolCallErrKind || r2.err_kind == "client_gone") {
            // Разметка повторного ответа уходит как написана (оракул: свой
            // ответ пишется без удержаний); повторный ERR tool_call — тоже
            // не ошибка клиента
            r.text = r.text.substr(0, r1_visible) + r2.text;
            r.produced = made + r2.produced;
            r.thinking += r2.thinking;  // оракул печатает промпт и кэш первого прохода
            r.reasoning += r2.reasoning;
            r.finish = r2.finish.empty() ? "stop" : r2.finish;
            r.tools = r2.tools;
            r.call_truncated = r.call_truncated || r2.call_truncated;
            r.think = r.think || r2.think;
            r.err.clear();
            r.err_kind.clear();
            if (r2.err_kind == kToolCallErrKind)
              logf("proxy: повтор «%s» кончился разметкой без инструмента ещё раз — ушла как текст",
                   pass->model.c_str());
          } else {
            // Повтор упал по-настоящему (смерть движка, контекст): отказ по
            // нему — общий путь ниже
            r = r2;
          }
        } else {
          // Места на повтор нет: удержанное уходит текстом, ответ кончился
          logf("proxy: ответ «%s» кончился разметкой вызова (%s), места на повтор нет — разметка ушла текстом",
               pass->model.c_str(), kind.c_str());
          if (preq.stream) {
            const std::string rel = markup_hold.release();
            if (!rel.empty()) {
              if (!headers) begin_stream();
              const bool sent = emit(oa.delta(rel, false));
              content = content || sent;
              client_content += rel.size();
            }
          }
          if (tool_err) {
            r.err.clear();
            r.err_kind.clear();
            r.finish = "stop";
          }
        }
      }
    }
    // Итог повторов: после слияния повтора с поправкой r может быть успехом
    // при ложном ok первой попытки (ERR tool_call до повтора)
    if (!ok && !r.ok()) {
      // Отказ рендера движка (ERR msg render: …) и контекста — неверное тело
      // запроса: оракул отвечает 400 с тем же текстом; принудительная
      // выгрузка (отмена драйвера с маршрута) — 503: модель по требованию
      // оператора остановлена; прочее — 500
      const int status = r.err_kind == "unloaded" ? 503
                         : r.err_kind.rfind("context", 0) == 0 || r.err_kind == "msg"
                             ? 400
                             : 500;
      refuse(status, error_text(r, gerr));
      return Flow::done;
    }
    // Вызов инструмента, которого запрос не предлагал, клиенту не уходит
    // (движок останавливает такой ответ ошибкой — здесь тот же вердикт для
    // движка, который этого не делает)
    if (bad_call.empty())
      for (const auto& c : r.tools)
        if (!preq.offered_tools.count(c.name)) {
          bad_call = c.name;
          break;
        }
    if (!bad_call.empty()) {
      refuse(500, unoffered_call_text(bad_call));
      return Flow::done;
    }
    if (!preq.stream) {
      // Нота обрыва вызова — не тишина: stream_reply приложит её к готовому
      // телу (llmhost_note) и в заголовок — как ноты пути llama-server
      begin(200, "application/json",
            r.call_truncated
                ? tr("вызов инструмента оборван лимитом токенов (finish length)")
                : std::string());
      emit(oa.whole(r).dump());
      chan->close();
      return Flow::done;
    }
    if (r.call_truncated) // обрыв вызова капом — не тишина
      emit(std::string(": llmhost: ") +
           tr("вызов инструмента оборван лимитом токенов (finish length)") + "\n\n");
    if (preq.chat && !preq.include_usage)
      emit(oa.finish_with_usage(PipeOpenAI::finish_of(r), r));
    else
      emit(oa.finish(PipeOpenAI::finish_of(r)));
    if (preq.include_usage) emit(oa.usage_only(r));
    emit("data: [DONE]\n\n");
    chan->close();
    return Flow::done;
  };

  // Повтор исчерпан или поднять движок не вышло: до заголовков — честный 502
  // (стабильный конверт соберёт stream_reply); поток уже начат — заголовок
  // 200 ушёл, остаётся кадр ошибки в поток, иначе клиент увидел бы обрыв
  // без терминального кадра.
  const auto give_up = [&](const std::string& why) {
    if (headers) emit(PipeOpenAI::error(why));
    else fail(why);
  };

  for (int attempt = 0;; ++attempt) {
    const Flow f = run();
    if (f != Flow::retry) break;
    // Повтор — не больше двух, как у HTTP-ребёнка; дальше честный 502
    if (attempt >= 2 || dead->load()) {
      give_up("движок «" + pass->model + "» недоступен: " + last_err);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    if (dead->load()) break;
    // Ребёнок мог умереть на запросе: конвейер поднимает ту же модель
    // (идемпотентно при живом резиденте)
    std::string ferr;
    if (!family_rt::load_pipeline(pass->family_desc, pass->family_path, ferr)) {
      // Поднять не вышло — клиенту причина подъёма (очередь, место на карте),
      // а не прошлая причина смерти движка
      give_up("движок «" + pass->model + "» недоступен: " +
              (ferr.empty() ? last_err : ferr));
      break;
    }
    preq.eng = family_rt::pipe_upstream(pass->family_desc);
    if (!preq.eng) {
      give_up("движок «" + pass->model + "» недоступен: " + last_err);
      break;
    }
    logf("proxy: движок семьи «%s» поднялся заново — повтор запроса", pass->model.c_str());
  }
  up->cv.notify_all();
  chan->close();
  // Простой считается от конца ответа: генерация живёт минутами, и штампа
  // её начала хватало, пока ответ длился секунды.
  family_rt::touch(pass->family_desc);
}
// Отдача клиенту: дождаться заголовков upstream (для stream=false они
// приходят только в конце генерации — лимит 300 с, зависший upstream раньше
// держал клиента до read-таймаута 600 с), ошибки upstream забрать целиком
// в стабильный конверт, остальное — чанкед-стрим. busy_model в захватах
// релизера — guard занятости живёт ДО КОНЦА отдачи, а не до заголовков:
// handle() возвращается сразу после заголовков upstream, и стековый guard
// освободил бы модель в первые миллисекунды генерации. Отпускается последним
// ref'ом shared_ptr — после этого слот честно «незанят».
//
// alive — проба сокета клиента (Request::connection_alive, llmhost-патч
// httplib): пока upstream молчит (не-стрим до конца генерации, префилл до
// первого токена), обрыв клиента виден только ей — зомби-генерация иначе
// доживает до конца и держит слот занятым. pass — для журнала обрыва.
void stream_reply(httplib::Response& res, std::shared_ptr<Upstream> up,
                  std::shared_ptr<Chan> chan, std::shared_ptr<std::atomic<bool>> dead,
                  std::shared_ptr<sup::BusyModel> busy_model, const Done& done,
                  const std::string& note = {},
                  const std::function<bool()>& alive = {},
                  const std::shared_ptr<Pass>& pass = {}) {
  const auto t_start = std::chrono::steady_clock::now();
  {
    std::unique_lock l(up->m);
    constexpr auto kHeadersWait = std::chrono::seconds(300);
    const auto deadline = t_start + kHeadersWait;
    bool headers = false;
    while (!headers) {
      if (alive && !alive()) {
        // Клиент ушёл, пока upstream молчал: зомби-форвард гасим, слот
        // освободится с последним ref'ом busy_model. Ответ не пишем —
        // сокет мёртв (статус 499 — для формы, запись до клиента не дойдёт).
        *dead = true;
        chan->close();
        if (pass)
          logf("proxy: %s %s — клиент оборвал соединение через %.1f с "
               "(генерация отменяется)",
               pass->method.c_str(), pass->target.c_str(),
               std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t_start)
                   .count());
        done("client_gone", 499);
        res.status = 499;
        return;
      }
      auto now = std::chrono::steady_clock::now();
      if (now >= deadline) break;
      const auto slice = std::min<std::chrono::steady_clock::duration>(
          std::chrono::milliseconds(500), deadline - now);
      headers = up->cv.wait_for(l, slice, [&] { return up->headers_done; });
    }
    if (!headers) {
      *dead = true;
      chan->close(); // разбудить forward_worker, если он встал в push на CAP:
      // без close приёмник зависнет в cv.wait навсегда (поток в g_bg,
      // join_background на остановке демона — тоже)
      done("timeout", 504);
      json_error(res, 504, "upstream не ответил за 300 с — соединение закрыто");
      return;
    }
    if (up->failed) {
      *dead = true;
      chan->close();
      done("unreachable", 502);
      json_error(res, 502, up->fail_why);
      return;
    }
    res.status = up->status;
  }
  // Нота бэкенда (пайповый движок видит обрыв вызова только по готовом
  // ответе) перекрывает ноту будилки — тот же канал: заголовок и llmhost_note.
  std::string note_all = note;
  {
    std::lock_guard l(up->m);
    if (!up->note.empty()) note_all = up->note;
  }

  std::string ctype = up->ctype;
  if (ctype.empty() || ctype.rfind("text/event-stream", 0) != 0) {
    // Обычные ответы — JSON. SSE оставляем как есть.
    if (ctype.empty()) ctype = "application/json";
  }

  // Ошибки upstream не стримим: тело маленькое — забираем целиком и отдаём в
  // стабильном конверте (json_error_upstream). SSE-потоки не трогаем.
  if (up->status >= 400 && ctype.rfind("application/json", 0) == 0) {
    std::string err_body, piece;
    while (chan->pop(piece) && err_body.size() < (1u << 20))
      err_body += piece;
    *dead = true;
    chan->close(); // дренаж остановлен на 1 МиБ, канал мог остаться полным:
    // пуш forward_worker без close завис бы в cv.wait навсегда
    done("upstream_error", up->status);
    json_error_upstream(res, up->status, err_body);
    return;
  }

  const int up_status = up->status;
  // Нота деградации — на ответе чата, канал по формату ответа: заголовок всем,
  // SSE — комментарий-строка перед потоком (парсеры пропускают строки без
  // «data: »), не-стримовой JSON — поле llmhost_note в теле. Контент ответа
  // ассистента не трогаем. Заголовок ровно один раз: httplib set_header
  // аппендит повторный, а дубль режется браузером.
  const bool ok_up = up_status < 400;
  const bool sse = ctype.rfind("text/event-stream", 0) == 0;
  const bool note_json = ok_up && !sse && !note_all.empty() &&
                         ctype.rfind("application/json", 0) == 0;
  if (ok_up && !note_all.empty()) res.set_header("X-Llmhost-Note", note_all);
  res.set_chunked_content_provider(
      ctype,
      [chan, dead, ok_up, sse, note_json, note_all, alive](size_t,
                                                           httplib::DataSink& sink) -> bool {
        if (ok_up && sse && !note_all.empty()) {
          std::string line = note_all;
          std::replace(line.begin(), line.end(), '\n', ' '); // комментарий — одна строка
          const std::string c = ": llmhost: " + line + "\n\n";
          if (!sink.is_writable() || !sink.write(c.data(), c.size())) {
            *dead = true;
            chan->close();
            return false;
          }
        }
        // Тишина канала — не «конец»: не-стрим и префилл молчат до конца
        // расчёта. Ждём срезами и в паузах пробуем сокет клиента (alive) —
        // иначе обрыв в тишине увидим только на следующем куске, а для
        // не-стрима — на финальной записи, после всей генерации.
        auto gone = [&]() -> bool {
          if (!alive || alive()) return false;
          *dead = true;
          chan->close();
          return true;
        };
        if (!note_json) {
          std::string chunk;
          for (;;) {
            const Chan::Pop st =
                chan->pop_for(chunk, std::chrono::milliseconds(300));
            if (st == Chan::Pop::closed) break;
            if (st == Chan::Pop::timeout) {
              if (gone()) return false;
              continue;
            }
            if (!sink.is_writable()) { // клиент ушёл — рвём и upstream
              *dead = true;
              chan->close();
              return false;
            }
            if (!sink.write(chunk.data(), chunk.size())) {
              *dead = true;
              chan->close();
              return false;
            }
          }
          sink.done();
          return true;
        }
        // Не-стримовой JSON буферизуем (клиент и так ждёт одно тело): поле
        // llmhost_note вставляется перед закрывающей скобкой объекта. Потолок
        // 16 МиБ — перерос: отдаём как есть, нота не стоит поломанного ответа.
        constexpr size_t kNoteBufCap = 16u << 20;
        std::string body, piece;
        bool overflow = false;
        for (;;) {
          const Chan::Pop st =
              chan->pop_for(piece, std::chrono::milliseconds(300));
          if (st == Chan::Pop::closed) break;
          if (st == Chan::Pop::timeout) {
            if (gone()) return false;
            continue;
          }
          if (!sink.is_writable()) {
            *dead = true;
            chan->close();
            return false;
          }
          if (!overflow) {
            if (body.size() + piece.size() <= kNoteBufCap) {
              body += piece;
              continue;
            }
            overflow = true;
            if (!sink.write(body.data(), body.size())) {
              *dead = true;
              chan->close();
              return false;
            }
          }
          if (!sink.write(piece.data(), piece.size())) {
            *dead = true;
            chan->close();
            return false;
          }
        }
        if (overflow) {
          sink.done();
          return true;
        }
        const size_t start = body.find_first_not_of(" \t\r\n");
        const size_t end = body.find_last_not_of(" \t\r\n");
        if (start != std::string::npos && end != std::string::npos &&
            body[start] == '{' && body[end] == '}') {
          const bool empty_obj = end > start && body[end - 1] == '{';
          body.insert(end, (empty_obj ? std::string() : std::string(",")) +
                               "\"llmhost_note\":" + nlohmann::json(note_all).dump());
        }
        if (!sink.write(body.data(), body.size())) return false;
        sink.done();
        return true;
      },
      [pass, busy_model, dead, done, up_status, t_start](bool ok) {
        *dead = true;
        // ok — всё отдано, false — клиент ушёл или канал умер.
        if (!ok && pass)
          logf("proxy: %s %s — клиент оборвал соединение через %.1f с",
               pass->method.c_str(), pass->target.c_str(),
               std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t_start)
                   .count());
        done(ok ? "ok" : "client_gone", up_status);
      });
}

// Image generation through the sd-server child: request/response as-is, without
// chat validation and model substitution. No auth on the child — everything is
// covered by the port's authorization; occupancy is marked with ImageBusy
// (the watchdog will not stop the child mid-generation), autostart —
// image_upstream. There is no SSE: upstream headers arrive only with the
// finished image (b64 of a few MiB), headers-wait of 300 s is greater than
// generation time.
// Целевая модель image-гейтов (required/ref_images/проектор): селектор
// запроса → активная → кандидат автостарта (тот же выбор, что
// image_load("")). Пусто — каталог не подскажет. Селектор приходит уже
// каноническим: img- префикс снимается один раз на входе handle_image.
std::string image_gate_target(const nlohmann::json& st, const std::string& want) {
  if (!want.empty()) return want;
  if (st.value("state", "") == "loaded") {
    std::string active = st.value("model", "");
    if (!active.empty()) return active;
  }
  return st.value("autostart_model", "");
}

// Умеет ли модель каталога принимать референсы (фича «ref_images» рецепта).
bool image_model_takes_refs(const nlohmann::json& st, const std::string& id) {
  for (const auto& m : st["models"]) {
    if (m.value("id", "") != id) continue;
    for (const auto& f : m["features"])
      if (f.get<std::string>() == "ref_images") return true;
    return false;
  }
  return false;
}

// Резолвлен ли слот модели каталога (slots[слот] — непустая строка). Поля
// статуса читаются без value(): слот бывает null (не скачан) — value() на
// null бросает type_error (ловился как 500, 27.11).
bool image_slot_attached(const nlohmann::json& m, const char* slot) {
  auto slots = m.find("slots");
  if (slots == m.end() || !slots->is_object()) return false;
  auto it = slots->find(slot);
  return it != slots->end() && it->is_string() && !it->get<std::string>().empty();
}

// Декларирует ли рецепт модели слот: объект slots статуса строится ровно
// по декларациям рецепта (ключ есть — декларирован; null — декларирован,
// но не скачан). Одна точка правды: раньше читали declared_slots, а статус
// это поле не писал вовсе — edits-гейт проектора молчал (аудит 30.11, Д1).
bool image_model_declares(const nlohmann::json& m, const char* slot) {
  auto slots = m.find("slots");
  return slots != m.end() && slots->is_object() && slots->contains(slot);
}

// Рецепт требует vision-проектор (слот llm_vision — энкодер отдельный GGUF),
// но файл не скачан: edits заведомо отклонит ребёнок («provide --llm_vision»,
// инцидент 27.11 с qwen-image-2.1). Свой сигнал рецепта, не таблица арок.
bool image_edit_needs_projector(const nlohmann::json& m) {
  return image_model_declares(m, "llm_vision") &&
         !image_slot_attached(m, "llm_vision");
}

// Требуемый рецептом слот (required=true) без файла: любая генерация —
// заведомый отказ ребёнка при загрузке (moss-image без токенизатора:
// «requires the official Qwen3.5 tokenizer.json»). Имя первого отсутствующего
// — в slot; все на месте — false.
bool image_model_missing_required(const nlohmann::json& m, std::string& slot) {
  auto rs = m.find("required_slots");
  if (rs == m.end() || !rs->is_array()) return false;
  for (const auto& s : *rs) {
    if (!s.is_string()) continue;
    slot = s.get<std::string>();
    if (!image_slot_attached(m, slot.c_str())) return true;
  }
  return false;
}

// Карточка модели каталога по id (status_json.models[]); nullptr — нет.
const nlohmann::json* image_model_card(const nlohmann::json& st,
                                       const std::string& id) {
  for (const auto& m : st["models"])
    if (m.value("id", "") == id) return &m;
  return nullptr;
}

void handle_image(const httplib::Request& req, httplib::Response& res, Done done,
                  std::shared_ptr<Rq> rq) {
  // Каталог художников для селектора клиента: синтез на прокси, ребёнок
  // не нужен (открытие дропдауна не должно будить движок). Auth — общая
  // портовая; control-API для этого наружу не требуется.
  if (req.method == "GET" && req.path == "/v1/images/models") {
    const nlohmann::json st = sup::image_status_json();
    const bool live = st.value("state", "") == "loaded";
    const std::string active = live ? st.value("model", "") : std::string();
    nlohmann::json data = nlohmann::json::array();
    for (const auto& m : st["models"]) {
      data.push_back({
          {"id", m.value("id", "")},
          {"name", m.value("name", "")},
          {"bytes", m.value("bytes", (uint64_t)0)},
          {"steps", m.value("steps", -1)},
          {"cfg", m.value("cfg", -1.0)},
          {"sampler", m.value("sampler", "")},
          {"loaded", live && m.value("id", "") == active},
      });
    }
    res.status = 200;
    res.set_content(nlohmann::json{{"object", "list"},
                                   {"active", active.empty()
                                                  ? nlohmann::json(nullptr)
                                                  : nlohmann::json(active)},
                                   {"data", data}}
                        .dump(),
                   "application/json");
    done("image_models", 200);
    return;
  }
  // Ранний гейт доустановки: генерация без движка — честный 400 с
  // подсказкой, будить нечего (image_load всё равно отказал бы на первой
  // ступени). Селектор выше (GET /v1/images/models) работает и без движка —
  // каталог привязок живёт на диске.
  if (req.method == "POST" && !sup::image_engine_found()) {
    done("bad_model", 400);
    json_error(res, 400, tr("движок sd-server не установлен — установите: "
                            "lhctl engine install sd"));
    return;
  }
  // Поле «model» из запроса — селектор клиента работает: какая модель
  // попросили, такая и будет загружена (рантайм-смена за секунды). Пусто —
  // автостарт по image-model из конфига. Ребёнок «model» игнорирует
  // (value()-парсер), так что тело едет дальше как есть. Парсим ДО гейтов:
  // edits-гейт решает по целевой модели до того, как селектор её разбудит.
  std::string want_model;
  try {
    if (!req.body.empty()) {
      auto j = nlohmann::json::parse(req.body);
      if (j.is_object() && j.contains("model") && j["model"].is_string())
        want_model = j["model"].get<std::string>();
    }
  } catch (...) { // не JSON — multipart, модель ищем среди частей
  }
  if (want_model.empty())
    for (const auto& [k, f] : req.files)
      if (f.name == "model") { want_model = f.content; break; }
  // Нормализация ОДИН раз, до всех гейтов: /v1/models выдаёт художников с
  // префиксом «img-», и префиксованное имя обязано приниматься селектором
  // как есть (аудит 30.11, Д2 — сырая строка доезжала до сверки с каталогом
  // и отстреливалась «нет в каталоге»). Все потребители ниже — charset-гейт,
  // гейты готовности, image_load/image_upstream и ретрай-селектор (pass->
  // model) — видят канонический id.
  if (!want_model.empty()) want_model = sup::image_canonical_id(want_model);

  // Гейт тела: не-JSON POST-тело до ребёнка не доезжает. Раньше «не разобрать
  // как JSON» молча считалось multipart и форвардилось как есть; теперь —
  // честный 400 на прокси. (Инцидент 09.11: sd-server падал 134-м на тестовой
  // генерации; ребёнок json-исключения ловит, но мусор наружу больше не едет
  // вовсе — поведение ребёнка на неожиданные тела не часть контракта.)
  if (req.method == "POST" && !req.body.empty() && req.files.empty()) {
    try {
      nlohmann::json::parse(req.body);
    } catch (...) {
      done("bad_body", 400);
      json_error(res, 400, tr("тело запроса не разбирается как JSON"));
      return;
    }
  }

  // Готовность модели к заведомо неподъёмным запросам решается ДО селектора:
  // модель не будится, клиент получает честный 400.
  //
  // (1) Требуемый рецептом слот без файла — отказ ЛЮБОЙ генерации при
  //     загрузке (moss-image без токенизатора: «requires the official
  //     Qwen3.5 tokenizer.json»). Источник — required_slots/slots статуса.
  // (2) /v1/images/edits требует фичу «ref_images». Рецепты это заявляют
  //     явно (flux2/flux3 — есть, z-image — нет), но апстрим принимает реф
  //     без проверки фичи и падает на GGML_ASSERT в z_image.hpp:808 —
  //     SIGABRT всего ребёнка (инцидент 09.11: тестовый edits уронил
  //     sd-server дважды). Второй заведомый отказ — фича есть, но
  //     рецептурный слот llm_vision не скачан (qwen-image-2.1: энкодер
  //     отдельный GGUF без проектора refs не ест).
  if (req.path == "/v1/images/generations" || req.path == "/v1/images/edits") {
    const nlohmann::json st = sup::image_status_json();
    const std::string target = image_gate_target(st, want_model);
    const nlohmann::json* card =
        target.empty() ? nullptr : image_model_card(st, target);
    if (card) {
      std::string missing;
      if (image_model_missing_required(*card, missing)) {
        done("bad_model", 400);
        json_error(res, 400, tr("модель «") + target + tr("»: не скачан слот «") +
                                 missing + tr("» — lhctl image pull ") + target);
        return;
      }
    }
    if (req.path == "/v1/images/edits" && card) {
      if (!image_model_takes_refs(st, target)) {
        done("bad_model", 400);
        json_error(res, 400, tr("модель «") + target +
                                  tr("» не поддерживает редактирование по "
                                     "изображению (в рецепте нет ref_images) — "
                                     "текст-в-картинку: /v1/images/generations"));
        return;
      }
      if (image_edit_needs_projector(*card)) {
        done("bad_model", 400);
        json_error(res, 400, tr("модель «") + target +
                                  tr("» умеет редактирование, но vision-проектор "
                                     "не скачан — lhctl image pull ") +
                                  target +
                                  tr("; текст-в-картинку: /v1/images/generations"));
        return;
      }
    }
  }
  {
    if (!want_model.empty()) {
      // id едет в журнал/ошибки — тот же charset, что принимает каталог.
      for (unsigned char ch : want_model) {
        if (!isalnum(ch) && ch != '-' && ch != '_' && ch != '.') {
          done("bad_model", 400);
          json_error(res, 400, tr("id модели — [A-Za-z0-9._-], а не «") + want_model + "»");
          return;
        }
      }
      bool known = false;
      // Именованная локальная: «for (auto& m : f()["models"])» висит на
      // временном json — временный умирает до первой итерации.
      const nlohmann::json st = sup::image_status_json();
      for (const auto& m : st["models"])
        if (m.value("id", "") == want_model) { known = true; break; }
      if (!known) {
        done("bad_model", 400);
        json_error(res, 400, tr("в каталоге image-моделей нет «") + want_model +
                                  tr("» — список: lhctl image"));
        return;
      }
      std::string lerr;
      if (!sup::image_load(want_model, lerr)) {
        done("image_unavailable", 503);
        json_error(res, 503, tr("image engine unavailable: ") + lerr);
        return;
      }
      sup::image_touch();
    }
  }
  int port = 0;
  std::string err;
  if (!sup::image_upstream(port, err, want_model)) {
    done("image_unavailable", 503);
    json_error(res, 503, tr("image engine unavailable: ") + err);
    return;
  }
  sup::image_touch();
  auto busy = std::make_shared<sup::ImageBusy>();
  auto chan = std::make_shared<Chan>();
  auto dead = std::make_shared<std::atomic<bool>>(false);
  auto up = std::make_shared<Upstream>();
  auto pass = std::make_shared<Pass>();
  pass->method = req.method;
  pass->target = req.target;
  pass->body = req.body;
  pass->ctype = req.get_header_value("Content-Type");
  // httplib на сервере разбирает multipart в req.files — req.body остаётся
  // пустым (read_content_core). Для сырого форварда собираем тело обратно:
  // /v1/images/edits sd-server ждёт multipart (замер 08.11: форвард с пустым
  // телом давал бессмысленный 400 «prompt required» от ребёнка).
  if (pass->body.empty() && !req.files.empty()) {
    std::string boundary = httplib::detail::make_multipart_data_boundary();
    httplib::MultipartFormDataItems items;
    for (const auto& [k, f] : req.files)
      items.push_back({f.name, f.content, f.filename, f.content_type});
    pass->body = httplib::detail::serialize_multipart_formdata(items, boundary);
    pass->ctype = httplib::detail::serialize_multipart_formdata_get_content_type(boundary);
  }
  pass->accept = req.get_header_value("Accept");
  pass->model = want_model; // селектор для image-ретрая (та же модель/карта)
  pass->port = port;
  pass->image = true;
  // The worker survives handle (detach): the generation continues even if the
  // client leaves, ImageBusy lives until the forward completes.
  sup::track_background(
      [pass, chan, dead, up, rq, busy] { forward_worker(pass, chan, dead, up, rq); });
  stream_reply(res, up, chan, dead, /*busy_model=*/nullptr, done, {},
               req.connection_alive, pass);
}

void handle(const httplib::Request& req, httplib::Response& res) {
  auto rq = std::make_shared<Rq>();
  auto done = make_done(metrics::endpoint_of(req.target), rq);

  if (!check_auth(req, res, done)) return;

  // Allow-list поверхности: наружу — только OpenAI-фасад /v1* и /health,
  // методы GET/POST. Прокси подставляет ребёнку его собственный --api-key,
  // поэтому прежний проброс «любой путь любым методом» превращал владение
  // /v1-токеном во владение всем API llama-server: админские /models/load и
  // /models/unload, /props (пути и конфигурация), /slots — всё в обход
  // занятости, гейтов и учёта llmhost. Граница префикса строгая: «/v1» или
  // «/v1/…»; «/v1xyz» не пропускаем.
  {
    const std::string_view target = req.target;
    const std::string_view path = target.substr(0, target.find('?'));
    const bool v1 = path == "/v1" ||
                    (path.size() > 3 && path.substr(0, 3) == "/v1" && path[3] == '/');
    // Image-маршруты — те же два семейства, что у sd-server (OpenAI images +
    // его нативные API), граница префикса строгая, как у /v1.
    auto prefix = [&path](std::string_view p) {
      return path == p || (path.size() > p.size() && path.substr(0, p.size()) == p &&
                           path[p.size()] == '/');
    };
    const bool image_family =
        prefix("/v1/images") || prefix("/sdapi/v1") || prefix("/sdcpp/v1");
    const bool ok_path = v1 || image_family || path == "/health";
    const bool ok_method = req.method == "GET" || req.method == "POST";
    if (!ok_path || !ok_method) {
      done("not_found", 404);
      json_error(res, 404,
                 tr("на OpenAI-порту доступны только /v1/* (GET/POST) и /health"));
      return;
    }
    if (image_family) return handle_image(req, res, done, rq);
  }

  if (handle_harness_get(req, res, done)) return;

  // Подставить «model», если клиент не назвал внятную модель, и пометить
  // занятость модели — сторож простоя не выгрузит её посреди ответа.
  std::string body, model_id;
  int up_port = 0;
  std::string up_key;
  std::string note; // диагноз деградации слота — на ответе чата (см. stream_reply)
  std::shared_ptr<sup::BusyModel> busy_model;
  if (!resolve_and_wake(req, res, done, rq, body, model_id, up_port, up_key,
                        busy_model, &note))
    return;

  // Отмена во время будилки (модель грузилась до 300 с): клиент ушёл —
  // форвард не начинаем. Модель остаётся резидентом (штатно), занятость
  // снимет деструктор busy_model при выходе.
  if (req.connection_alive && !req.connection_alive()) {
    logf("proxy: %s %s — клиент оборвал соединение при будилке «%s»",
         req.method.c_str(), req.target.c_str(), model_id.c_str());
    done("client_gone", 499);
    res.status = 499; // сокет мёртв — запись до клиента не дойдёт
    return;
  }

  sup::touch_model(model_id);

  auto chan = std::make_shared<Chan>();
  auto dead = std::make_shared<std::atomic<bool>>(false);
  auto up = std::make_shared<Upstream>();

  auto pass = std::make_shared<Pass>();
  pass->method = req.method;
  pass->target = req.target;
  pass->body = body;
  pass->ctype = req.get_header_value("Content-Type");
  pass->accept = req.get_header_value("Accept");
  pass->model = model_id;
  pass->port = up_port;
  pass->key = up_key;
  if (rq->family) {
    pass->family = true;
    pass->family_desc = rq->family_desc;
    pass->family_path = rq->family_path;
  }
  pass->pipe = rq->pipe; // пайповый бэкенд семьи; пустой — HTTP-ребёнок

  // Воркер переживает handle (detach): клиент может уйти посреди генерации,
  // а заголовочный таймаут — вернуть handler раньше ответа upstream. Бэкенд
  // один на запрос: HTTP-ребёнок (llama-server, семья без пайпов) или пайповый
  // движок — оба по одному контракту Pass → Chan/Upstream, отдача общая.
  // Пайповый бэкенд держит и занятость модели: воркер переживёт отдачу (отмена,
  // срок) и должен отпустить её последним.
  if (pass->pipe)
    sup::track_background([pass, chan, dead, up, rq, busy_model] {
      pipe_forward_worker(pass, chan, dead, up, rq, busy_model);
    });
  else
    sup::track_background(
        [pass, chan, dead, up, rq] { forward_worker(pass, chan, dead, up, rq); });

  stream_reply(res, up, chan, dead, busy_model, done, note, req.connection_alive,
               pass);
}

std::shared_ptr<httplib::Server> g_svr;
std::thread g_thr;

} // namespace

bool start(int port, const std::string& bind) {
  g_svr = std::make_shared<httplib::Server>();
  auto svr = g_svr;
  // Пул обработчиков по умолчанию = hardware_concurrency−1: живой SSE-стрим
  // и ожидание будилки (до 300 с) держат воркер целиком, и восемь параллельных
  // «спящих» запросов голодали бы весь порт. Явный пул шире — очереди задач
  // httplib с ограничением не имеет, поэтому потолок именно за воркерами.
  svr->new_task_queue = [] { return new httplib::ThreadPool(256); };
  svr->set_payload_max_length(256 * 1024 * 1024); // длинные промпты и вложения
  // Явные лимиты: локальный хулиган не должен вешать потоки вечным чтением
  // запроса. Запись — щедро (SSE-генерация думает минутами до первого токена),
  // чтение — 30 с на порцию данных с лихвой хватает любому живому клиенту.
  svr->set_read_timeout(30, 0);
  svr->set_write_timeout(600, 0);
  auto handler = [](const httplib::Request& req, httplib::Response& res) {
    std::string origin = req.get_header_value("Origin");
    bool allow_cors = !origin.empty() &&
                      trusted_origin(origin, config::current().cors_origins);
    try {
      if (req.method == "OPTIONS" && req.has_header("Origin")) {
        // Preflight браузера: Authorization браузер не шлёт — проверку токена и
        // ход в роутер пропускаем. CORS-заголовки ставим сами: поведение тонкого
        // слоя не зависит от версии роутера. Allow-Origin здесь НЕ ставим:
        // общий хвост ниже ставит его на каждый доверенный ответ, а set_header
        // httplib добавляет второе значение, не перезаписывая первое — дубль
        // браузер отвергает целиком («contains multiple values»), preflight
        // падает, и настоящий запрос к модели так и не уходит.
        res.status = 204;
        if (allow_cors) {
          std::string hdrs = req.get_header_value("Access-Control-Request-Headers");
          res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
          res.set_header("Access-Control-Allow-Headers",
                         hdrs.empty() ? "Authorization, Content-Type" : hdrs);
          res.set_header("Access-Control-Max-Age", "86400");
        }
      } else {
        handle(req, res);
      }
    } catch (const std::exception& e) {
      // Исключение — в журнал (там разберутся), клиенту — общая фраза:
      // text исключений может содержать фрагменты путей и разбора.
      logf("proxy: %s %s — внутренняя ошибка: %s", req.method.c_str(),
           req.target.c_str(), e.what());
      json_error(res, 500, tr("внутренняя ошибка — подробности в журнале демона"));
    }
    // CORS-эхо Origin на любом ответе — но только доверенному источнику
    // (localhost/127.0.0.1 и явный список из конфига): посторонний сайт в
    // браузере ответ прочесть не должен, даже при выключенной авторизации.
    if (allow_cors) {
      res.set_header("Access-Control-Allow-Origin", origin);
      res.set_header("Vary", "Origin");
    }
  };
  // Любой путь и метод уходит в llama-server.
  svr->Get(".*", handler);
  svr->Post(".*", handler);
  svr->Put(".*", handler);
  svr->Delete(".*", handler);
  svr->Options(".*", handler);

  // Результат bind — наружу, синхронно: занятый порт не должен оставлять
  // полуживой демон (процесс жив, OpenAI endpoint мёртв) — старт обязан
  // отказать.
  std::promise<bool> bound;
  g_thr = std::thread([svr, port, bind, &bound]() {
    if (!svr->bind_to_port(bind, port)) {
      logf("proxy: %s:%d занят — OpenAI endpoint не поднят", bind.c_str(), port);
      bound.set_value(false);
      return;
    }
    logf("proxy: слушаю %s:%d", bind.c_str(), port);
    bound.set_value(true);
    svr->listen_after_bind();
  });
  return bound.get_future().get();
}

void stop() {
  if (g_svr) g_svr->stop();
  if (g_thr.joinable()) g_thr.join();
  g_svr.reset();
}

} // namespace lh::proxy
