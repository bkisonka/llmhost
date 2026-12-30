// Юнит-тесты family_pipes: драйвер пайп-протокола против стаба движка
// (tests/pipe_engine_stub.py). Готовность, генерация, ERR/смерть/таймауты
// (активный и стоящий в очереди), STOP, FIFO, INFO-факты, метрика running,
// уход клиента по пробе сокета (активный — STOP, очередник — снят с очереди),
// строки протокола вне разбора (журнал только для неизвестных).
// LH_DATA_DIR ставит себе сам (mkdtemp): logf насоса без него идёт в журнал
// рабочего сервера.
#include "family_pipes.h"

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "util.h"

namespace {

std::string stub_path() {
  // tests/ копируется в build; стаб — рядом с тестом или в дереве исходников.
  namespace fs = std::filesystem;
  for (const char* p : {"tests/pipe_engine_stub.py", "../tests/pipe_engine_stub.py",
                        "../../tests/pipe_engine_stub.py"}) {
    if (fs::exists(p)) return fs::absolute(p).string();
  }
  return {};
}

// Спавн стаба в пайповом режиме + привязка драйвера. Child живёт у
// вызывающего (владелец процесса — слот), движок — невладеющий драйвер.
bool start_stub(lh::proc::Child& child, lh::fpipe::Engine& e,
                const char* env_key = nullptr, const char* env_val = nullptr,
                int timeout = 15000, std::string* err = nullptr) {
  std::string sp = stub_path();
  if (sp.empty()) return false;
  std::vector<std::pair<std::string, std::string>> env;
  env.push_back({"PYTHONUNBUFFERED", "1"});
  if (env_key) env.push_back({env_key, env_val});
  std::string py = "/usr/bin/python3";
  if (!std::filesystem::exists(py)) py = "python3"; // у кого PATH-резолв есть
  if (!child.start_pipes(py, {sp, "--max-context", "123456"}, env)) return false;
  std::string e2;
  bool ok = e.attach(&child, timeout, e2);
  if (err) *err = e2;
  return ok;
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

int main() {
  char tmpl[] = "/tmp/lh-family-pipes-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  // app_dir снимает окружение на первом вызове — переменная раньше всего:
  // без неё строки насоса («fpipe: …», по 15 на прогон) ложились в log.txt
  // рабочего сервера.
  setenv("LH_DATA_DIR", dir, 1);

  // Готовность, контекст, INFO-факты, генерация с дельтами.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, nullptr, nullptr, 15000, &err) || (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    assert(e.ready());
    assert(e.ctx() == 123456);
    assert(e.info().count("quant") && e.info().at("quant") == "stub");

    int deltas = 0;
    std::string acc;
    lh::fpipe::Reply r;
    std::string gerr;
    bool ok = e.generate("привя мир", 16, {}, [&](const std::string& d) {
                  ++deltas;
                  acc += d;
                  return true;
                }, 10000, r, gerr);
    assert(ok || (std::fprintf(stderr, "generate: %s\n", gerr.c_str()), false));
    assert(r.ok());
    assert(r.finish == "stop");
    assert(r.prompt > 0);
    assert(r.text == acc && !r.text.empty()); // дельты — тот же текст
    assert(r.text == "привя мир");            // стаб эхом возвращает промпт
    assert(e.running() == 0);
    child.stop_tree();
    e.stop_streams();
  }

  // T2/T3-протокол: стаб с LH_STUB_TOOLS едет кадры вызова TCS/TCA/TCD —
  // драйвер разбирает их в Reply.tools (id/name, куски аргументов одной
  // конкатенацией), текст ответа кадры не пачкают, движок жив и отвечает.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_TOOLS", "1", 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    assert(e.ready());
    int deltas = 0;
    std::string acc;
    int tool_starts = 0, tool_pieces = 0;
    std::string tool_acc;
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("привя мир", 16, {}, [&](const std::string& d) {
                ++deltas;
                acc += d;
                return true;
            }, nullptr,
            [&](size_t index, const lh::fpipe::ToolCall& c, bool start,
                std::string_view piece) {
              assert(index == 0);
              if (start) {
                ++tool_starts;
                assert(c.id == "call_1" && c.name == "get_weather");
              } else {
                ++tool_pieces;
                tool_acc += std::string(piece);
              }
              return true;
            },
            10000, r, gerr) ||
           (std::fprintf(stderr, "generate с TCS/TCA/TCD: %s\n", gerr.c_str()), false));
    assert(r.ok() && r.finish == "stop");
    assert(r.text == "привя мир");   // кадры вызова в текст ответа не едут
    assert(acc == r.text);
    assert(r.tools.size() == 1);
    assert(r.tools[0].id == "call_1" && r.tools[0].name == "get_weather");
    assert(r.tools[0].arguments == "{\"city\": \"Москва\"}");
    assert(tool_acc == r.tools[0].arguments && tool_starts == 1 && tool_pieces == 2);
    assert(e.running() == 0);
    child.stop_tree();
    e.stop_streams();
  }

  // Кадр ERR — отказ движка на запрос («вызов — инструмент запроса»): Reply
  // несёт текст кадра без «ERR », род — первое слово до пробела, двоеточие
  // входит (прокси узнаёт отказ сравнением с «tool_call:»). Движок жив —
  // следующий запрос обслуживается.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    const char* refusal = "tool_call: the model named a tool the request does not offer: web_search";
    assert(start_stub(child, e, "LH_STUB_ERR_ONCE", refusal, 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    lh::fpipe::Reply r;
    std::string gerr;
    assert(!e.generate("привя мир", 16, {}, nullptr, 10000, r, gerr));
    assert(!r.ok() && r.err == refusal);
    assert((r.err_kind == "tool_call:") ||
           (std::fprintf(stderr, "род отказа: <%s>\n", r.err_kind.c_str()), false));
    lh::fpipe::Reply r2;
    assert(e.generate("привя мир", 16, {}, nullptr, 10000, r2, gerr) ||
           (std::fprintf(stderr, "generate после ERR: %s\n", gerr.c_str()), false));
    assert(r2.ok() && r2.text == "привя мир");
    assert(e.running() == 0);
    child.stop_tree();
    e.stop_streams();
  }

  // Обрыв вызова капом (LH_STUB_TOOLS_CUT): TCS+TCA без TCD, finish length —
  // срезанный вызов в итоговом Reply.tools не попадает (паритет питона).
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_TOOLS_CUT", "1", 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    assert(e.ready());
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("привя мир", 16, {}, nullptr, 10000, r, gerr));
    assert(r.ok() && r.finish == "length");
    assert(r.tools.empty());
    assert(r.call_truncated);   // факт обрыва — клиенту нотой, не тишиной
    child.stop_tree();
    e.stop_streams();
  }

  // Кривой кадр (аудит 25.12): гигантский nbytes и нечисловой заголовок —
  // диалог умирает с честной причиной, демон-процесс жив, следующая привязка
  // к тому же ребёнку работает (слот самовосстанавливается respawn'ом).
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_BADFRAME", "huge", 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    assert(e.ready());
    lh::fpipe::Reply r;
    std::string gerr;
    assert(!e.generate("привя мир", 16, {}, nullptr, 10000, r, gerr));
    assert(r.err.find("потолка 16 МиБ") != std::string::npos ||
           (std::fprintf(stderr, "huge: %s\n", r.err.c_str()), false));
    assert(!e.ready());   // диалог мёртв; ребёнок жив — его остановит respawn слота

    // Самовосстановление слота = respawn: свежий спавн работает, процесс
    // демона цел (тест дошёл до этой строки).
    child.stop_tree();
    e.stop_streams();
    lh::proc::Child child2;
    lh::fpipe::Engine e2;
    assert(start_stub(child2, e2, nullptr, nullptr, 15000, &err) ||
           (std::fprintf(stderr, "respawn: %s\n", err.c_str()), false));
    lh::fpipe::Reply r2;
    assert(e2.generate("привя мир", 16, {}, nullptr, 10000, r2, gerr));
    assert(r2.ok() && r2.text == "привя мир");
    child2.stop_tree();
    e2.stop_streams();
  }
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_BADFRAME", "abc", 15000, &err));
    assert(e.ready());
    lh::fpipe::Reply r;
    std::string gerr;
    assert(!e.generate("привя мир", 16, {}, nullptr, 10000, r, gerr));
    assert(r.err.find("кривой заголовок") != std::string::npos ||
           (std::fprintf(stderr, "abc: %s\n", r.err.c_str()), false));
    child.stop_tree();
    e.stop_streams();
  }

  // Токен протокола (план token-плана): стаб печатает protocol=2 — привязка
  // ок; чужой мажор — честный отказ attach; отсутствие токена — protocol=0,
  // принимается по политике.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, nullptr, nullptr, 15000, &err));
    assert(e.ready());
    assert(e.protocol() == 2);
    child.stop_tree();
    e.stop_streams();
  }
  {
    // Чужой мажор: спавн вручную — attach обязан отказать с причиной.
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    std::string sp = stub_path();
    assert(!sp.empty());
    if (!child.start_pipes("/usr/bin/python3",
                           {sp, "--max-context", "123456"},
                           {{"PYTHONUNBUFFERED", "1"}, {"LH_STUB_PROTOCOL", "7"}}))
      assert(false && "спавн стаба не удался");
    assert(!e.attach(&child, 15000, err) ||
           (std::fprintf(stderr, "чужой мажор принят: %s\n", err.c_str()), false));
    assert(err.find("протоколом 7") != std::string::npos ||
           (std::fprintf(stderr, "чужой мажор: %s\n", err.c_str()), false));
    assert(e.protocol() == 7);   // факт прочитан — отказ из-за гейта
    child.stop_tree();
    e.stop_streams();
  }
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_NOTOKEN", "1", 15000, &err));
    assert(e.ready() && e.protocol() == 0);
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("привя мир", 16, {}, nullptr, 10000, r, gerr));
    assert(r.ok() && r.text == "привя мир");
    child.stop_tree();
    e.stop_streams();
  }

  // Очередь FIFO: два запроса подряд — оба отвечают, порядок ответов стабилен.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e));
    lh::fpipe::Reply a, b;
    std::string g1, g2;
    assert(e.generate("первый", 8, {}, {}, 10000, a, g1));
    assert(e.generate("второй", 8, {}, {}, 10000, b, g2));
    assert(a.text == "первый" && b.text == "второй");
    child.stop_tree();
    e.stop_streams();
  }

  // Ключи kwargs едут в GENT: стаб с LH_STUB_TEXT отвечает константой —
  // убеждаемся, что дельты доезжают и при on_delta=nullptr (без SSE).
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_TEXT", "готовый ответ"));
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("x", 8, {{"temperature", "0.5"}}, nullptr, 10000, r, gerr));
    assert((r.ok() && r.text == "готовый ответ") || (std::fprintf(stderr, "отладка: ok=%d text=<%s> err=<%s> kind=<%s> finish=<%s> журнал=<%s>\n", (int)r.ok(), r.text.c_str(), r.err.c_str(), r.err_kind.c_str(), r.finish.c_str(), e.log_tail().c_str()), false));
    child.stop_tree();
    e.stop_streams();
  }

  // Смерть движка до READY — отказ с причиной.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(!start_stub(child, e, "LH_STUB_FAIL", "1", 15000, &err));
    child.stop_tree();
    assert(err.find("умер") != std::string::npos || err.find("READY") != std::string::npos);
  }

  // Таймаут: LH_STUB_SLOW тянет дольше потолка — отказ с timeout и cancel.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_SLOW", "1"));
    lh::fpipe::Reply r;
    std::string gerr;
    assert(!e.generate("медленно", 8, {}, {}, 500, r, gerr));
    assert(r.err_kind == "timeout" && r.finish == "cancel");
    child.stop_tree();
    e.stop_streams();
  }

  // Таймаут задачи, ещё стоящей в очереди (время жизни задачи — находка
  // 25.12 при перепроверке detach-потока): стековая задача умирала раньше,
  // чем насос и писатель отпускали её указатель. Теперь задача в куче; истёк
  // в очереди — снимается, к движку не едет; драйвер жив и дальше отвечает.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_SLOW", "3", 15000, &err));
    lh::fpipe::Reply a, b;
    std::string g1, g2;
    std::thread ta([&] {
      assert(e.generate("медленно", 8, {}, nullptr, 8000, a, g1));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // Первый — активный (писатель уже записал его), второй ждёт в очереди
    // и успевает истечь: снят с очереди, STOP не нужен.
    assert(!e.generate("очередник", 8, {}, nullptr, 500, b, g2));
    assert(b.err_kind == "timeout" && b.finish == "cancel");
    ta.join();
    assert(a.ok() && a.text == "медленно");
    // Очередник к движку не уехал: стаб получил один GENT (INFO-факт gent
    // едет до DONE — на момент пробуждения A счётчик уже виден).
    assert(e.info().count("gent") && e.info().at("gent") == "1" ||
           (std::fprintf(stderr, "gent после A: %s\n", e.info().count("gent") ? e.info().at("gent").c_str() : "нет"), false));
    lh::fpipe::Reply c;
    std::string g3;
    assert(e.generate("третий", 8, {}, nullptr, 8000, c, g3));
    assert(c.ok() && c.text == "третий" && e.running() == 0);
    assert(e.info().at("gent") == "2");   // A и C; очередник не доехал
    child.stop_tree();
    e.stop_streams();
  }

  // Смерть движка посреди жизни: generate получает engine_died.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_TEXT", "вот ответ"));
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("ок", 4, {}, nullptr, 10000, r, gerr));
    // Грубый обрыв: SIGKILL дереву.
    std::system(("kill -9 " + std::to_string((long long)e.pid())).c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    assert(!e.alive());
    assert(!e.ready());
    assert(!e.generate("после смерти", 4, {}, nullptr, 5000, r, gerr));
    assert(!r.ok());
    child.stop_tree();
    e.stop_streams();
  }

  // Клиент ушёл, пока его запрос активен (проба живости — путь llama-server):
  // отказ client_gone, finish cancel; запрос снят сразу, не дожидаясь ответа
  // стаба; движку ушёл STOP; движок жив и отвечает дальше.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_SLOW", "3", 15000, &err));
    const auto t0 = std::chrono::steady_clock::now();
    // Проба сокета: 300 мс клиент жив, затем — ушёл
    const lh::fpipe::Alive alive = [t0] {
      return std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300);
    };
    lh::fpipe::Reply r;
    std::string gerr;
    assert(!e.generate("медленно", 8, {}, nullptr, 8000, r, gerr, alive));
    assert(r.err_kind == "client_gone" && r.finish == "cancel");
    // Снят через один срез опроса — раньше, чем стаб успел бы ответить (3 с)
    assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    assert(e.ready());
    lh::fpipe::Reply r2;
    assert(e.generate("после", 8, {}, nullptr, 8000, r2, gerr) ||
           (std::fprintf(stderr, "generate после client_gone: %s\n", gerr.c_str()), false));
    assert(r2.ok() && r2.text == "после");
    assert(e.running() == 0);
    // STOP движку ушёл. Не ровно один: поздний кадр снятой задачи повторяет
    // STOP до её DONE (идиома насоса — как у ухода по колбэку и у таймаута);
    // повтор пишется раньше DONE, то есть раньше следующего запроса писателя.
    assert(e.info().count("stop") && std::stoll(e.info().at("stop")) >= 1 ||
           (std::fprintf(stderr, "stop после активного: %s\n",
                         e.info().count("stop") ? e.info().at("stop").c_str() : "нет"), false));
    child.stop_tree();
    e.stop_streams();
  }

  // Клиент ушёл, пока его запрос ждал в очереди за чужим активным: снят с
  // очереди — к движку не поехал, STOP не ушёл, чужой активный дожил до
  // своего ответа (отмена очередника не задевает активный).
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_SLOW", "3", 15000, &err));
    lh::fpipe::Reply a, b;
    std::string g1, g2;
    std::thread ta([&] {
      assert(e.generate("медленно", 8, {}, nullptr, 8000, a, g1));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // A взят писателем; B встаёт в очередь, и его клиент уже ушёл
    assert(!e.generate("очередник", 8, {}, nullptr, 8000, b, g2, [] { return false; }));
    assert(b.err_kind == "client_gone" && b.finish == "cancel");
    assert(e.running() == 1);   // остался только активный A
    ta.join();
    assert(a.ok() && a.text == "медленно");
    assert(!e.info().count("stop"));   // STOP не было: A дожил до своего DONE
    assert(e.info().at("gent") == "1");
    lh::fpipe::Reply c;
    std::string g3;
    assert(e.generate("третий", 8, {}, nullptr, 8000, c, g3));
    assert(c.ok() && c.text == "третий" && e.running() == 0);
    assert(e.info().at("gent") == "2" && !e.info().count("stop"));
    child.stop_tree();
    e.stop_streams();
  }

  // usage подробностей (паритет api/openai.py): 8-е число DONE — промпт-токены
  // из кэша разговора; токены запусков декода, чей текст ушёл кадром RTT, —
  // счётчик размышления (строки T перед кадром).
  {
    setenv("LH_STUB_THINK", "1", 1);
    setenv("LH_STUB_REUSED", "12", 1);
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, nullptr, nullptr, 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("вопрос", 16, {}, nullptr, 10000, r, gerr) ||
           (std::fprintf(stderr, "generate think: %s\n", gerr.c_str()), false));
    assert((r.ok() && r.think && r.text == "ответ" && r.reasoning == "размыш" &&
            r.thinking == 3 && r.reused == 12 && r.produced == 5) ||
           (std::fprintf(stderr, "think: ok=%d think=%d text=<%s> reason=<%s> thinking=%lld reused=%lld\n",
                         (int)r.ok(), (int)r.think, r.text.c_str(), r.reasoning.c_str(), r.thinking, r.reused), false));
    child.stop_tree();
    e.stop_streams();
    unsetenv("LH_STUB_THINK");
    // Без размышления счётчик нулевой, кэш промпта — из DONE
    lh::fpipe::Engine e2;
    lh::proc::Child child2;
    assert(start_stub(child2, e2, "LH_STUB_TEXT", "готовый ответ", 15000, &err));
    lh::fpipe::Reply r2;
    assert(e2.generate("x", 8, {}, nullptr, 10000, r2, gerr));
    assert((r2.ok() && r2.text == "готовый ответ" && r2.thinking == 0 && r2.reused == 12) ||
           (std::fprintf(stderr, "no think: text=<%s> thinking=%lld reused=%lld\n", r2.text.c_str(), r2.thinking, r2.reused), false));
    child2.stop_tree();
    e2.stop_streams();
    unsetenv("LH_STUB_REUSED");
  }

  // Принудительная выгрузка занятого резидента (POST /v0/unload с force):
  // cancel_all снимает все живые запросы разом — эпилог ухода клиента:
  // активный получает STOP и закрывается своим DONE, очередник уходит из
  // очереди без STOP; каждому — err_kind «unloaded», finish cancel; движок
  // жив, и следующие запросы обслуживаются.
  {
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_SLOW", "3", 15000, &err));
    lh::fpipe::Reply a, b;
    std::string g1, g2;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread ta([&] {
      assert(!e.generate("активный", 8, {}, nullptr, 8000, a, g1));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::thread tb([&] {
      assert(!e.generate("очередник", 8, {}, nullptr, 8000, b, g2));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    assert(e.running() == 2);
    assert(e.cancel_all("unloaded", "модель выгружена принудительно") == 2);
    ta.join();
    tb.join();
    // Снято раньше, чем стаб успел бы ответить (3 с)
    assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    for (const lh::fpipe::Reply* r : {&a, &b}) {
      assert((r->err_kind == "unloaded" && r->finish == "cancel" &&
              r->err == "модель выгружена принудительно") ||
             (std::fprintf(stderr, "снятый запрос: kind=<%s> finish=<%s> err=<%s>\n",
                           r->err_kind.c_str(), r->finish.c_str(), r->err.c_str()), false));
    }
    // Активный закрыт своим DONE после STOP (тот же предел ожидания, что у
    // выгрузки), очередник до движка не доехал
    for (int i = 0; i < 100 && e.running() > 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    assert(e.ready() && e.running() == 0);
    assert((e.info().count("stop") && std::stoll(e.info().at("stop")) >= 1 &&
            e.info().at("gent") == "1") ||
           (std::fprintf(stderr, "после cancel_all: stop=%s gent=%s\n",
                         e.info().count("stop") ? e.info().at("stop").c_str() : "нет",
                         e.info().count("gent") ? e.info().at("gent").c_str() : "нет"), false));
    lh::fpipe::Reply c;
    std::string g3;
    assert(e.generate("после", 8, {}, nullptr, 8000, c, g3));
    assert(c.ok() && c.text == "после" && e.running() == 0);
    assert(e.info().at("gent") == "2");
    child.stop_tree();
    e.stop_streams();
  }

  // Строки движка, которые драйвер знает и не разбирает (список оракула —
  // process_lines.py: PROTOCOL_LINES и CONSOLE_LINES): «auto flags: …»,
  // «VIDEO off …», XSLOT — без строки в журнале (на каждой загрузке писалась
  // «неизвестная строка движка»); строка вне списка — по-прежнему журнал.
  {
    const std::string log = std::string(dir) + "/log.txt";
    std::filesystem::remove(log);
    lh::fpipe::Engine e;
    std::string err;
    lh::proc::Child child;
    assert(start_stub(child, e, "LH_STUB_NOISE", "1", 15000, &err) ||
           (std::fprintf(stderr, "старт стаба: %s\n", err.c_str()), false));
    assert(e.ready());
    lh::fpipe::Reply r;
    std::string gerr;
    assert(e.generate("шум", 8, {}, nullptr, 10000, r, gerr));
    assert(r.ok() && r.text == "шум");
    child.stop_tree();
    e.stop_streams(); // насос присоединён — все строки прочитаны и записаны
    const std::string text = read_file(log);
    assert(text.find("ZZZ") != std::string::npos ||
           (std::fprintf(stderr, "строка вне протокола не записана; журнал:\n%s\n", text.c_str()), false));
    for (const char* noise : {"auto flags:", "VIDEO off", "XSLOT"}) {
      const std::string needle = std::string("неизвестная строка движка: ") + noise;
      assert(text.find(needle) == std::string::npos ||
             (std::fprintf(stderr, "известная строка «%s» попала в журнал:\n%s\n", noise, text.c_str()), false));
    }
  }

  std::filesystem::remove_all(dir); // на будущее: тесты без следов
  std::fprintf(stderr, "family_pipes: все проверки прошли\n");
  return 0;
}
