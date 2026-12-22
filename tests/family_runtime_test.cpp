// Рантайм descriptor-семей (family_runtime.cpp): установка из готового архива
// (стадия-допрос, fail-closed на чужом пине/без бинарника), env sync (uv нет —
// честный отказ), скан/резолв/префиксы, гейджи фактов из Prometheus-текста.
// Супервизорные зависимости — стабами (слот-конвейер живьём не гоняется:
// ему нужны движок и карта — зона живой приёмки).
#include "family.h"
#include "family_runtime.h"
#include "modelreg.h"

#include <httplib.h>

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unistd.h>

using namespace lh::family_rt;

static void put(const std::string& path, const std::string& body) {
  std::ofstream f(path, std::ios::binary);
  f << body;
}

static std::string make_pkg(const std::string& root_dir, const std::string& pin,
                            bool with_bin = true) {
  const std::string root = root_dir + "/pkgroot/basalt-v" + pin;
  std::filesystem::remove_all(root_dir + "/pkgroot");
  std::filesystem::create_directories(root + "/bin");
  // «Бинарник» — скрипт: допрос версии исполняет его и читает первую строку.
  if (with_bin) {
    put(root + "/bin/basalt", "#!/bin/sh\necho v" + pin + "\n");
  }
  put(root + "/pyproject.toml", "[project]\nname = \"basalt\"\n");
  put(root + "/uv.lock", "");
  const std::string pkg = root_dir + "/pkg.tar.gz";
  std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " + root_dir + "/pkgroot " +
                    "basalt-v" + pin;
  assert(std::system(cmd.c_str()) == 0);
  return pkg;
}

// --- Фейковый ребёнок basalt (тест сам себе движок) ---------------------------
// bin/basalt — скрипт re-exec'ает этот же бинарник с --fake-child: контролы
// одного порта (/health /sleep /wake /v1/vram /v1/status /metrics). Сценарий
// юнит ведёт файлами в LH_DATA_DIR:
//   gate-wake-release    — /wake отвечает 200 только после него (держит будку);
//   vram-pending-release — /v1/status снимает pending резерва;
//   vram-error           — /v1/status показывает отказ движка;
//   vram-post-count      — счётчик POST /v1/vram (перепосылок быть не должно).
static int fake_child_main(int argc, char** argv) {
  // Допрос версии стадией установки: тот же ответ, что у релизного пина.
  for (int i = 2; i < argc; ++i)
    if (std::string(argv[i]) == "--version") {
      std::puts("v0.10.0");
      return 0;
    }
  const char* data = std::getenv("LH_DATA_DIR");
  int port = 0;
  for (int i = 2; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--port") port = std::atoi(argv[i + 1]);
  if (port <= 0 || !data) return 3;
  const std::string dir = data;
  httplib::Server svr;
  svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content(R"({"loaded": true})", "application/json");
  });
  svr.Post("/sleep", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("{}", "application/json");
  });
  svr.Post("/wake", [dir](const httplib::Request&, httplib::Response& res) {
    const std::string gate = dir + "/gate-wake-release";
    for (int i = 0; i < 400 && !std::filesystem::exists(gate); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    res.set_content("{}", "application/json");
  });
  svr.Post("/v1/vram", [dir](const httplib::Request&, httplib::Response& res) {
    int n = 0;
    std::ifstream(dir + "/vram-post-count") >> n;
    std::ofstream(dir + "/vram-post-count") << n + 1;
    res.status = 202;
    res.set_content(R"({"pending": true})", "application/json");
  });
  svr.Get("/v1/status", [dir](const httplib::Request&, httplib::Response& res) {
    if (std::filesystem::exists(dir + "/vram-error")) {
      res.set_content(R"({"vram": {"pending": null, "error": "no space"}})",
                      "application/json");
    } else if (std::filesystem::exists(dir + "/vram-pending-release")) {
      res.set_content(R"({"vram": {"pending": null}})", "application/json");
    } else {
      res.set_content(R"({"vram": {"pending": true}})", "application/json");
    }
  });
  svr.Get("/metrics", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("", "text/plain");
  });
  if (!svr.listen("127.0.0.1", port)) return 3;
  return 0;
}

int main(int argc, char** argv) {
  // Тест исполняется и как «движок basalt» (re-exec из bin/basalt скрипта).
  if (argc > 1 && std::string(argv[1]) == "--fake-child")
    return fake_child_main(argc, argv);

  char tmpl[] = "/tmp/lh-family-rt-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  // app_dir снимает окружение на первом вызове — переменная раньше всего.
  setenv("LH_DATA_DIR", dir, 1);

  const lh::family::FamilyDesc d = lh::family::basalt_desc();
  assert(d.id == "basalt" && d.uv_sync);

  // Решение тика простоя (Д1 аудита 21.12): срок ступени останова — время
  // СНА, не время от последнего запроса. Прежнее «простаивает 20 ≥ stop-min 5»
  // останавливало спящего на первом же тике — ступень сна не жила вовсе.
  {
    using lh::family_rt::idle_tick_decision;
    using lh::family_rt::IdleAction;
    const auto m = [](int n) { return std::chrono::minutes(n); };
    // Спит 2 мин, простаивает 20, stop-min 5 — никакого останова.
    assert(idle_tick_decision(false, true, m(20), m(2), 0, 5) == IdleAction::None);
    // Спит 6 мин при stop-min 5 — останов, журнал несёт фактические 6 мин.
    int slept = 0;
    assert(idle_tick_decision(false, true, m(20), m(6), 0, 5, &slept) ==
           IdleAction::Stop);
    assert(slept == 6);
    // Ровно на границе — останов.
    assert(idle_tick_decision(false, true, m(20), m(5), 0, 5, &slept) ==
           IdleAction::Stop);
    assert(slept == 5);
    // stop-min 0 — ступень выключена, сколько бы ни спал.
    assert(idle_tick_decision(false, true, m(600), m(600), 0, 0, &slept) ==
           IdleAction::None);
    assert(slept == 0);
    // Загруженный: простаивает 20 мин при idle-min 15 — сон.
    assert(idle_tick_decision(true, false, m(20), m(0), 15, 5) ==
           IdleAction::Sleep);
    // idle-min 0 — ступень сна выключена.
    assert(idle_tick_decision(true, false, m(600), m(0), 0, 5) ==
           IdleAction::None);
    // Прочие состояния (Loading/Error) — ничего.
    assert(idle_tick_decision(false, false, m(600), m(0), 15, 5) ==
           IdleAction::None);
  }


  // Свежий стенд: движка нет, пина нет, сборки манифеста не пусты (seed рядом
  // с тестовым бинарником? нет — манифест ищется рядом с ПРОГРАММОЙ: в тесте
  // exe_dir — каталог теста; копируем затравку туда сами).
  {
    // Затравка манифеста живёт рядом с бинарником демона; в тесте — рядом с
    // cwd (ctest: корень сборки) или уровнем выше (прямой запуск из tests/).
    std::string src = "manifest-basalt.json";
    if (!std::filesystem::exists(src)) src = "../manifest-basalt.json";
    std::filesystem::copy_file(src, lh::exe_dir() + "/manifest-basalt.json",
                               std::filesystem::copy_options::overwrite_existing);
  }
  assert(!installed(d));
  assert(manifest_builds(d).size() == 1);
  assert(manifest_builds(d)[0] == "linux-x64");

  // Установка из готового архива: стадия отчитывается тем же релизом →
  // promote → установлен; пин по допросу без ведущей v.
  std::string pkg = make_pkg(dir, "0.10.0");
  std::string err;
  assert(install_from_pkg(d, pkg, "0.10.0", err));
  assert(installed(d));
  assert(installed_pin(d) == "0.10.0");
  std::string st = status_json(d);
  assert(st.find("\"found\":true") != std::string::npos);
  assert(st.find("\"pin\":\"0.10.0\"") != std::string::npos);

  // env_sync: uv_sync дескриптора true — uv на стенде есть? Нет пути —
  // честный отказ с подсказкой. (uv в PATH мог бы и собрать окружение —
  // не полагаемся: ключ basalt-uv указывает на несуществующий бинарь.)
  put(std::string(dir) + "/llmhost.conf",
      "[general]\nbasalt-uv = /nonexistent/uv-for-test\n");
  assert(!env_sync(d, err));
  assert(err.find("uv") != std::string::npos);

  // Чужой пин стадии — отказ ДО promote: прежняя установка не тронута.
  std::string bad = make_pkg(dir, "9.9.9");
  assert(!install_from_pkg(d, bad, "0.10.0", err));
  assert(err.find("чужого релиза") != std::string::npos);
  assert(installed_pin(d) == "0.10.0");
  assert(!busy(d));

  // Архив без бинарника — отказ.
  {
    const std::string root = std::string(dir) + "/pkgroot/basalt-v0.10.0";
    std::filesystem::create_directories(root);
    put(root + "/pyproject.toml", "");
    const std::string nobin = std::string(dir) + "/nobin.tar.gz";
    std::string cmd = "/usr/bin/tar -czf " + nobin + " -C " + dir + "/pkgroot basalt-v0.10.0";
    assert(std::system(cmd.c_str()) == 0);
    // Пин тот же, но бинарника нет — отказ, прежняя установка жива.
    std::string noop = make_pkg(dir, "0.10.0", false);
    assert(!install_from_pkg(d, noop, "0.10.0", err));
    assert(installed_pin(d) == "0.10.0");
    (void)nobin;
  }

  // Скан/резолв/префиксы: пак в каталоге моделей (фиктивные байты — скан не
  // читает заголовок; факты/загрузку держит живая приёмка).
  {
    const std::string models = std::string(dir) + "/models/org/repo";
    std::filesystem::create_directories(models);
    put(models + "/Mini-01.basalt", "fake-header-bytes");
    put(models + "/Mini-02.basalt", "fake-part");
    auto list = scan_models(d);
    assert(list.size() == 1 && list[0].second == "Mini");
    assert(list[0].first.find("Mini-01.basalt") != std::string::npos);
    assert(resolve_model(d, "b-Mini") == list[0].first);
    assert(resolve_model(d, "Mini") == list[0].first);
    assert(resolve_model(d, "b-Чужой").empty());
    assert(canonical_id(d, "b-Mini") == "Mini");
    assert(canonical_id(d, "Mini") == "Mini");
    assert(prefixed_id(d, "Mini") == "b-Mini");
    // Реестр modelreg видит .basalt как семейную модель.
    auto reg = lh::modelreg::scan(models);
    bool seen = false;
    for (auto& m : reg)
      if (m.family == "basalt") {
        seen = true;
        assert(m.name == "Mini");
        assert(m.meta.n_layers == 0); // gguf-меты нет — факты через modelfacts
      }
    assert(seen);
  }

  // Гейджи фактов: Prometheus-текст с картой дескриптора (ярлыки съедаются
  // префиксным матчем строки целиком).
  {
    std::string prom = "# HELP ...\n"
                       "basalt_gpu_memory_used_bytes{gpu=\"0\"} 12345\n"
                       "basalt_gpu_memory_part_bytes{part=\"kv\"} 42\n"
                       "basalt_ram_experts_bytes 13\n"
                       "basalt_requests_running 2\n"
                       "llamacpp:tokens_predicted_total 99\n";
    lh::family_rt::GaugeFacts gf = gauge_facts(d, prom);
    assert(gf.have_kv && gf.kv_bytes == 42);
    assert(gf.have_experts && gf.experts_ram == 13);
    assert(gf.have_queue && gf.queue == 2);
  }

  // План пробы из хвоста вывода: последняя строка-объект побеждает, шум до
  // неё не мешает; мусор без объекта — честный отказ.
  {
    nlohmann::json plan;
    assert(!lh::family_rt::parse_plan_output("совсем не JSON", plan));
    assert(!lh::family_rt::parse_plan_output("", plan));
    assert(lh::family_rt::parse_plan_output(
        "loading model...\nprogress 50%\n{\"arch\":\"qwen4exp\",\"kv\":\"nvfp4\"}\n",
        plan));
    assert(plan.value("arch", "") == "qwen4exp");
    // План может кончиться без перевода строки.
    assert(lh::family_rt::parse_plan_output(
        "noise\n{\"memory\":{\"verdict\":\"ram\"}}", plan));
    assert(plan["memory"].value("verdict", "") == "ram");
    // Объект-финал после объекта-шума: берётся последний.
    assert(lh::family_rt::parse_plan_output(
        "{\"old\":1}\n{\"new\":2}\n", plan));
    assert(plan.value("new", 0) == 2);
  }

  // Очередь будки: конкурент чужой загрузки стоит в Lot с TTL; исходы —
  // 504 по TTL, 503 «выключена»/«полна». «Загрузчик» — фейковый движок:
  // версию на допрос отвечает, health не поднимает (ребёнок спит до
  // kill-файла) — слот остаётся Loading, и его исход судят ждунов TTL-ом.
  // Живой конвейер (реальный ребёнок) — зона живой приёмки.
  {
    const std::string conf = std::string(dir) + "/llmhost.conf";
    // config::current() кэширует (поток-вотчер в демоне перечитывает) —
    // после записи файла обновляем кэш сами.
    auto write_conf = [&](const std::string& body) {
      put(conf, body);
      lh::config::set_current(lh::config::load());
    };

    // Синтетический .basalt-пак: валидный заголовок, факты читаются.
    const std::string models = std::string(dir) + "/models/org/repo";
    std::filesystem::create_directories(models);
    {
      unsigned char head[64 + 128];
      memset(head, 0, sizeof(head));
      memcpy(head, "BASALTMF", 8);
      auto put32 = [&](unsigned char* p, uint32_t v) {
        for (int k = 0; k < 4; ++k) p[k] = (unsigned char)(v >> (8 * k));
      };
      auto put64 = [&](unsigned char* p, uint64_t v) {
        for (int k = 0; k < 8; ++k) p[k] = (unsigned char)(v >> (8 * k));
      };
      put32(head + 8, 2);
      put32(head + 12, 1);
      memcpy(head + 64, "dense", 5);
      put64(head + 64 + 64, 2 * 1024 * 1024ull);
      put64(head + 64 + 72, 1000ull);
      put(models + "/Sleepy-01.basalt",
          std::string(reinterpret_cast<char*>(head), sizeof(head)));
    }
    const std::string sleepy_pack = models + "/Sleepy-01.basalt";

    // Пак движка: бинарник отвечает на --version, в работе спит до kill-файла
    // (wait_ready видит смерть ребёнка за ~0,3 с).
    const std::string kill = std::string(dir) + "/engine-kill";
    {
      const std::string root = std::string(dir) + "/pkgroot/basalt-v0.10.0";
      std::filesystem::remove_all(std::string(dir) + "/pkgroot");
      std::filesystem::create_directories(root + "/bin");
      put(root + "/bin/basalt",
          "#!/bin/sh\n"
          "if [ \"$1\" = \"--version\" ]; then echo v0.10.0; exit 0; fi\n"
          "i=0\n"
          "while [ $i -lt 400 ]; do\n"
          "  [ -f " + kill + " ] && exit 0\n"
          "  sleep 0.25\n"
          "  i=$((i+1))\n"
          "done\n");
      put(root + "/pyproject.toml", "[project]\nname = \"basalt\"\n");
      put(root + "/uv.lock", "");
      const std::string pkg = std::string(dir) + "/sleepy.tar.gz";
      std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " + dir + "/pkgroot basalt-v0.10.0";
      assert(std::system(cmd.c_str()) == 0);
      assert(install_from_pkg(d, pkg, "0.10.0", err));
    }

    std::string lerr;
    int lst = 503;
    std::thread loader(
        [&] { (void)load_pipeline(d, sleepy_pack, lerr, &lst); });
    bool loading = false;
    for (int i = 0; i < 100 && !loading; ++i) {
      loading = resident_json(d).value("state", "") == "Loading";
      if (!loading) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    assert(loading); // ребёнок спит, health молчит — слот в Loading

    // TTL ждунов: 504 с честным текстом, ~2 с ожидания.
    write_conf("[general]\nqueue-ttl = 2\n");
    std::string werr;
    int wst = 503;
    auto t0 = std::chrono::steady_clock::now();
    assert(!load_pipeline(d, sleepy_pack, werr, &wst));
    auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
    assert(wst == 504);
    assert(werr.find("истекло ожидание загрузки") != std::string::npos);
    assert(waited >= 1500 && waited < 9000);

    // Очередь выключена — мгновенный 503 (семантика llama).
    write_conf("[general]\nqueue-ttl = 0\n");
    assert(!load_pipeline(d, sleepy_pack, werr, &wst));
    assert(wst == 503);
    assert(werr.find("выключена") != std::string::npos);

    // Переполнение по ключу: ждун занял единственное место — второй получает
    // «полна» сразу, не TTL-ом.
    write_conf("[general]\nqueue-ttl = 2\nqueue-depth = 1\n");
    std::string w1err;
    int w1st = 503;
    std::thread w1([&] { (void)load_pipeline(d, sleepy_pack, w1err, &w1st); });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    assert(!load_pipeline(d, sleepy_pack, werr, &wst));
    assert(wst == 503);
    assert(werr.find("полна") != std::string::npos);
    w1.join();
    assert(w1st == 504);

    // Уборка: kill-файл усыпляет ребёнка — загрузчик отчитывается ошибкой,
    // слот в Error (исход живёт: свежий запрос ретраит, ждун — нет).
    put(kill, "stop");
    loader.join();
    assert(lst == 503);
    assert(resident_json(d).value("state", "") == "Error");
    assert(resident_path(d).empty()); // не Loaded — в резиденторию не едет

    // Сон/будка/резерв без резидента — честные отказы, слот не меняется.
    assert(!sleep(d, werr) && werr.find("не загружена") != std::string::npos);
    assert(!wake(d, werr) && werr.find("не спит") != std::string::npos);
    std::string vresp;
    long long vval = 100;
    assert(vram_reserve(d, &vval, 0, vresp, werr) == 0);
    assert(werr.find("не загружена") != std::string::npos);
    assert(vram_reserve(d, nullptr, 0, vresp, werr) == 0);
    bool ebusy = false;
    std::string emid;
    assert(evict_for_cards(d, {0}, 1000, "тест", &ebusy, &emid) == 0);

    // --- Живой слот с фейковым ребёнком: тест сам себе движок --------------
    // Переставляем движок на re-exec тестового бинарника (--fake-child):
    // контролы /sleep /wake /v1/vram /v1/status отвечают по сценарию юнита.
    const std::string ddir = dir;
    write_conf("[general]\nqueue-ttl = 30\n");
    {
      const std::string root = std::string(dir) + "/pkgroot/basalt-v0.10.0";
      std::filesystem::remove_all(std::string(dir) + "/pkgroot");
      std::filesystem::create_directories(root + "/bin");
      char self[4096];
      const ssize_t n = ::readlink("/proc/self/exe", self, sizeof(self) - 1);
      assert(n > 0);
      self[n] = 0;
      put(root + "/bin/basalt",
          std::string("#!/bin/sh\nexec \"") + self + "\" --fake-child \"$@\"\n");
      put(root + "/pyproject.toml", "[project]\nname = \"basalt\"\n");
      put(root + "/uv.lock", "");
      const std::string pkg = std::string(dir) + "/fake.tar.gz";
      std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " + dir + "/pkgroot "
                        "basalt-v0.10.0";
      assert(std::system(cmd.c_str()) == 0);
      assert(install_from_pkg(d, pkg, "0.10.0", err));
    }
    assert(load_pipeline(d, sleepy_pack, err));
    assert(resident_json(d).value("state", "") == "Loaded");

    // С1: 202 pending дожидается /v1/status, запрос не перепосылается;
    // таймаут — фактический код ребёнка (202) с причиной, не слепой «202».
    std::filesystem::remove(ddir + "/vram-pending-release");
    std::filesystem::remove(ddir + "/vram-error");
    std::filesystem::remove(ddir + "/vram-post-count");
    long long mib = 4096;
    werr.clear();
    int vcode = vram_reserve(d, &mib, 2, vresp, werr);
    assert(vcode == 202);
    assert(werr.find("резерв не применён") != std::string::npos);
    {
      int posts = 0;
      std::ifstream(ddir + "/vram-post-count") >> posts;
      assert(posts == 1); // POST поверх висящего pending — ни одного
    }
    put(ddir + "/vram-pending-release", "ok");
    std::filesystem::remove(ddir + "/vram-post-count"); // счётчик заново
    werr.clear();
    vcode = vram_reserve(d, &mib, 5, vresp, werr);
    assert(vcode == 202 && werr.empty()); // применился — как ответил POST
    {
      int posts = 0;
      std::ifstream(ddir + "/vram-post-count") >> posts;
      assert(posts == 1); // и здесь тоже ровно один POST на вызов
    }
    std::filesystem::remove(ddir + "/vram-pending-release");
    put(ddir + "/vram-error", "on");
    werr.clear();
    vcode = vram_reserve(d, &mib, 5, vresp, werr);
    assert(vcode == 400); // отказ движка доезжает причиной, не маскируется
    assert(werr.find("no space") != std::string::npos);
    std::filesystem::remove(ddir + "/vram-error");

    // Сон фейковым /sleep: слот Asleep, метка засыпания стоит (Д1 поверх:
    // свежий сон не останавливается первым же тиком при stop-min 5).
    werr.clear();
    assert(sleep(d, werr));
    assert(resident_json(d).value("state", "") == "Asleep");
    write_conf("[general]\nbasalt-idle-min = 0\nbasalt-idle-stop-min = 5\n");
    tick_idle(d);
    assert(resident_json(d).value("state", "") == "Asleep");

    // С3: спящий слот — не жертва эвикции и не блокер (VRAM уже отдана);
    // busy-метки ждущих будку запросов не делают его «занятым блокером».
    ebusy = false;
    emid.clear();
    assert(evict_for_cards(d, {0, 1}, 1000, "тест", &ebusy, &emid) == 0);
    assert(!ebusy && emid.empty());

    // Д3: конкурентная будка — второй поток дожидается идущей (Waking) и
    // получает её исход, а не «модель не спит» (400/503 на ровном месте).
    std::filesystem::remove(ddir + "/gate-wake-release");
    bool a_ok = false, b_ok = false;
    std::string aerr, berr;
    std::thread wa([&] { a_ok = wake(d, aerr); });
    bool waking = false;
    for (int i = 0; i < 100 && !waking; ++i) {
      waking = resident_json(d).value("state", "") == "Waking";
      if (!waking) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(waking); // будка A застряла на гейте — слот Waking
    std::thread wb([&] { b_ok = wake(d, berr); });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    assert(resident_json(d).value("state", "") == "Waking"); // B ждёт, не отказал
    // Д4: будящийся (Waking) — живой резидент для удаления движка.
    werr.clear();
    assert(!uninstall(d, werr));
    assert(werr.find("будка") != std::string::npos);
    put(ddir + "/gate-wake-release", "ok");
    wa.join();
    wb.join();
    assert(a_ok && b_ok);
    assert(resident_json(d).value("state", "") == "Loaded");

    // Снова сон — и Д4: спящий для uninstall тоже живой резидент.
    werr.clear();
    assert(sleep(d, werr));
    assert(resident_json(d).value("state", "") == "Asleep");
    werr.clear();
    assert(!uninstall(d, werr));
    assert(werr.find("спит") != std::string::npos);

    // unload гасит и спящего (как и советует отказ uninstall) —
    // и М2: у выгруженного слота не остаётся формы прошлого резидента.
    werr.clear();
    assert(unload(d, werr));
    assert(resident_json(d).value("state", "") == "Unloaded");
    assert(resident_json(d).value("bytes", (uint64_t)0) == (uint64_t)0);
    assert(resident_json(d).value("model", std::string()) == "");

    // --- Второй аудит (docs/audit-2026-12-21-residents.md) -----------------
    // Карты резидента — из статуса (индекс default_gpu стендо-зависим).
    auto cards_of = [&]() {
      const nlohmann::json rj = resident_json(d); // живёт: range-for по временному свисает
      std::set<int> out;
      for (const auto& c : rj["cards"]) out.insert(c.get<int>());
      return out;
    };

    // М2 поверх: freed ступени сна — «отданное сном» из слота (sleep()
    // снимает след перед /sleep; у фейка он 0 — и с NVML, и без —
    // потребители откатываются к размеру пака, plumbing тот же).
    assert(load_pipeline(d, sleepy_pack, err));
    assert(resident_json(d).value("state", "") == "Loaded");
    {
      bool eb = false;
      std::string em;
      const uint64_t got = evict_for_cards(d, cards_of(), 1000, "тест", &eb, &em);
      assert(!eb && em.empty());
      assert(got == resident_json(d).value("bytes", (uint64_t)1)); // 0 + trace|bytes
      assert(resident_json(d).value("state", "") == "Asleep"); // ступень сна и есть
    }

    // С1: будка в полёте — блокер эвикции на СВОИХ картах (лестница
    // паркуется, а не выбивает будку); чужие карты — не блокер вовсе.
    std::filesystem::remove(ddir + "/gate-wake-release");
    bool c1_ok = false;
    std::string c1err;
    std::thread wc([&] { c1_ok = wake(d, c1err); });
    bool waking2 = false;
    for (int i = 0; i < 100 && !waking2; ++i) {
      waking2 = resident_json(d).value("state", "") == "Waking";
      if (!waking2) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(waking2);
    {
      const auto my_cards = cards_of();
      bool eb = false;
      std::string em;
      assert(evict_for_cards(d, my_cards, 1000, "тест", &eb, &em) == 0);
      assert(eb);               // блокер, не «свободно»
      assert(em == "b-Sleepy"); // лестница ждёт именно этот id
      std::set<int> other_cards{7};
      bool eb2 = false;
      std::string em2;
      assert(evict_for_cards(d, other_cards, 1000, "тест", &eb2, &em2) == 0);
      assert(!eb2 && em2.empty());
    }
    put(ddir + "/gate-wake-release", "ok");
    wc.join();
    assert(c1_ok);
    assert(resident_json(d).value("state", "") == "Loaded");

    // М1: будка, остановленная unload-ом на ходу (легально — гвард unload
    // не смотрит Waking), не отчитывается «разбужена»; ждун её исхода
    // получает причину по имени события.
    werr.clear();
    assert(sleep(d, werr));
    assert(resident_json(d).value("state", "") == "Asleep");
    std::filesystem::remove(ddir + "/gate-wake-release");
    bool ma_ok = false, mb_ok = false;
    std::string maerr, mberr;
    std::thread ma([&] { ma_ok = wake(d, maerr); });
    bool waking3 = false;
    for (int i = 0; i < 100 && !waking3; ++i) {
      waking3 = resident_json(d).value("state", "") == "Waking";
      if (!waking3) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    assert(waking3);
    std::thread mb([&] { mb_ok = wake(d, mberr); });
    std::this_thread::sleep_for(std::chrono::milliseconds(300)); // B успел встать
    werr.clear();
    assert(unload(d, werr)); // останов будки
    assert(resident_json(d).value("state", "") == "Unloaded");
    put(ddir + "/gate-wake-release", "ok");
    ma.join();
    mb.join();
    assert(!ma_ok);
    assert(maerr.find("состояние слота изменилось во время будки") !=
           std::string::npos);
    assert(!mb_ok);
    assert(mberr.find("выгружена во время будки") != std::string::npos);

    // С3: uninstall под бронью — живая загрузка отвергает удаление каталога
    // (тот же билет, что у install), после её конца удаление доезжает.
    {
      lh::engine::GateTicket load_gate;
      std::string gerr;
      assert(load_gate.acquire(lh::engine::GateTicket::Kind::Load, gerr));
      werr.clear();
      assert(!uninstall(d, werr));
      assert(werr.find("загрузка модели") != std::string::npos);
      load_gate.release();
      werr.clear();
      assert(uninstall(d, werr));
      assert(!installed(d));
    }
  }

  std::filesystem::remove_all(dir);
  return 0;
}
