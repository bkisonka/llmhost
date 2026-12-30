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
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#include <unistd.h>

using namespace lh::family_rt;

// Стабы карточки модели (family_rt_stubs.cpp): тест пишет сюда значения
// «секции модели» — конфиг в юните не читается.
namespace lh::sup {
extern std::map<std::string, std::string> g_stub_family_settings;
extern int g_stub_ctx;
} // namespace lh::sup

static void put(const std::string& path, const std::string& body) {
  std::ofstream f(path, std::ios::binary);
  f << body;
}

static std::string make_pkg(const std::string& root_dir, const std::string& pin,
                            bool with_bin = true,
                            const std::string& decor = "") {
  const std::string root = root_dir + "/pkgroot/basalt-v" + pin;
  std::filesystem::remove_all(root_dir + "/pkgroot");
  std::filesystem::create_directories(root + "/bin");
  // «Бинарник» — скрипт: допрос версии исполняет его и читает первую строку.
  if (with_bin) {
    put(root + "/bin/basalt", "#!/bin/sh\necho 'v" + pin + decor + "'\n");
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

// Пайповый ребёнок (anorthite-pipes=true): говорит протоколом драйвера —
// INFO-факты и READY при старте, дальше читает stdin (QUIT — выход, прочее
// игнорирует). Факты сознательно с картой и RAM-экспертами — юнит сверяет
// с ними pipe_gauge_facts.
static int fake_pipe_child_main(int argc, char** argv) {
  for (int i = 2; i < argc; ++i)
    if (std::string(argv[i]) == "--version") {
      std::puts("v0.10.0");
      return 0;
    }
  // Проба флагов пака (append_setting_flags): «--gpu-plan <флаг…> --help».
  // Как движок: флаг из файла fake-refused-flags в LH_DATA_DIR (по строке на
  // флаг) отвергается строкой ошибки и кодом 2, прочие принимаются (код 0).
  for (int i = 2; i < argc; ++i)
    if (std::string(argv[i]) == "--gpu-plan") {
      std::string refused;
      if (const char* data = std::getenv("LH_DATA_DIR")) {
        std::ifstream f(std::string(data) + "/fake-refused-flags");
        for (std::string l; std::getline(f, l);) refused += l + "\n";
      }
      for (int k = i + 1; k < argc && std::string(argv[k]) != "--help"; ++k)
        if (argv[k][0] == '-' &&
            refused.find(std::string(argv[k]) + "\n") != std::string::npos) {
          std::fprintf(stderr, "basalt: error: unknown argument: %s\nusage: basalt\n",
                       argv[k]);
          return 2;
        }
      std::fputs("usage: basalt\n", stderr);
      return 0;
    }
  // Аргументы каждого запуска — в fake-pipe-argv.log (строка на запуск): юнит
  // сверяет, какие флаги доехали до движка.
  if (const char* data = std::getenv("LH_DATA_DIR")) {
    std::string line;
    for (int i = 2; i < argc; ++i) line += (i > 2 ? " " : "") + std::string(argv[i]);
    std::ofstream(std::string(data) + "/fake-pipe-argv.log", std::ios::app)
        << line << "\n";
  }
  std::fputs("INFO quant=stub kv=fp16 ram_experts_mib=2 "
             "cards=0000:00:00.0/1/-/10/4 kv_room=cuda0:8388608:1024\n",
             stdout);
  std::fflush(stdout);
  // Смерть до READY (юнит «неудачная загрузка — строка в журнале»): при файле
  // fake-die-before-ready в LH_DATA_DIR ребёнок падает с причиной, как движок,
  // не поместившийся в память.
  if (const char* data = std::getenv("LH_DATA_DIR")) {
    if (std::filesystem::exists(std::string(data) + "/fake-die-before-ready")) {
      std::fputs("basalt: error: --max-context 1048576 needs 15492 MiB, 6744 MiB available\n",
                 stderr);
      return 1;
    }
  }
  // Затвор READY (юнит «останов демона на ожидании готовности»): при файле
  // pipe-ready-hold в LH_DATA_DIR ребёнок отмечается файлом pipe-ready-waiting
  // и держит READY до файла pipe-ready-release (потолок 30 с).
  if (const char* data = std::getenv("LH_DATA_DIR")) {
    const std::string ddir = data;
    if (std::filesystem::exists(ddir + "/pipe-ready-hold")) {
      std::ofstream(ddir + "/pipe-ready-waiting") << 1;
      for (int i = 0; i < 1200 && !std::filesystem::exists(ddir + "/pipe-ready-release");
           ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  }
  std::fputs("READY 1024 stop\n", stdout);
  std::fflush(stdout);
  std::string line;
  int c;
  while ((c = std::fgetc(stdin)) != EOF) {
    if (c != '\n') {
      line.push_back((char)c);
      continue;
    }
    if (line == "QUIT") return 0;
    line.clear();
  }
  return 0;
}

int main(int argc, char** argv) {
  // Тест исполняется и как «движок basalt» (re-exec из bin/basalt скрипта).
  if (argc > 1 && std::string(argv[1]) == "--fake-child")
    return fake_child_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "--fake-pipe-child")
    return fake_pipe_child_main(argc, argv);

  char tmpl[] = "/tmp/lh-family-rt-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  // app_dir снимает окружение на первом вызове — переменная раньше всего.
  setenv("LH_DATA_DIR", dir, 1);

  const lh::family::FamilyDesc d = lh::family::anorthite_desc();
  assert(d.id == "anorthite"); // движок anorthite — глубокий форк basalt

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
    // Манифест тест пишет сам: репозиторная затравка приходит без сборок
    // (ассет появляется на странице релиза), и тест не должен зависеть от
    // её содержимого. Формат — тот же, что печатает package_anorthite_asset.sh.
    const std::string manifest =
        "{\"schema\":1,\"engine\":\"anorthite\",\"release\":\"0.10.0\","
        "\"note\":\"тест\",\"builds\":[{\"id\":\"linux-x64\",\"files\":["
        "{\"url\":\"https://github.com/bkisonka/llmhost/releases/download/v0.9.0-beta/anorthite-v0.10.0-linux-x64.tar.gz\","
        "\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"size\":1}]}]}";
    lh::write_small_file(lh::exe_dir() + "/manifest-anorthite.json", manifest);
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

  // Релизная строка с хешем коммита в скобках («v0.10.0 (09a63c2896-dirty)»,
  // как печатает ассет anorthite 0.12.0) проходит гейт первым словом —
  // контракт пакетера ассета; пин в статусе остаётся полной строкой.
  std::string decor = make_pkg(dir, "0.10.0", true, " (09a63c2896-dirty)");
  assert(install_from_pkg(d, decor, "0.10.0", err));
  assert(installed(d));
  assert(installed_pin(d) == "0.10.0 (09a63c2896-dirty)");
  // Возврат к голому пину — последующие кейсы ждут «0.10.0».
  pkg = make_pkg(dir, "0.10.0");
  assert(install_from_pkg(d, pkg, "0.10.0", err));
  assert(installed_pin(d) == "0.10.0");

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

  // KV из «INFO cards=» пайп-движка: сумма пятых долей по картам (МиБ →
  // байты), «-» карта часть не назвала; короткая/битая карта не роняет
  // остальные; пусто — отказ.
  {
    uint64_t kv = 0;
    using lh::family_rt::kv_bytes_of_cards;
    // Формат реального движка (commands.cpp): bus/slots/gbps/expert_mib/kv_mib.
    assert(kv_bytes_of_cards(
        "0000:01:00.0/6337/26.4/20480/1024", kv));
    assert(kv == (uint64_t)1024 << 20);
    // Две карты: сумма; «-» — KV не назван, вклад только от назвавшей.
    assert(kv_bytes_of_cards(
        "0000:01:00.0/3000/26.4/100/512;0000:02:00.0/3337/12.0/200/-", kv));
    assert(kv == (uint64_t)512 << 20);
    // Пустая доля KV и нечисловая — обе мимо, парсер живёт.
    assert(kv_bytes_of_cards(
        "bus/1/-/10/;bus/2/-/20/abc;bus/3/-/30/7", kv));
    assert(kv == (uint64_t)7 << 20);
    assert(!kv_bytes_of_cards("bus/1/-/10/-;bus/2/-/20/-", kv));
    assert(!kv_bytes_of_cards("", kv));
    // Хвост без завершающей «;» и завершающая «;» — обе ок.
    assert(kv_bytes_of_cards("bus/1/-/10/3;bus/2/-/20/4;", kv));
    assert(kv == ((uint64_t)3 + 4) << 20);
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

    // TTL ждунов: 504 с честным текстом, ~2 с ожидания. anorthite-pipes=false
    // во всех конфигах этого теста: фейковый ребёнок говорит HTTP (/sleep,
    // /wake, /v1/vram), пайповую ветку протокола гоняет family_pipes_test
    // со своим стабом.
    write_conf("[general]\nanorthite-pipes = false\nqueue-ttl = 2\n");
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
    write_conf("[general]\nanorthite-pipes = false\nqueue-ttl = 0\n");
    assert(!load_pipeline(d, sleepy_pack, werr, &wst));
    assert(wst == 503);
    assert(werr.find("выключена") != std::string::npos);

    // Переполнение по ключу: ждун занял единственное место — второй получает
    // «полна» сразу, не TTL-ом.
    write_conf("[general]\nanorthite-pipes = false\nqueue-ttl = 2\nqueue-depth = 1\n");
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
    write_conf("[general]\nanorthite-pipes = false\nqueue-ttl = 30\n");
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
    write_conf("[general]\nanorthite-pipes = false\nanorthite-idle-min = 0\nanorthite-idle-stop-min = 5\n");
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

  // --- Пайп-ветка (D4 по умолчанию): фейковый ребёнок протоколом ----------
  // Загрузка пайпами (READY вместо health), гейджи формы из INFO-фактов
  // (сверка с питоновским списком prometheus.py: KV-часть карт, RAM-эксперты,
  // running демона), выгрузка со снятием ребёнка.
  {
    const std::string root = std::string(dir) + "/pkgroot/basalt-v0.10.0";
    std::filesystem::create_directories(root + "/bin");
    char self[4096];
    const ssize_t n = ::readlink("/proc/self/exe", self, sizeof(self) - 1);
    assert(n > 0);
    self[n] = 0;
    put(root + "/bin/basalt",
        std::string("#!/bin/sh\nexec \"") + self + "\" --fake-pipe-child \"$@\"\n");
    put(root + "/pyproject.toml", "[project]\nname = \"basalt\"\n");
    put(root + "/uv.lock", "");
    const std::string pkg = std::string(dir) + "/fake-pipe.tar.gz";
    std::string cmd = "/usr/bin/tar -czf " + pkg + " -C " + dir + "/pkgroot "
                      "basalt-v0.10.0";
    assert(std::system(cmd.c_str()) == 0);
    assert(install_from_pkg(d, pkg, "0.10.0", err));
    auto write_conf = [&](const std::string& body) {
      put(std::string(dir) + "/llmhost.conf", body);
      lh::config::set_current(lh::config::load());
    };
    write_conf("[general]\nanorthite-pipes = true\nqueue-ttl = 30\n");
    err.clear();
    const std::string sleepy_pack =
        std::string(dir) + "/models/org/repo/Sleepy-01.basalt";
    assert(load_pipeline(d, sleepy_pack, err));
    assert(resident_json(d).value("state", "") == "Loaded");
    // Загруженному резиденту факты пака не нужны (разбор заголовка — 90–180 мс
    // на запрос): идемпотентный успех и без читаемого пака. Умерший движок —
    // обычный путь: пак читается, и его отсутствие — причина отказа; с паком
    // на месте та же попытка перезагружает.
    const std::string away = sleepy_pack + ".away";
    std::filesystem::rename(sleepy_pack, away);
    err.clear();
    assert(load_pipeline(d, sleepy_pack, err));
    assert(resident_json(d).value("state", "") == "Loaded");
    const auto eng = pipe_upstream(d);
    assert(eng && eng->ready());
    assert(::kill(eng->pid(), SIGKILL) == 0);
    for (int i = 0; i < 300 && eng->ready(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(!eng->ready());
    err.clear();
    assert(!load_pipeline(d, sleepy_pack, err));
    assert(err.find("пак не открывается") != std::string::npos);
    std::filesystem::rename(away, sleepy_pack);
    assert(load_pipeline(d, sleepy_pack, err));
    assert(resident_json(d).value("state", "") == "Loaded");
    lh::family_rt::GaugeFacts pg;
    assert(pipe_gauge_facts(d, pg));
    assert(pg.have_kv && pg.kv_bytes == (uint64_t)4 << 20); // INFO cards
    assert(pg.have_experts && pg.experts_ram == (uint64_t)2 << 20); // ram_experts_mib
    assert(pg.have_queue && pg.queue == 0); // running() демона: пусто
    // Сон пайповому слоту не существует — честный отказ, слот не менялся.
    std::string werr;
    assert(!sleep(d, werr));
    assert(werr.find("сна нет") != std::string::npos);
    assert(resident_json(d).value("state", "") == "Loaded");
    // Выгрузка: ребёнок снят в правильном порядке (stop_tree до stop_streams
    // — обратный порядок вис бы на живом чтении насоса), гейджей больше нет.
    assert(unload(d, werr));
    assert(resident_json(d).value("state", "") == "Unloaded");
    lh::family_rt::GaugeFacts pg2;
    assert(!pipe_gauge_facts(d, pg2));
    // Неудачная загрузка пайпового пака — строка в журнале демона (прежде
    // причина приходила только телом 503): смерть движка до READY даёт
    // «загрузка «…» не удалась: …» — одна строка на отказ, без повтора
    // («загрузка … не удалась: загрузка … не удалась»), слот — Error.
    {
      const std::string die_file = std::string(dir) + "/fake-die-before-ready";
      const std::string daemon_log = std::string(dir) + "/log.txt";
      const auto failures_logged = [&] {
        std::ifstream f(daemon_log);
        int n = 0;
        for (std::string line; std::getline(f, line);)
          if (line.find("family anorthite: загрузка «Sleepy» не удалась: ") != std::string::npos) ++n;
        return n;
      };
      const int before = failures_logged(); // в журнале есть строки прежних сценариев
      put(die_file, "1\n");
      assert(!load_pipeline(d, sleepy_pack, err));
      assert(err.find("загрузка «Sleepy» не удалась: движок умер до READY") != std::string::npos ||
             (std::fprintf(stderr, "текст отказа: %s\n", err.c_str()), false));
      assert(resident_json(d).value("state", "") == "Error");
      const int lines = failures_logged() - before;
      assert((lines == 1) ||
             (std::fprintf(stderr, "строк отказа в журнале за сценарий: %d\n", lines), false));
      std::ifstream f(daemon_log);
      std::string last;
      for (std::string line; std::getline(f, line);)
        if (line.find("family anorthite: загрузка «Sleepy» не удалась: ") != std::string::npos) last = line;
      assert(last.find("не удалась: движок умер до READY: basalt: error: --max-context") !=
                 std::string::npos ||
             (std::fprintf(stderr, "строка журнала: %s\n", last.c_str()), false));
      assert(last.find("не удалась: загрузка «Sleepy»") == std::string::npos); // без повтора
      std::filesystem::remove(die_file);
      assert(load_pipeline(d, sleepy_pack, err)); // слот поднялся заново
      assert(unload(d, werr));
    }
    // Правило настроек семьи (оракул): умолчание — общая настройка, паку,
    // чья архитектура флага не знает, оно не едет (строка в журнале); значение
    // карточки — настройка самого пака: чужой флаг — отказ до старта движка.
    // Поддельный ребёнок «не знает» флаги из файла fake-refused-flags,
    // аргументы запусков пишет в fake-pipe-argv.log.
    {
      const std::string argv_log = std::string(dir) + "/fake-pipe-argv.log";
      const std::string refused_file = std::string(dir) + "/fake-refused-flags";
      const std::string daemon_log = std::string(dir) + "/log.txt";
      const auto last_argv = [&] {
        std::ifstream f(argv_log);
        std::string line, last;
        while (std::getline(f, line)) last = line;
        return last;
      };
      const auto log_has = [&](const std::string& needle) {
        std::ifstream f(daemon_log);
        for (std::string line; std::getline(f, line);)
          if (line.find(needle) != std::string::npos) return true;
        return false;
      };
      const std::string base_conf =
          "[general]\nanorthite-pipes = true\nqueue-ttl = 30\n";
      // Дескриптор с умолчанием (форма «как у Qwen4-35B-A3B») — для правила;
      // у anorthite_desc умолчаний нет.
      lh::family::FamilyDesc fd = d;
      fd.settings["kv-resident"] = {"--kv-resident", "int:0..2097152", "0"};
      // Архитектура принимает: умолчание едет флагом.
      assert(load_pipeline(fd, sleepy_pack, err));
      assert(last_argv().find("--kv-resident 0") != std::string::npos);
      assert(unload(fd, werr));
      // Не принимает: умолчание не передано, загрузка состоялась, строка в журнале.
      put(refused_file, "--kv-resident\n");
      assert(load_pipeline(fd, sleepy_pack, err));
      assert(last_argv().find("--kv-resident") == std::string::npos);
      assert(log_has("не принимает --kv-resident — умолчание настройки "
                     "«kv-resident» не передано"));
      assert(unload(fd, werr));
      // Проверка — до захвата слота: чужой флаг в карточке другого пака семьи
      // не трогает работающий резидент.
      assert(load_pipeline(fd, sleepy_pack, err)); // резидент — Sleepy-01
      const std::string live = last_argv();
      const std::string sleepy_pack2 =
          std::string(dir) + "/models/org/repo/Sleepy-02.basalt";
      std::filesystem::copy_file(sleepy_pack, sleepy_pack2);
      auto& card = lh::sup::g_stub_family_settings;
      card["kv-resident"] = "4096";
      err.clear();
      assert(!load_pipeline(fd, sleepy_pack2, err));
      assert(err.find("не принимает флаг --kv-resident") != std::string::npos);
      assert(last_argv() == live); // нового запуска не было
      assert(resident_json(fd).value("state", "") == "Loaded");
      assert(unload(fd, werr));
      // То же значение — в карточке самого пака: отказ до старта движка, в
      // тексте настройка, флаг и куда смотреть; состояние семьи не меняется,
      // строка — в журнале.
      err.clear();
      assert(!load_pipeline(fd, sleepy_pack, err));
      assert(err.find("настройка «kv-resident»") != std::string::npos);
      assert(err.find("не принимает флаг --kv-resident") != std::string::npos);
      assert(err.find("карточке модели") != std::string::npos);
      assert(last_argv() == live); // движок не запускался
      assert(resident_json(fd).value("state", "") == "Unloaded");
      assert(log_has("загрузка «Sleepy» не начата: настройка «kv-resident»"));
      // Архитектура принимает — значение карточки едет.
      std::filesystem::remove(refused_file);
      assert(load_pipeline(fd, sleepy_pack, err));
      assert(last_argv().find("--kv-resident 4096") != std::string::npos);
      assert(unload(fd, werr));
      card.clear();
      std::filesystem::remove(sleepy_pack2);
      // У семейства нет умолчаний и карточки нет: флагов нет вовсе, контекст —
      // умолчание движка; ctx-size карточки — единственный источник флага
      // контекста (у умолчания семьи та же роль).
      assert(d.default_context == 0);
      assert(load_pipeline(d, sleepy_pack, err));
      assert(last_argv().find("--kv-resident") == std::string::npos);
      assert(last_argv().find("--max-context") == std::string::npos);
      assert(log_has("загружена пайпово (контекст — умолчание движка)"));
      assert(unload(d, werr));
      lh::sup::g_stub_ctx = 65536;
      assert(load_pipeline(d, sleepy_pack, err));
      assert(last_argv().find("--max-context 65536") != std::string::npos);
      assert(unload(d, werr));
      lh::sup::g_stub_ctx = 0;
      std::filesystem::remove(argv_log);

      // Главная карта списка gpu — первая карта списка, не наименьший
      // номер: «1,0» делает главной карту 1. begin() отсортированного
      // set'а давал 0 — статус, settle и цель выселения уводились на
      // вторую карту (наблюдение на рабочем сервере: Blackwell-
      // главная + Ampere-вторая, gpu = 1,0).
      card["gpu"] = "1,0";
      assert(load_pipeline(d, sleepy_pack, err));
      assert(resident_json(d).value("gpu", -1) == 1);
      assert(resident_json(d)["cards"].size() == 2);
      card.erase("gpu");
      assert(unload(d, werr));
      card["gpu"] = "0,1";
      assert(load_pipeline(d, sleepy_pack, err));
      assert(resident_json(d).value("gpu", -1) == 0);
      card.erase("gpu");
      assert(unload(d, werr));
    }
    // Останов демона: загрузки не поднимаются — воркер общего форварда с
    // только что остановленным движком не повторит запрос поверх останова
    // слотов; флаг снимается init().
    shutdown();
    werr.clear();
    int sst = 0;
    assert(!load_pipeline(d, sleepy_pack, werr, &sst));
    assert(sst == 503 && werr.find("останавливается") != std::string::npos);
    assert(resident_json(d).value("state", "") == "Unloaded");
    init();
    assert(load_pipeline(d, sleepy_pack, werr));
    assert(unload(d, werr));
    // …и на окне готовности: ребёнок задержан перед READY затвором, останов
    // пришёлся на это окно — готовый движок не публикуется и снимается.
    put(std::string(dir) + "/pipe-ready-hold", "");
    std::filesystem::remove(std::string(dir) + "/pipe-ready-release");
    std::filesystem::remove(std::string(dir) + "/pipe-ready-waiting");
    std::string gerr;
    int gst = 0;
    bool gok = true;
    std::thread loader([&] { gok = load_pipeline(d, sleepy_pack, gerr, &gst); });
    for (int i = 0; i < 3000 && !std::filesystem::exists(std::string(dir) + "/pipe-ready-waiting");
         ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(std::filesystem::exists(std::string(dir) + "/pipe-ready-waiting"));
    shutdown(); // флаг останова — при живом ребёнке за затвором
    put(std::string(dir) + "/pipe-ready-release", ""); // отпустить READY
    loader.join();
    assert(!gok && gst == 503);
    assert(gerr.find("останавливается") != std::string::npos);
    assert(resident_json(d).value("state", "") == "Unloaded");
    lh::family_rt::GaugeFacts pg3;
    assert(!pipe_gauge_facts(d, pg3));
    std::filesystem::remove(std::string(dir) + "/pipe-ready-hold");
    init();
  }

  std::filesystem::remove_all(dir);
  return 0;
}
