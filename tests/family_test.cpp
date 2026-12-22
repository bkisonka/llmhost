// Дескриптор семей (family.h): самопроверка встроенных, подстановка шаблона
// спавна, fail-closed приёмка файлов семей (неизвестные поля, чужой impl,
// битый JSON, пересечение портов). LH_DATA_DIR — себе (mkdtemp), чтобы
// файловый реестр <dir>/families не смотрел в рабочий каталог демона.
#include "family.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

using namespace lh::family;

static void write_file(const std::string& path, const std::string& body) {
  std::ofstream o(path);
  o << body;
}

int main() {
  char tmpl[] = "/tmp/lh-family-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  setenv("LH_DATA_DIR", dir, 1);

  // Встроенные дескрипторы проходят собственную валидацию; диапазоны портов
  // не пересекаются; basalt — descriptor, llama/sd — native.
  auto list = all();
  assert(list.size() == 3);
  for (auto& f : list) {
    std::string err;
    assert(validate(f, err));
  }
  {
    std::string err;
    assert(validate(llama_desc(), err) && validate(sd_desc(), err) &&
           validate(basalt_desc(), err));
    for (size_t i = 0; i < list.size(); ++i)
      for (size_t k = i + 1; k < list.size(); ++k)
        assert(!(list[i].port_lo <= list[k].port_hi &&
                 list[k].port_lo <= list[i].port_hi));
    const FamilyDesc* b = find(list, "basalt");
    assert(b && b->impl == Impl::Descriptor && b->uv_sync &&
           b->container.trunk_ext == ".basalt" && b->container.part_style == "dash2" &&
           b->id_prefix == "b-" && b->metrics.prefix == "basalt:");
    // Сухая проба — данные дескриптора: basalt заявляет флаг плана и флаг
    // поправки на занятость; llama/sd проб не имеют.
    assert(b->probe_arg == "--gpu-plan" &&
           b->probe_reclaim_arg == "--plan-reclaim-mib");
    assert(find(list, "llama")->probe_arg.empty());
    assert(find(list, "sd")->probe_arg.empty());
    assert(find(list, "llama")->impl == Impl::Native);
    assert(find(list, "sd")->impl == Impl::Native);
    assert(!find(list, "нет-такой"));
  }

  // Подстановка шаблона: полная и недоопределённая.
  {
    std::map<std::string, std::string> vars = {{"model", "/x/pack.basalt"},
                                               {"port", "8251"},
                                               {"host", "127.0.0.1"},
                                               {"api_key", "abc"},
                                               {"max_context", "32768"}};
    std::vector<std::string> argv;
    std::string err;
    assert(substitute_spawn(basalt_desc(), vars, argv, err));
    assert(argv.size() == basalt_desc().spawn.argv.size());
    assert(argv[3] == "/x/pack.basalt");
    assert(argv[7] == "8251");
    assert(argv[9] == "abc");
    assert(argv[11] == "32768");
    assert(argv[13] == "0");
    std::map<std::string, std::string> partial = {{"model", "/x"}};
    argv.clear();
    assert(!substitute_spawn(basalt_desc(), partial, argv, err));
    // Первая недостающая — по порядку шаблона argv: после {model} идёт {host}.
    assert(err.find("host") != std::string::npos);
  }

  // Файловый дескриптор: корректный — принимается и виден в all().
  std::filesystem::create_directory(std::filesystem::path(dir) / "families");
  std::string fam_dir = std::string(dir) + "/families";
  write_file(fam_dir + "/engine4.json", R"({
    "id": "engine4",
    "impl": "descriptor",
    "manifest": "manifest-engine4.json",
    "id_prefix": "e4-",
    "asset_prefix": "https://example.invalid/e4/releases/",
    "container": {"trunk_ext": ".e4", "facts_parser": ""},
    "spawn": {"argv": ["eng4", "--model", "{model}", "--port", "{port}"]},
    "health_path": "/healthz",
    "port_lo": 8500,
    "port_hi": 8549,
    "probe_arg": "--plan",
    "probe_reclaim_arg": "--plan-free"
  })");
  list = all();
  assert(list.size() == 4);
  const FamilyDesc* e4 = find(list, "engine4");
  assert(e4 && e4->port_lo == 8500 && e4->api == ApiFlavor::OpenAI &&
         e4->container.companions == false &&
         e4->probe_arg == "--plan" && e4->probe_reclaim_arg == "--plan-free");
  assert(e4->asset_prefixes.size() == 1 &&
         e4->asset_prefixes[0] == "https://example.invalid/e4/releases/");
  // Встроенный basalt: два префикса хоста (сток и наш производный ассет).
  {
    const FamilyDesc* b = find(list, "basalt");
    assert(b && b->asset_prefixes.size() == 2);
  }
  // asset_prefixes массивом: оба префикса читаются.
  write_file(fam_dir + "/engine5.json", R"({
    "id": "engine5",
    "impl": "descriptor",
    "manifest": "manifest-engine5.json",
    "id_prefix": "e5-",
    "asset_prefixes": ["https://example.invalid/e5/releases/",
                        "https://example.invalid/alt/releases/"],
    "container": {"trunk_ext": ".e5", "facts_parser": ""},
    "spawn": {"argv": ["eng5", "--model", "{model}", "--port", "{port}"]},
    "health_path": "/healthz",
    "port_lo": 8550,
    "port_hi": 8599
  })");
  list = all();
  assert(list.size() == 5);
  const FamilyDesc* e5 = find(list, "engine5");
  assert(e5 && e5->asset_prefixes.size() == 2 &&
         e5->asset_prefixes[1] == "https://example.invalid/alt/releases/");
  std::filesystem::remove(std::filesystem::path(fam_dir) / "engine5.json");
  list = all();
  assert(list.size() == 4);

  // Fail-closed: чужой impl, неизвестное поле, битый JSON, пересечение портов.
  write_file(fam_dir + "/bad1.json", R"({"id": "bad1", "impl": "native"})");
  write_file(fam_dir + "/bad2.json",
             R"({"id": "bad2", "container": {"trunk_ext": ".x", "chto": 1}})");
  write_file(fam_dir + "/bad3.json", R"({"id": "bad3", )");
  write_file(fam_dir + "/bad4.json",
             R"({"id": "bad4", "manifest": "m.json", "health_path": "/health",
                 "asset_prefix": "https://example.invalid/bad4/releases/",
                 "port_lo": 8100,
                 "port_hi": 8150,
                 "container": {"trunk_ext": ".x"},
                 "spawn": {"argv": ["x"]}})");
  list = all();
  assert(list.size() == 4);
  assert(!find(list, "bad1") && !find(list, "bad2") && !find(list, "bad3") &&
         !find(list, "bad4"));
  // Прямая загрузка называет причину.
  {
    FamilyDesc f;
    std::string err;
    assert(!load_file(fam_dir + "/bad1.json", f, err));
    assert(err.find("descriptor") != std::string::npos);
    assert(!load_file(fam_dir + "/bad2.json", f, err));
    assert(err.find("chto") != std::string::npos);
    assert(!load_file(fam_dir + "/bad3.json", f, err));
    // bad4 валиден сам по себе — его режет all() за пересечение портов с llama.
    assert(load_file(fam_dir + "/bad4.json", f, err));
    assert(f.id == "bad4");
    // Мета-ключ «$schema» (стандартная привязка схемы в редакторе) —
    // разрешён и игнорируется: файл с ним демон принимает.
    {
      const std::string with_meta =
          R"({"$schema": "../../docs/family.schema.json", "id": "bad4",
              "manifest": "m.json", "health_path": "/health",
              "asset_prefix": "https://example.invalid/bad4/releases/",
              "port_lo": 8100, "port_hi": 8150,
              "container": {"trunk_ext": ".x"},
              "spawn": {"argv": ["x"]}})";
      write_file(fam_dir + "/with-meta.json", with_meta);
      FamilyDesc fm;
      assert(load_file(fam_dir + "/with-meta.json", fm, err));
      assert(fm.id == "bad4");
    }
  }

  // Правило «switch» (vram-elastic): только on/off/пусто; встроенный basalt
  // несёт настройку — спавн эластичного ребёнка решает «on».
  {
    assert(setting_value_ok("switch", "on"));
    assert(setting_value_ok("switch", "off"));
    assert(setting_value_ok("switch", ""));
    assert(!setting_value_ok("switch", "maybe"));
    assert(!setting_value_ok("switch", "1"));
    const FamilyDesc b = basalt_desc();
    assert(b.settings.count("vram-elastic") == 1);
    assert(b.settings.at("vram-elastic").rule == "switch");
    assert(b.settings.at("vram-elastic").flag == "--vram-elastic");
    assert(b.settings.count("vram-segment-mib") == 1);
  }

  // Маркер подавления «-»: секция модели просит флаг НЕ передавать — валиден
  // при любом правиле (модели семьи с разными наборами флагов).
  {
    assert(setting_value_ok("enum:fp16,int8,nvfp4", "-"));
    assert(setting_value_ok("int:0..100", "-"));
    assert(setting_value_ok("str", "-"));
    assert(setting_value_ok("switch", "-"));
  }

  // Дрейф-гвард схемы families/*.json (docs/family.schema.json): множества
  // ключей схемы обязаны совпадать со списками парсера (kFile*Keys) —
  // файл, который примет один, не должен пугать другой; расхождение ловит
  // ctest, а не пользователь с отказом демона.
  {
    std::string spath = "docs/family.schema.json";
    if (!std::filesystem::exists(spath)) spath = "../docs/family.schema.json";
    if (!std::filesystem::exists(spath)) spath = "../../docs/family.schema.json";
    assert(std::filesystem::exists(spath));
    std::ifstream sf(spath);
    assert(sf.good());
    nlohmann::json schema;
    sf >> schema;
    auto keyset = [](const nlohmann::json& obj) {
      std::set<std::string> out;
      for (auto it = obj.begin(); it != obj.end(); ++it) out.insert(it.key());
      return out;
    };
    auto listset = [](const char* const* keys, size_t n) {
      std::set<std::string> out;
      for (size_t i = 0; i < n; ++i) out.insert(keys[i]);
      return out;
    };
    constexpr size_t n_top = sizeof(kFileTopKeys) / sizeof(*kFileTopKeys);
    constexpr size_t n_cont = sizeof(kFileContainerKeys) / sizeof(*kFileContainerKeys);
    constexpr size_t n_spawn = sizeof(kFileSpawnKeys) / sizeof(*kFileSpawnKeys);
    constexpr size_t n_metrics = sizeof(kFileMetricsKeys) / sizeof(*kFileMetricsKeys);
    const nlohmann::json& props = schema.at("properties");
    assert(keyset(props) == listset(kFileTopKeys, n_top));
    assert(keyset(props.at("container").at("properties")) ==
           listset(kFileContainerKeys, n_cont));
    assert(keyset(props.at("spawn").at("properties")) ==
           listset(kFileSpawnKeys, n_spawn));
    assert(keyset(props.at("metrics").at("properties")) ==
           listset(kFileMetricsKeys, n_metrics));
    // Обязательные поля — то, без чего validate() откажет.
    std::set<std::string> req;
    for (auto& r : schema.at("required")) req.insert(r.get<std::string>());
    assert(req == std::set<std::string>({"id", "manifest", "container", "spawn",
                                         "health_path", "port_lo", "port_hi"}));
    // impl — только descriptor; ассет — массив или старая строка; настройки
    // — [флаг, правило, умолчание?]; энумерации парсера отражены.
    assert(props.at("impl").value("const", "") == "descriptor");
    assert(props.at("settings").at("additionalProperties").value("minItems", 0) == 2);
    assert(props.at("settings").at("additionalProperties").value("maxItems", 0) == 3);
    auto enum_has = [&props](std::initializer_list<const char*> path,
                             const char* v) {
      const nlohmann::json* j = &props;
      for (const char* p : path) j = &j->at(p);
      for (auto& e : *j)
        if (e.is_string() && e.get<std::string>() == v) return true;
      return false;
    };
    assert(enum_has({"api", "enum"}, "openai") && enum_has({"api", "enum"}, "images"));
    assert(enum_has({"placement", "enum"}, "self") &&
           enum_has({"placement", "enum"}, "planned"));
    assert(enum_has({"version_mode", "enum"}, "interrogate") &&
           enum_has({"version_mode", "enum"}, "file"));
    assert(enum_has({"container", "properties", "part_style", "enum"}, "dash2"));
    assert(enum_has({"container", "properties", "facts_parser", "enum"}, "basalt"));
  }

  std::filesystem::remove_all(dir);
  return 0;
}
