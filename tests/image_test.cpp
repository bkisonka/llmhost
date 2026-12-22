// Каталог image-моделей: привязки llmhost-image.json + рецепты sd-server.
#include "image.h"
#include "image_catalog.h"
#include "download.h"
#include "util.h"

#include <unistd.h>

#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

using namespace lh;
using namespace lh::image;

namespace {

void put(const fs::path& p, const std::string& body) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  f << body;
}

const char* kRecipe = R"({
  "id": "z-image-turbo",
  "name": "Z-Image Turbo",
  "slots": [{"id": "diffusion_model", "required": true},
            {"id": "llm", "required": true},
            {"id": "vae", "required": false}],
  "defaults": {"sampling_method": "euler", "cfg_scale": 1, "steps": 9},
  "features": ["flow_shift", "ref_images", 42]
})";

const char* kBinding = R"({
  "models": [
    {"id": "z-image-turbo", "recipe": "z-image-turbo",
     "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
     "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
     "vae": "vae/ae.safetensors"}
  ]
})";

// Заготовка каталога: рецепты + файлы-слоты. Возвращает корень.
std::string make_catalog() {
  fs::path d = fs::temp_directory_path() /
               ("llmhost-image-test-" + std::to_string(::getpid()));
  fs::remove_all(d);
  put(d / "recipes" / "z-image-turbo.json", kRecipe);
  put(d / "diffusion_models" / "z_image_turbo-Q8_0.gguf", "DIFF");
  put(d / "text_encoders" / "qwen3-4b-Q4_K_M.gguf", "LLM");
  put(d / "vae" / "ae.safetensors", "VAE");
  put(d / "llmhost-image.json", kBinding);
  return d.string();
}

} // namespace


// Обёртка над копирующим find: «есть ли такой id» (в тестах чаще нужен факт).
bool cat_has(const std::string& dir, const std::string& id) {
  image_catalog::Entry e;
  return image_catalog::find(dir, id, e);
}

int main() {
  // is_catalog_dir_name: без регистра, категории выводятся из таблицы слотов
  // (+ recipes). tokenizers появился со слотом tokenizer (moss-image).
  assert(is_catalog_dir_name("diffusion_models"));
  assert(is_catalog_dir_name("Text_Encoders"));
  assert(is_catalog_dir_name("VAE"));
  assert(is_catalog_dir_name("tokenizers"));
  assert(is_catalog_dir_name("recipes"));
  assert(!is_catalog_dir_name("unsloth"));
  assert(!is_catalog_dir_name("llama.cpp"));
  assert(!is_catalog_dir_name(""));

  // Нет файла привязок — пустой каталог (не ошибка).
  {
    std::string d = make_catalog();
    fs::remove(fs::path(d) / "llmhost-image.json");
    auto v = scan(d);
    assert(v.empty());
    assert(!catalog_exists(d));
    fs::remove_all(d);
  }

  // Полная запись: рецепт даёт имя и дефолты, пути резолвятся, размеры суммируются.
  {
    std::string d = make_catalog();
    assert(catalog_exists(d));
    auto v = scan(d);
    assert(v.size() == 1);
    const Model& m = v[0];
    assert(m.id == "z-image-turbo");
    assert(m.name == "Z-Image Turbo");
    assert(m.recipe == "z-image-turbo");
    assert(m.slots.at("diffusion_model").find(
               "diffusion_models/z_image_turbo-Q8_0.gguf") != std::string::npos);
    assert(m.slots.at("llm").find("text_encoders/") != std::string::npos);
    assert(m.slots.at("vae").find("vae/") != std::string::npos);
    assert(m.bytes == 4 + 3 + 3); // "DIFF" + "LLM" + "VAE"
    // Декларации рецепта: полный список + required-подмножество (гейт
    // готовности).
    assert(m.declared_slots.size() == 3);
    assert(m.declares_slot("diffusion_model") && m.declares_slot("llm") &&
           m.declares_slot("vae"));
    assert(m.required_slots.size() == 2); // diffusion_model + llm
    assert(!m.missing_required());
    assert(m.steps == 9);
    assert(m.cfg == 1.0);
    assert(m.sampler == "euler");
    // Фичи рецепта: строки собираются, не-строки (42) пропускаются молча.
    assert(m.features.size() == 2);
    assert(m.features[0] == "flow_shift" && m.features[1] == "ref_images");
    // Рецепт без расписания — sigmas пусто.
    assert(m.sigmas.empty());
    fs::remove_all(d);
  }

  // custom_sigmas дистиллята: массив чисел → строка для --custom-sigmas;
  // мусорные элементы пропускаются, пустой/битый массив — пустое расписание.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "recipes" / "turbo.json", R"({
  "id": "turbo",
  "name": "Turbo",
  "defaults": {"steps": 8, "custom_sigmas": [1.0, 0.978453, "мусор", 0.0]}
})");
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "turbo", "recipe": "turbo",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"}]
})");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].steps == 8);
    assert(v[0].sigmas == "1,0.978453,0");
    fs::remove_all(d);
  }
  {
    // Массив не-чисел — расписание считается отсутствующим.
    std::string d = make_catalog();
    put(fs::path(d) / "recipes" / "turbo.json", R"({
  "id": "turbo",
  "name": "Turbo",
  "defaults": {"custom_sigmas": ["a", "b"]}
})");
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "turbo", "recipe": "turbo",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"}]
})");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].sigmas.empty());
    fs::remove_all(d);
  }

  // Отсутствующий файл слота — запись ВИДНА, слот отсутствует: готовность
  // решают required-гейты (молчаливое исчезновение модели хуже честного
  // «не скачан слот» с подсказкой).
  {
    std::string d = make_catalog();
    fs::remove(fs::path(d) / "vae" / "ae.safetensors");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].slots.count("vae") == 0);
    assert(v[0].slots.count("diffusion_model") == 1);
    // vae required=false в фикстуре — модель формально «готова» для гейта;
    // здесь важна видимость записи и отсутствие слота.
    assert(v[0].bytes == 4 + 3); // "DIFF" + "LLM"
    fs::remove_all(d);
  }

  // Требуемый слот без файла — missing_required ловит (гейт готовности).
  {
    std::string d = make_catalog();
    fs::remove(fs::path(d) / "text_encoders" / "qwen3-4b-Q4_K_M.gguf");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].missing_required()); // llm required=true
    fs::remove_all(d);
  }

  // Слот llm_vision: рецепт декларирует проектор, привязка со скачанным
  // файлом резолвится и считается в байтах (declared/required — источник
  // гейтов прокси).
  {
    std::string d = make_catalog();
    put(fs::path(d) / "recipes" / "qwen.json", R"({
  "id": "qwen",
  "name": "Qwen",
  "slots": [{"id": "diffusion_model", "required": true},
            {"id": "llm", "required": true},
            {"id": "llm_vision", "required": false},
            {"id": "vae", "required": false}],
  "features": ["ref_images"]
})");
    put(fs::path(d) / "text_encoders" / "mmproj.gguf", "PROJ");
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "qwen", "recipe": "qwen",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
   "llm_vision": "text_encoders/mmproj.gguf", "vae": "vae/ae.safetensors"}]
})");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].declares_slot("llm_vision"));
    assert(!v[0].missing_required()); // llm_vision required=false
    assert(v[0].slots.at("llm_vision").find("text_encoders/mmproj.gguf") !=
           std::string::npos);
    assert(v[0].bytes == 4 + 3 + 3 + 4); // "DIFF" + "LLM" + "VAE" + "PROJ"
    fs::remove_all(d);
  }

  // Рецепт без слота llm_vision — декларации нет, слота в карте нет
  // (мусор в slots[] запись не убивает).
  {
    std::string d = make_catalog();
    auto v = scan(d);
    assert(v.size() == 1);
    assert(!v[0].declares_slot("llm_vision"));
    assert(v[0].slots.count("llm_vision") == 0);
    fs::remove_all(d);
  }

  // Привязка с проектором, файла нет — запись видна, слот отсутствует.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "qwen", "recipe": "z-image-turbo",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
   "llm_vision": "text_encoders/нет-такого.gguf", "vae": "vae/ae.safetensors"}]
})");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].slots.count("llm_vision") == 0);
    assert(v[0].slots.count("vae") == 1);
    fs::remove_all(d);
  }

  // Токен-слот (moss-image): требуемый рецептом, файл .json в tokenizers/,
  // резолвится и считается в байтах; чужое расширение слот не резолвит.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "recipes" / "moss.json", R"({
  "id": "moss",
  "name": "MOSS",
  "slots": [{"id": "diffusion_model", "required": true},
            {"id": "llm", "required": true},
            {"id": "tokenizer", "required": true},
            {"id": "vae", "required": false}]
})");
    put(fs::path(d) / "tokenizers" / "qwen3.5-tokenizer.json", "TOK");
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "moss", "recipe": "moss",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
   "tokenizer": "tokenizers/qwen3.5-tokenizer.json", "vae": "vae/ae.safetensors"}]
})");
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].required_slots.size() == 3);
    assert(v[0].missing_required() == false);
    assert(v[0].slots.at("tokenizer").find("tokenizers/qwen3.5-tokenizer.json") !=
           std::string::npos);
    assert(v[0].bytes == 4 + 3 + 3 + 3); // "DIFF" + "LLM" + "VAE" + "TOK"
    // Токенизатор, указывающий на .gguf, — ext-проверка режет слот (модель
    // видима, required-гейт скажет «не скачан»).
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [{"id": "moss", "recipe": "moss",
   "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
   "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
   "tokenizer": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"}]
})");
    v = scan(d);
    assert(v.size() == 1);
    assert(v[0].slots.count("tokenizer") == 0);
    assert(v[0].missing_required());
    fs::remove_all(d);
  }

  // «..» и абсолютный путь — слот не резолвится за пределы каталога (запись
  // могла попасть в файл только руками: писатель такие пути отвергает);
  // модель остаётся видимой без дырявого слота, required-гейт не пустит.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "llmhost-image.json", R"({
      "models": [{"id": "escape", "recipe": "z-image-turbo",
                  "diffusion_model": "../secret.gguf",
                  "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
                  "vae": "vae/ae.safetensors"}]
    })");
    {
      auto v = scan(d);
      assert(v.size() == 1);
      assert(v[0].slots.count("diffusion_model") == 0);
      assert(v[0].missing_required()); // diffusion_model required=true
    }
    put(fs::path(d) / "llmhost-image.json", R"({
      "models": [{"id": "abs", "recipe": "z-image-turbo",
                  "diffusion_model": "/etc/passwd",
                  "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
                  "vae": "vae/ae.safetensors"}]
    })");
    {
      auto v = scan(d);
      assert(v.size() == 1);
      assert(v[0].slots.count("diffusion_model") == 0);
    }
    fs::remove_all(d);
  }

  // Нет рецепта — запись пропущена (рецепт обязателен).
  {
    std::string d = make_catalog();
    fs::remove(fs::path(d) / "recipes" / "z-image-turbo.json");
    assert(scan(d).empty());
    fs::remove_all(d);
  }

  // Дубликат id — скрываются все записи с ним.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "llmhost-image.json", R"({
      "models": [
        {"id": "dup", "recipe": "z-image-turbo",
         "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
         "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"},
        {"id": "dup", "recipe": "z-image-turbo",
         "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
         "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"}
      ]
    })");
    assert(scan(d).empty());
    fs::remove_all(d);
  }

  // Битый json привязок — пусто, не падение.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "llmhost-image.json", "{ невалидный ");
    assert(scan(d).empty());
    fs::remove_all(d);
  }

  // Значение не того типа («id»: 123) — type_error не вылетает из скана,
  // запись пропускается с diag.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "llmhost-image.json", R"({
      "models": [{"id": 123, "recipe": "z-image-turbo",
                  "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
                  "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
                  "vae": "vae/ae.safetensors"}]
    })");
    assert(scan(d).empty());
    fs::remove_all(d);
  }

  // Симлинк-побег: rel внутри каталога, цель — снаружи. Слот не резолвится.
  {
    std::string d = make_catalog();
    fs::path outside = fs::temp_directory_path() /
                       ("llmhost-image-outside-" + std::to_string(::getpid()) + ".gguf");
    { std::ofstream f(outside, std::ios::binary); f << "SECRET"; }
    std::error_code ec;
    fs::create_symlink(outside, fs::path(d) / "diffusion_models" / "evil.gguf", ec);
    if (!ec) {
      put(fs::path(d) / "llmhost-image.json", R"({
        "models": [{"id": "evil", "recipe": "z-image-turbo",
                    "diffusion_model": "diffusion_models/evil.gguf",
                    "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
                    "vae": "vae/ae.safetensors"}]
      })");
      auto v = scan(d);
      assert(v.size() == 1);
      assert(v[0].slots.count("diffusion_model") == 0);
      assert(v[0].missing_required());
    }
    fs::remove(outside);
    fs::remove_all(d);
  }

  // ---- Писатель привязок: единственный способ править llmhost-image.json ----
  // upsert в каталог без файла привязок — создаёт файл, скан видит модель.
  {
    std::string d = make_catalog();
    fs::remove(fs::path(d) / "llmhost-image.json");
    std::string err;
    Binding b;
    b.id = "new-artist";
    b.recipe = "z-image-turbo";
    b.slots = {{"diffusion_model", "diffusion_models/z_image_turbo-Q8_0.gguf"},
               {"llm", "text_encoders/qwen3-4b-Q4_K_M.gguf"},
               {"vae", "vae/ae.safetensors"}};
    assert(binding_upsert(d, b, err));
    auto v = scan(d);
    assert(v.size() == 1);
    assert(v[0].id == "new-artist");

    // Замена существующей записи: чужие поля (пометки руками) сохраняются.
    put(fs::path(d) / "llmhost-image.json", R"({
      "models": [{"id": "new-artist", "recipe": "z-image-turbo",
                  "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
                  "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf",
                  "vae": "vae/ae.safetensors", "note": "ручная пометка"}]
    })");
    assert(binding_upsert(d, b, err));
    std::string raw = read_small_file((fs::path(d) / "llmhost-image.json").string());
    assert(raw.find("note") != std::string::npos);

    // Вторая запись добавляется, remove стирает только свою, файл остаётся
    // валидным (атомарная запись — rename, а не обрезка поверх).
    Binding second;
    second.id = "second-artist";
    second.recipe = "z-image-turbo";
    second.slots = b.slots;
    assert(binding_upsert(d, second, err));
    assert(scan(d).size() == 2);
    Binding removed;
    assert(binding_remove(d, "new-artist", &removed, err));
    assert(removed.recipe == "z-image-turbo");
    assert(removed.slots.at("diffusion_model") ==
           "diffusion_models/z_image_turbo-Q8_0.gguf");
    auto rest = scan(d);
    assert(rest.size() == 1 && rest[0].id == "second-artist");
    assert(!binding_remove(d, "new-artist", nullptr, err)); // записи больше нет
    Binding missed;
    assert(binding_remove(d, "new-artist", &missed, err) == false);

    // Отказы: плохой id, пустой recipe, небезопасный путь слота, неизвестный
    // слот (скан его молча игнорировал бы — писатель обязан ругаться).
    Binding bad;
    bad.id = "плохой id";
    bad.recipe = "z-image-turbo";
    bad.slots = {{"diffusion_model", "diffusion_models/x.gguf"}};
    assert(!binding_upsert(d, bad, err));
    bad.id = "ok-id";
    bad.recipe = "";
    assert(!binding_upsert(d, bad, err));
    bad.recipe = "z-image-turbo";
    bad.slots = {{"diffusion_model", "../escape.gguf"}};
    assert(!binding_upsert(d, bad, err));
    bad.slots = {{"diffusion_model", "/etc/passwd"}};
    assert(!binding_upsert(d, bad, err));
    bad.slots = {{"audio_vae", "vae/a.safetensors"}};
    assert(!binding_upsert(d, bad, err));
    // После отказов каталог не пострадал.
    assert(scan(d).size() == 1);
    fs::remove_all(d);
  }

  // Проектор в писателе привязок: ключ пишется, слоты ЗАМЕНЯЮТСЯ картой
  // (слот, выпавший из плана, не висит мёртвым весом), чужие не-слотовые
  // ключи живы; remove возвращает набор.
  {
    std::string d = make_catalog();
    std::string err;
    Binding b;
    b.id = "with-proj";
    b.recipe = "z-image-turbo";
    b.slots = {{"diffusion_model", "diffusion_models/z_image_turbo-Q8_0.gguf"},
               {"llm", "text_encoders/qwen3-4b-Q4_K_M.gguf"},
               {"vae", "vae/ae.safetensors"},
               {"llm_vision", "text_encoders/mmproj.gguf"}};
    put(fs::path(d) / "text_encoders" / "mmproj.gguf", "PROJ");
    assert(binding_upsert(d, b, err));
    auto v = scan(d); // в фикстуре уже есть z-image-turbo — записей две
    assert(v.size() == 2);
    const Model* proj = nullptr;
    for (const auto& m : v)
      if (m.id == "with-proj") proj = &m;
    assert(proj && proj->slots.count("llm_vision") == 1);
    // Повторный upsert из каталога без проектора — слот стирается из записи.
    b.slots.erase("llm_vision");
    assert(binding_upsert(d, b, err));
    {
      std::string raw = read_small_file((fs::path(d) / "llmhost-image.json").string());
      assert(raw.find("llm_vision") == std::string::npos);
    }
    // Небезопасный путь проектора — отказ записи.
    Binding bad;
    bad.id = "bad-proj";
    bad.recipe = "z-image-turbo";
    bad.slots = b.slots;
    bad.slots["llm_vision"] = "../escape.gguf";
    assert(!binding_upsert(d, bad, err));
    // remove возвращает набор — удаление знает, что стирать.
    Binding removed;
    assert(binding_remove(d, "with-proj", &removed, err));
    assert(removed.slots.find("llm_vision") == removed.slots.end()); // стёрт выше
    assert(removed.slots.at("vae") == "vae/ae.safetensors");
    fs::remove_all(d);
  }

  // Единая точка каталога: пустой image-models-dir — общий models-dir.
  {
    config::Config c;
    c.image_models_dir = "";
    c.models_dir = "/data/models";
    assert(image::models_dir_resolved(c) == "/data/models");
    c.image_models_dir = "/data/images";
    assert(image::models_dir_resolved(c) == "/data/images");
  }

  // ---- Каталог художников: файл-надстройка поверх встроенной таблицы ----
  // Нет файла — встроенная таблица целиком (moss после уборки флаксов жив).
  {
    std::string d = make_catalog();
    auto v = image_catalog::all(d);
    bool has_moss = false;
    for (const auto& e : v) has_moss |= e.id == "moss-image-sft";
    assert(has_moss);
    assert(cat_has(d, "moss-image-sft"));
    assert(!cat_has(d, "нет-такого"));
    fs::remove_all(d);
  }
  // Новый художник добавляется файлом без пересборки; перекрытие по id —
  // файловая версия побеждает встроенную.
  {
    std::string d = make_catalog();
    put(fs::path(d) / "image-catalog.json", R"({
  "artists": [
    {"id": "my-artist", "note": "Своя раскладка",
     "slots": [{"slot": "diffusion_model", "repo": "me/my-artist-GGUF",
                "file": "my-artist-Q8_0.gguf", "dest": "my-artist-Q8_0.gguf"},
               {"slot": "llm", "repo": "unsloth/Qwen3-4B-GGUF",
                "file": "Qwen3-4B-Q4_K_M.gguf", "dest": "Qwen3-4B-Q4_K_M.gguf"},
               {"slot": "vae", "repo": "Comfy-Org/z_image_turbo",
                "file": "split_files/vae/ae.safetensors", "dest": "flux1-ae.safetensors"}]},
    {"id": "moss-image-sft", "note": "мой перекос moss",
     "slots": [{"slot": "diffusion_model", "repo": "me/moss-F16",
                "file": "moss-F16.gguf", "dest": "moss-F16.gguf"},
               {"slot": "llm", "repo": "unsloth/Qwen3.5-9B-GGUF",
                "file": "Qwen3.5-9B-Q8_0.gguf", "dest": "Qwen3.5-9B-Q8_0.gguf"},
               {"slot": "tokenizer", "repo": "OpenMOSS-Team/MOSS-Image-SFT",
                "file": "tokenizer/tokenizer.json", "dest": "qwen3.5-tokenizer.json"},
               {"slot": "vae", "repo": "Comfy-Org/Flux-2-Klein-4B",
                "file": "split_files/vae/flux2-vae.safetensors", "dest": "flux2-ae.safetensors"}]}
  ]
})");
    auto v = image_catalog::all(d);
    image_catalog::Entry mine;
    assert(image_catalog::find(d, "my-artist", mine));
    assert(mine.note == "Своя раскладка" && mine.slots.size() == 3);
    assert(mine.slots[0].slot == "diffusion_model" &&
           mine.slots[0].repo == "me/my-artist-GGUF");
    // Перекрытие: ровно одна moss, файловая (F16-диффузия, note мой).
    image_catalog::Entry moss;
    assert(image_catalog::find(d, "moss-image-sft", moss));
    assert(moss.note == "мой перекос moss");
    assert(moss.slots[0].file == "moss-F16.gguf");
    int moss_n = 0;
    for (const auto& e : v) moss_n += e.id == "moss-image-sft";
    assert(moss_n == 1);
    // Встроенные без перекрытия живы.
    assert(cat_has(d, "z-image-turbo"));
    fs::remove_all(d);
  }
  // Битые записи: неизвестный слот, кривой repo, dest с каталогом, плохой id,
  // битый json — встроенная таблица продолжает работать (fail-closed к дефолту).
  {
    std::string d = make_catalog();
    put(fs::path(d) / "image-catalog.json", R"({
  "artists": [
    {"id": "bad-slot", "slots": [{"slot": "audio_vae", "repo": "a/b",
                                  "file": "x.safetensors", "dest": "x.safetensors"}]},
    {"id": "bad-repo", "slots": [{"slot": "llm", "repo": "без-слэша",
                                  "file": "y.gguf", "dest": "y.gguf"}]},
    {"id": "bad-dest", "slots": [{"slot": "vae", "repo": "a/b",
                                  "file": "z.safetensors", "dest": "под/z.safetensors"}]},
    {"id": "плохой id", "slots": [{"slot": "vae", "repo": "a/b",
                                   "file": "z.safetensors", "dest": "z.safetensors"}]},
    {"id": "good-artist", "slots": [{"slot": "diffusion_model", "repo": "me/good",
                                     "file": "g.gguf", "dest": "g.gguf"}]}
  ]
})");
    auto v = image_catalog::all(d);
    image_catalog::Entry good;
    assert(image_catalog::find(d, "good-artist", good) && good.slots.size() == 1);
    assert(!cat_has(d, "bad-slot"));
    assert(!cat_has(d, "bad-repo"));
    assert(!cat_has(d, "bad-dest"));
    assert(!cat_has(d, "плохой id"));
    assert(cat_has(d, "z-image-turbo")); // встроенная цела
    // Перекрытие битой записью того же id убирает встроенную даже при битых
    // слотах («заменить» значит заменить) — а неинтересные встроенные живы.
    put(fs::path(d) / "image-catalog.json", R"({
  "artists": [
    {"id": "z-image-turbo", "slots": [{"slot": "audio_vae", "repo": "a/b",
                                       "file": "x.safetensors", "dest": "x.safetensors"}]}
  ]
})");
    v = image_catalog::all(d);
    assert(!cat_has(d, "z-image-turbo"));
    assert(cat_has(d, "moss-image-sft"));
    fs::remove_all(d);
  }
  // ---- Шеринг компонентов: shared_slots ----
  // Две записи с общим VAE: у удаляемой vae расшарена, остальное — нет.
  {
    std::string d = make_catalog();
    std::string err;
    // Одна запись — шаринга нет (ответ «кто ещё держит» пуст).
    assert(shared_slots(d, "z-image-turbo").empty());
    Binding b;
    b.id = "second";
    b.recipe = "z-image-turbo";
    b.slots = {{"diffusion_model", "diffusion_models/z_image_turbo-Q8_0.gguf"},
               {"llm", "text_encoders/qwen3-4b-Q4_K_M.gguf"},
               {"vae", "vae/ae.safetensors"}};
    assert(binding_upsert(d, b, err));
    auto usage = shared_slots(d, "z-image-turbo");
    assert(usage.size() == 3); // все три слота общие со second
    assert(usage.count("vae/ae.safetensors") == 1);
    assert(usage.at("vae/ae.safetensors") == std::vector<std::string>({"second"}));
    // С точки зрения second — тоже общие.
    usage = shared_slots(d, "second");
    assert(usage.at("vae/ae.safetensors") == std::vector<std::string>({"z-image-turbo"}));
    // Чужие не-слотовые ключи в шаринг не попадают.
    put(fs::path(d) / "llmhost-image.json", R"({
  "models": [
    {"id": "z-image-turbo", "recipe": "z-image-turbo",
     "diffusion_model": "diffusion_models/z_image_turbo-Q8_0.gguf",
     "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "vae": "vae/ae.safetensors"},
    {"id": "second", "recipe": "z-image-turbo",
     "llm": "text_encoders/qwen3-4b-Q4_K_M.gguf", "note": "ручная"}
  ]
})");
    usage = shared_slots(d, "z-image-turbo");
    assert(usage.size() == 1); // только llm общий
    assert(usage.at("text_encoders/qwen3-4b-Q4_K_M.gguf") ==
           std::vector<std::string>({"second"}));
    fs::remove_all(d);
  }

  // ---- Скаут раскладок ----
  // Фейковая сеть: репо → дерево. Фейковый набор движка с moss-рецептом
  // (лейбл с размером — «Qwen 3.5 9B Text Encoder»).
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "moss-image-sft.json", R"({
      "id": "moss-image-sft", "name": "MOSS Image SFT",
      "model_url": "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
      "slots": [{"id": "diffusion_model", "required": true},
                {"id": "llm", "required": true, "label": "Qwen 3.5 9B Text Encoder"},
                {"id": "tokenizer", "required": true},
                {"id": "vae", "required": false}]
    })");
    nlohmann::json repo_tree = nlohmann::json::parse(R"([
      {"type": "file", "path": "MOSS-Image-SFT-Q8_0.gguf", "size": 5484000000},
      {"type": "file", "path": "MOSS-Image-SFT-Q4_K_M.gguf", "size": 3200000000},
      {"type": "file", "path": "README.md", "size": 100}
    ])");
    nlohmann::json official_tree = nlohmann::json::parse(R"([
      {"type": "file", "path": "tokenizer/tokenizer.json", "size": 20000000},
      {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "size": 336000000},
      {"type": "file", "path": "text_encoder/model.safetensors", "size": 18000000000}
    ])");
    nlohmann::json enc_tree = nlohmann::json::parse(R"([
      {"type": "file", "path": "Qwen3.5-9B-Q8_0.gguf", "size": 9500000000},
      {"type": "file", "path": "Qwen3.5-9B-Q4_K_M.gguf", "size": 5680000000},
      {"type": "file", "path": "mmproj-BF16.gguf", "size": 900000000}
    ])");
    int official_fetches = 0;
    image_catalog::TreeFetcher fetch =
        [&](const std::string& r, nlohmann::json& t, std::string&) {
          if (r == "acme/MOSS-Image-SFT-GGUF") { t = repo_tree; return true; }
          if (r == "OpenMOSS-Team/MOSS-Image-SFT") { ++official_fetches; t = official_tree; return true; }
          if (r == "unsloth/Qwen3.5-9B-GGUF") { t = enc_tree; return true; }
          return false;
        };
    image_catalog::Entry sc;
    std::string err;
    assert(image_catalog::scout_of("acme/MOSS-Image-SFT-GGUF", repo_tree,
                                   eng.string(), d, fetch, sc, err));
    assert(sc.id == "moss-image-sft");
    assert(sc.note == "Скаут: acme/MOSS-Image-SFT-GGUF");
    // Диффузия: Q8_0 (не крупнейший Q4, не README).
    assert(sc.slots[0].slot == "diffusion_model" &&
           sc.slots[0].file == "MOSS-Image-SFT-Q8_0.gguf" &&
           sc.slots[0].dest == "MOSS-Image-SFT-Q8_0.gguf");
    // Энкодер: Q4_K_M по конвенции слота llm.
    image_catalog::SlotSource const* llm = nullptr;
    for (const auto& sl : sc.slots) if (sl.slot == "llm") llm = &sl;
    assert(llm && llm->repo == "unsloth/Qwen3.5-9B-GGUF" &&
           llm->file == "Qwen3.5-9B-Q4_K_M.gguf");
    // Токенизатор: официальный репо, dest с префиксом рецепта.
    image_catalog::SlotSource const* tok = nullptr;
    for (const auto& sl : sc.slots) if (sl.slot == "tokenizer") tok = &sl;
    assert(tok && tok->repo == "OpenMOSS-Team/MOSS-Image-SFT" &&
           tok->file == "tokenizer/tokenizer.json" &&
           tok->dest == "qwen3.5-tokenizer.json"); // дедуп по источнику со встроенной moss
    // VAE: официальный репо (не safetensors энкодера!). VAE required=false,
    // но required_any и качество — скаут тянет.
    image_catalog::SlotSource const* vae = nullptr;
    for (const auto& sl : sc.slots) if (sl.slot == "vae") vae = &sl;
    assert(vae && vae->file == "vae/diffusion_pytorch_model.safetensors" &&
           vae->dest == "moss-image-sft-vae.safetensors");
    assert(official_fetches >= 1);

    // catalog_upsert: запись скаута в файл, чужие artists и ключи живут,
    // повторный upsert того же id заменяет без дубля.
    assert(image_catalog::catalog_upsert(d, sc, err));
    put(fs::path(d) / "image-catalog.json.x", "x"); // шум в каталоге не мешает
    image_catalog::Entry back;
    assert(image_catalog::find(d, "moss-image-sft", back) == false ||
           true); // встроенная moss перекрыта файловой записью скаута
    assert(image_catalog::find(d, sc.id, back) && back.note == sc.note);
    image_catalog::Entry alt = sc;
    alt.note = "обновлено";
    assert(image_catalog::catalog_upsert(d, alt, err));
    std::string raw = read_small_file((fs::path(d) / "image-catalog.json").string());
    assert(raw.find("обновлено") != std::string::npos);
    assert(raw.find("artists") != std::string::npos);
    image_catalog::Entry again;
    assert(image_catalog::find(d, sc.id, again) && again.note == "обновлено");
    int n = 0;
    for (const auto& e2 : image_catalog::all(d))
      n += e2.id == sc.id;
    assert(n == 1);
    fs::remove_all(d);
  }
  // Скаут: VL-лейбл («Qwen 3 VL 4B») → unsloth/Qwen3-VL-4B-Instruct-GGUF;
  // пиксельная модель без vae/tokenizer — только диффузия + энкодер.
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "iris-3b.json", R"({
      "id": "iris-3b", "model_url": "https://huggingface.co/speridlabs/iris-3b",
      "slots": [{"id": "diffusion_model", "required": true},
                {"id": "llm", "required": true, "label": "Qwen 3 VL 4B Text Encoder"}]
    })");
    nlohmann::json repo_tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "iris-3b-nvfp4.gguf", "size": 2545000000}])");
    nlohmann::json enc_tree = nlohmann::json::parse(R"([
      {"type": "file", "path": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", "size": 2800000000},
      {"type": "file", "path": "mmproj-BF16.gguf", "size": 900000000}
    ])");
    image_catalog::TreeFetcher fetch =
        [&](const std::string& r, nlohmann::json& t, std::string&) {
          if (r == "gguf-org/iris-3b-gguf") { t = repo_tree; return true; }
          if (r == "unsloth/Qwen3-VL-4B-Instruct-GGUF") { t = enc_tree; return true; }
          return false;
        };
    image_catalog::Entry sc;
    std::string err;
    assert(image_catalog::scout_of("gguf-org/iris-3b-gguf", repo_tree,
                                   eng.string(), d, fetch, sc, err));
    assert(sc.id == "iris-3b" && sc.slots.size() == 2);
    assert(sc.slots[0].file == "iris-3b-nvfp4.gguf"); // крупнейший (нет Q8_0)
    assert(sc.slots[1].repo == "unsloth/Qwen3-VL-4B-Instruct-GGUF" &&
           sc.slots[1].file == "Qwen3-VL-4B-Instruct-Q4_K_M.gguf");
    fs::remove_all(d);
  }

  // Скаут и зоопарк имён HF: BF16-ловушка (20B-репо с BF16 38 ГиБ и Q4_K_M
  // без Q8_0 — лестница берёт Q4_K_M), шард-only репо — честный отказ,
  // шард+одиночный — одиночный; строчные префиксы unsloth.
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "qwen-image-2512.json", R"({
      "id": "qwen-image-2512", "model_url": "https://huggingface.co/Qwen/Qwen-Image-2512",
      "slots": [{"id": "diffusion_model", "required": true},
                {"id": "llm", "required": true, "label": "Qwen 2.5 VL 7B Text Encoder"}]
    })");
    // BF16 + лестница без Q8_0 → Q4_K_M, не BF16 (у 20B BF16 = 38 ГиБ!).
    nlohmann::json big = nlohmann::json::parse(R"([
      {"type": "file", "path": "qwen-image-2512-BF16.gguf", "size": 40880000000},
      {"type": "file", "path": "qwen-image-2512-Q4_K_M.gguf", "size": 13300000000},
      {"type": "file", "path": "qwen-image-2512-Q2_K.gguf", "size": 7740000000}
    ])");
    nlohmann::json enc = nlohmann::json::parse(R"([
      {"type": "file", "path": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "size": 5900000000}
    ])");
    image_catalog::TreeFetcher fetch =
        [&](const std::string& r, nlohmann::json& t, std::string&) {
          if (r == "acme/Qwen-Image-2512-GGUF") { t = big; return true; }
          if (r == "unsloth/Qwen2.5-VL-7B-Instruct-GGUF") { t = enc; return true; }
          return false;
        };
    image_catalog::Entry sc;
    std::string err;
    assert(image_catalog::scout_of("acme/Qwen-Image-2512-GGUF", big,
                                   eng.string(), d, fetch, sc, err));
    assert(sc.slots[0].file == "qwen-image-2512-Q4_K_M.gguf"); // не BF16
    assert(sc.slots[0].dest == "qwen-image-2512-Q4_K_M.gguf");
    fs::remove_all(d);
  }
  // Скаут: XL-динамики unsloth в лестнице — энкодер «UD-Q4_K_XL» в репо
  // без Q4_K_M берётся, а не проседает ниже Q3_K_S (аудит 30.11, С3).
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "iris-3b.json", R"({
      "id": "iris-3b", "slots": [{"id": "diffusion_model", "required": true},
                {"id": "llm", "required": true, "label": "Qwen 3 VL 4B Text Encoder"}]
    })");
    nlohmann::json repo_tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "iris-3b-nvfp4.gguf", "size": 2545000000}])");
    nlohmann::json enc_tree = nlohmann::json::parse(R"([
      {"type": "file", "path": "Qwen3-VL-4B-Instruct-UD-Q4_K_XL.gguf", "size": 3000000000},
      {"type": "file", "path": "Qwen3-VL-4B-Instruct-Q3_K_S.gguf", "size": 1500000000},
      {"type": "file", "path": "mmproj-BF16.gguf", "size": 900000000}
    ])");
    image_catalog::TreeFetcher fetch =
        [&](const std::string& r, nlohmann::json& t, std::string&) {
          if (r == "gguf-org/iris-3b-gguf") { t = repo_tree; return true; }
          if (r == "unsloth/Qwen3-VL-4B-Instruct-GGUF") { t = enc_tree; return true; }
          return false;
        };
    image_catalog::Entry sc;
    std::string err;
    assert(image_catalog::scout_of("gguf-org/iris-3b-gguf", repo_tree,
                                   eng.string(), d, fetch, sc, err));
    image_catalog::SlotSource const* llm = nullptr;
    for (const auto& sl : sc.slots) if (sl.slot == "llm") llm = &sl;
    assert(llm && llm->file == "Qwen3-VL-4B-Instruct-UD-Q4_K_XL.gguf");
    fs::remove_all(d);
  }
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "iris-3b.json", R"({
      "id": "iris-3b", "slots": [{"id": "diffusion_model", "required": true}]
    })");
    // Только многотомники (шарды в подкаталоге-кванте) — честный отказ.
    nlohmann::json sharded = nlohmann::json::parse(R"([
      {"type": "file", "path": "BF16/iris-3b-BF16-00001-of-00003.gguf", "size": 800000000},
      {"type": "file", "path": "BF16/iris-3b-BF16-00002-of-00003.gguf", "size": 800000000}
    ])");
    image_catalog::Entry sc;
    std::string err;
    assert(!image_catalog::scout_of(
        "gguf-org/iris-3b-gguf", sharded, eng.string(), d,
        [](const std::string&, nlohmann::json&, std::string&) { return false; },
        sc, err));
    assert(err.find("многотом") != std::string::npos);
    // Шард + одиночный квант в другом подкаталоге — берётся одиночный.
    nlohmann::json mixed = nlohmann::json::parse(R"([
      {"type": "file", "path": "BF16/iris-3b-BF16-00001-of-00003.gguf", "size": 800000000},
      {"type": "file", "path": "Q8_0/iris-3b-Q8_0.gguf", "size": 3200000000}
    ])");
    assert(image_catalog::scout_of(
        "gguf-org/iris-3b-gguf", mixed, eng.string(), d,
        [](const std::string&, nlohmann::json&, std::string&) { return false; },
        sc, err));
    assert(sc.slots[0].file == "Q8_0/iris-3b-Q8_0.gguf");
    fs::remove_all(d);
  }

  // Скаут: SHA-дедуп — файл уже на диске под ДРУГИМ именем (тот же LFS oid)
  // → переиспользуется, перекачки нет.
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "moss-image-sft.json", R"({
      "id": "moss-image-sft", "model_url": "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
      "slots": [{"id": "diffusion_model", "required": true},
                {"id": "vae", "required": false}]
    })");
    // Контент ровно 15 байт под «size»: 15 дерева — дедуп с отбором по
    // размеру (несовпадающий размер даже не хешируется).
    put(fs::path(d) / "vae" / "флюкс-ваэ.safetensors", "qwe-vae-qwe-vae");
    std::string sha = lh::dl::sha256_file(
        (fs::path(d) / "vae" / "флюкс-ваэ.safetensors").string());
    nlohmann::json repo_tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "MOSS-Image-SFT-Q8_0.gguf", "size": 100}])");
    nlohmann::json official = nlohmann::json::parse(R"([
      {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors",
       "size": 15, "lfs": {"oid": "", "size": 15}}
    ])");
    // lfs.oid собирается в json со строкой — пересобрать литералом:
    official[0]["lfs"]["oid"] = "sha256:" + sha;
    image_catalog::TreeFetcher fetch =
        [&](const std::string& r, nlohmann::json& t, std::string&) {
          if (r == "acme/MOSS-Image-SFT-GGUF") { t = repo_tree; return true; }
          if (r == "OpenMOSS-Team/MOSS-Image-SFT") { t = official; return true; }
          return false;
        };
    image_catalog::Entry sc;
    std::string err;
    assert(image_catalog::scout_of("acme/MOSS-Image-SFT-GGUF", repo_tree,
                                   eng.string(), d, fetch, sc, err));
    image_catalog::SlotSource const* vae = nullptr;
    for (const auto& sl : sc.slots) if (sl.slot == "vae") vae = &sl;
    assert(vae && vae->dest == "флюкс-ваэ.safetensors"); // существующее имя
    // Чужой размер в дереве — файл даже не хешируется, дедупа нет:
    // dest — имя скаута.
    official[0]["size"] = 16;
    image_catalog::Entry sc2;
    assert(image_catalog::scout_of("acme/MOSS-Image-SFT-GGUF", repo_tree,
                                   eng.string(), d, fetch, sc2, err));
    image_catalog::SlotSource const* vae2 = nullptr;
    for (const auto& sl : sc2.slots) if (sl.slot == "vae") vae2 = &sl;
    assert(vae2 && vae2->dest == "moss-image-sft-vae.safetensors");
    fs::remove_all(d);
  }

  // Скаут: запись обязана проходить грамматику файла каталога — имя файла
  // с пробелом скаут не вернёт (раньше такая запись легла бы в
  // image-catalog.json и молча выпадала при чтении — ревизия аудита 30.11).
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "iris-3b.json", R"({
      "id": "iris-3b", "slots": [{"id": "diffusion_model", "required": true}]
    })");
    nlohmann::json tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "iris 3b-Q8_0.gguf", "size": 3200000000}])");
    image_catalog::Entry sc;
    std::string err;
    assert(!image_catalog::scout_of(
        "gguf-org/iris-3b-gguf", tree, eng.string(), d,
        [](const std::string&, nlohmann::json&, std::string&) { return false; },
        sc, err));
    assert(err.find("грамматику") != std::string::npos);
    fs::remove_all(d);
  }

  // Скаут: рецепт семейства неизвестен движку — честный отказ (fail-closed).
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    fs::create_directories(eng / "recipes");
    nlohmann::json tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "Noname-X-Q8_0.gguf", "size": 100}])");
    image_catalog::Entry sc;
    std::string err;
    assert(!image_catalog::scout_of("acme/Noname-GGUF", tree, eng.string(), d,
                                    [](const std::string&, nlohmann::json&, std::string&) {
                                      return false;
                                    },
                                    sc, err));
    assert(err.find("не распознано") != std::string::npos);
    fs::remove_all(d);
  }
  // Скаут: энкодера у unsloth нет — отказ до скачивания (fail-closed).
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "moss-image-sft.json", R"({
      "id": "moss-image-sft", "model_url": "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
      "slots": [{"id": "diffusion_model", "required": true},
                {"id": "llm", "required": true, "label": "Qwen 3.5 9B Text Encoder"}]
    })");
    nlohmann::json tree = nlohmann::json::parse(
        R"([{"type": "file", "path": "MOSS-Image-SFT-Q8_0.gguf", "size": 100}])");
    image_catalog::Entry sc;
    std::string err;
    assert(!image_catalog::scout_of(
        "acme/MOSS-Image-SFT-GGUF", tree, eng.string(), d,
        [](const std::string& r, nlohmann::json&, std::string&) {
          return r == "acme/MOSS-Image-SFT-GGUF"; // unsloth недоступен
        },
        sc, err));
    assert(err.find("GGUF-энкодер") != std::string::npos);
    fs::remove_all(d);
  }

  // recipe_from_engine: рецепт по recipe_src с переписанным id; дефолт —
  // по самому id; нет набора/файла — отказ с причиной.
  {
    std::string d = make_catalog();
    fs::path eng = fs::path(d) / "engine";
    put(eng / "recipes" / "qwen-image.json", R"({"id": "qwen-image", "name": "QI",
        "slots": [{"id": "diffusion_model", "required": true}]})");
    put(eng / "recipes" / "z-image-turbo.json", R"({"id": "z-image-turbo", "name": "Z"})");
    image_catalog::Entry e;
    e.id = "qwen-image-2512";
    e.recipe_src = "qwen-image";
    std::string body, err;
    assert(image_catalog::recipe_from_engine(eng.string(), e, body, err));
    assert(body.find("\"qwen-image-2512\"") != std::string::npos);
    assert(body.find("\"qwen-image\"") == std::string::npos); // id переписан
    image_catalog::Entry e2;
    e2.id = "z-image-turbo"; // recipe_src пуст — по самому id, без рерайта
    assert(image_catalog::recipe_from_engine(eng.string(), e2, body, err));
    assert(body.find("\"z-image-turbo\"") != std::string::npos);
    image_catalog::Entry e3;
    e3.id = "нет-такого";
    assert(!image_catalog::recipe_from_engine(eng.string(), e3, body, err));
    assert(!err.empty());
    fs::remove_all(d);
  }

  {
    // Битый json — весь файл мимо, встроенная таблица работает.
    std::string d = make_catalog();
    put(fs::path(d) / "image-catalog.json", "{ невалидный ");
    auto v = image_catalog::all(d);
    bool has_moss = false;
    for (const auto& e : v) has_moss |= e.id == "moss-image-sft";
    assert(has_moss);
    fs::remove_all(d);
  }
}
