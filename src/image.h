// Каталог image-моделей (второй движок — sd-server из stable-diffusion.cpp).
// Раскладка каталога — категориями sd-server; список категорий выводится из
// таблицы слотов ниже + recipes/. Рецепт — источник правды о слотах и дефолтах
// генерации, но НЕ об именах файлов: их выбирает клиент при загрузке, а парсер
// рецептов отвергает неизвестные поля (check_keys в апстриме) — расширить его
// привязками нельзя. Поэтому привязка «модель → файлы слотов» живёт отдельно,
// в llmhost-image.json в корне каталога: единственный источник правды о
// привязках, ребёнку sd-server он не виден (не рецеп — сканером игнорируется).
// Рецепт для записи обязателен; битые записи пропускаются с diag в журнал.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <utility>

#include "config.h"

namespace lh::image {

// --- Таблица слотов — единая точка правды о слотах -------------------------
// Слот рецепта sd-server → категория каталога, CLI-флаг ребёнка, требуемое
// расширение. Новый слот = строка таблицы; вся проводка (скан, pull, спавн,
// рантайм-смена, удаление, гейты готовности) едет по карте «слот → путь»,
// код не трогается. Прецедент: tokenizer (moss-image-sft) — первый слот,
// добавленный без правок вне таблицы.
struct SlotSpec {
  const char* id;       // имя в рецепте, привязке и models{} ребёнка
  const char* category; // каталог image-каталога (= категория sd-server)
  const char* flag;     // CLI-флаг ребёнка при спавне
  const char* ext;      // требуемое расширение (нижний регистр) или nullptr
};

inline constexpr SlotSpec kSlots[] = {
    {"diffusion_model", "diffusion_models", "--diffusion-model", ".gguf"},
    {"llm", "text_encoders", "--llm", ".gguf"},
    {"llm_vision", "text_encoders", "--llm_vision", ".gguf"},
    {"tokenizer", "tokenizers", "--tokenizer", ".json"},
    {"vae", "vae", "--vae", nullptr},
};

inline const SlotSpec* slot_spec_of(const std::string& id) {
  for (const auto& s : kSlots)
    if (id == s.id) return &s;
  return nullptr;
}

// Категория каталога по слоту (pull): nullptr — слот не из таблицы.
inline const char* category_of_slot(const std::string& id) {
  const SlotSpec* s = slot_spec_of(id);
  return s ? s->category : nullptr;
}

// CLI-флаг ребёнка по слоту (спавн): nullptr — слот не из таблицы.
inline const char* flag_of_slot(const std::string& id) {
  const SlotSpec* s = slot_spec_of(id);
  return s ? s->flag : nullptr;
}

// Каталог image-моделей: image-models-dir, а пусто — общий models_dir.
// Единая точка: спавн ребёнка, pull image-моделей и удаление обязаны
// сходиться в один каталог, иначе привязки и файлы разъезжаются.
std::string models_dir_resolved(const config::Config& cfg);

// Корректный id модели/рецепта: [A-Za-z0-9._-], 1..128 символов. Правило
// одно для скана, писателя привязок и id из репо-конвенции.
bool id_ok(const std::string& s);

// Имя верхнеуровневого каталога-категории sd-server? Выводится из таблицы
// слотов + recipes. Потребители: сканер llama-реестра (modelreg) не должен
// индексировать эти каталоги — энкодеры легитимные GGUF (мусорные
// «чат-модели»), VAE — «не gguf»-карты, tokenizer.json — вовсе не модель.
bool is_catalog_dir_name(const std::string& name);

// Одна модель каталога: слоты, резолвленные по файлам на диске. Запись видна,
// даже если требуемый слот не скачан (молчаливое исчезновение модели хуже
// честного отказа) — готовность решают required-гейты прокси/загрузки.
struct Model {
  std::string id;        // уникальный id из llmhost-image.json
  std::string recipe;    // id рецепта (recipes/<recipe>.json)
  std::string name;      // человекочитаемое имя (из рецепта, иначе id)
  std::map<std::string, std::string> slots; // слот → абсолютный путь
  // Слоты, декларированные рецептом (все из "slots"[]), и требуемые из них
  // (required=true). Гейт готовности: required без файла в slots — заведомый
  // отказ ребёнка; генерация/загрузка отвечают 400 «lhctl image pull»,
  // ребёнок не будится.
  std::vector<std::string> declared_slots;
  std::vector<std::string> required_slots;
  bool declares_slot(const std::string& id) const {
    for (const auto& s : declared_slots)
      if (s == id) return true;
    return false;
  }
  bool missing_required() const {
    for (const auto& s : required_slots)
      if (!slots.count(s)) return true;
    return false;
  }
  uint64_t bytes = 0; // сумма весов — предполёт VRAM image-движка
  // Дефолты генерации из рецепта (ребёнку — CLI-дефолтами; -1/пусто — нет).
  int steps = -1;
  double cfg = -1.0;
  std::string sampler;
  std::string scheduler;
  // Расписание сигм из defaults.custom_sigmas (дистилляты с фиксированным
  // графиком шагов — qwen-image-2.1-turbo), «1.0,0.97,…,0.0»; пусто — рецепту
  // расписание не нужно, ребёнок считает сигмы сам.
  std::string sigmas;
  // context.model_args из рецепта — пер-арочные флаги движка (edit-2511:
  // «qwen_image_zero_cond_t=true», без которого апстрим обещает деградацию
  // редактирования; в GGUF это KV-флаг, автодетектом по тензорам не ловится).
  // Спавн пробрасывает --model-args; рантайм-смена применяет контекст сама;
  // пусто — рецепту контекст не нужен.
  std::string model_args;
  // Фичи рецепта (массив «features» — тот же словарь, что у sd-server:
  // ref_images, img_cfg, flow_shift…). Прокси гейтит /v1/images/edits по
  // наличию «ref_images»: апстрим на моделях без фичи падает на GGML_ASSERT
  // (z_image.hpp:808, инцидент 09.11).
  std::vector<std::string> features;
};

// Скан каталога: llmhost-image.json + рецепты. Нет файла привязок — пустой
// каталог (не ошибка: движок просто не настроен). Пути слотов — относительно
// dir; абсолютные, «..» и control-символы — отказ записи. Ключ записи, не
// являющийся слотом таблицы, игнорируется (чужие пометки не ломают скан).
std::vector<Model> scan(const std::string& dir);

// Есть ли файл привязок (настроен ли движок хоть на одну модель).
bool catalog_exists(const std::string& dir);

// Запись привязки «модель → файлы слотов» — единственный писатель
// llmhost-image.json (pull дописывает, удаление стирает). Пути относительно
// dir. Слоты записи ЗАМЕНЯЮТСЯ картой b.slots (pull синхронизирует набор по
// плану — мёртвые слоты прошлых пуллов не живут в файле), чужие не-слотовые
// ключи существующей записи сохраняются; запись атомарная (tmp+rename).
struct Binding {
  std::string id, recipe;
  std::map<std::string, std::string> slots; // слот → путь (пустых значений нет)
};

// Дописать/заменить запись с этим id. false — err (плохой id/рецепт/слот,
// битый существующий файл, отказ записи).
bool binding_upsert(const std::string& dir, const Binding& b, std::string& err);

// Убрать запись. Найденная запись возвращается в removed (может быть nullptr).
// false — записи нет или err.
bool binding_remove(const std::string& dir, const std::string& id, Binding* removed,
                    std::string& err);

// Шеринг компонентов: какие rel-пути слотов записи id используют ДРУГИЕ
// записи (VAE/энкодеры/проекторы общие у семейств). Вызывается ДО
// binding_remove — удаление держит расшаренные файлы на диске и называет
// в отчёте, кого они держат. rel-путь → список чужих id.
std::map<std::string, std::vector<std::string>> shared_slots(const std::string& dir,
                                                             const std::string& id);

} // namespace lh::image
