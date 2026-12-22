// Скачивание моделей с HuggingFace: /v0/pull "org/repo" (+ фильтр файлов) —
// llama-модели в models_dir; kind=image — художники в image-каталог (встроенный
// каталог image_catalog или репо с конвенцией recipes/ + категории). Один
// single-flight стейт на оба вида: прогресс /v0/pull общий, поле kind различает.
// SHA256 берётся из LFS-метаданных (paths-info), докачка и проверка — в download.cpp.
#pragma once
#include "pull_plan.h"

#include <cstdint>
#include <string>
#include <vector>

namespace lh::pull {

// Опции пулла — структурой, не позиционными bool. companions=false
// («companions off») — без доклейки спутников (MTP/проекция): квант
// разрешается как раньше (алиасу — recommended). Image-слоты required,
// ключ к ним не относится.
struct PullOpts {
  bool companions = true;
};


// false — ошибка параметров (синхронно, без потока); true — скачивание запущено (202).
bool start(const std::string& repo_in, const std::string& file_filter, std::string& err,
           const PullOpts& opts = {});

// Пак descriptor-семьи (basalt): репозиторий каталога + file — имя файла
// пака в репо (у репо бывает несколько вариантов-квантов — уточняет выбор;
// пусто — ровно один вариант). План «контейнер+части», раскладка dest —
// org/repo/, механика одна с llama-веткой. false — err (400).
bool start_family(const std::string& repo, const std::string& file_filter,
                  std::string& err);

// Image-модель («художник»): repo_or_alias — имя во встроенном каталоге
// (image_catalog) или «org/repo» с раскладкой-конвенцией (recipes/*.json +
// diffusion_models/ + text_encoders/ + vae/, по одному файлу на слот).
// По завершении — привязка в llmhost-image.json (+ рецепт), модель сразу
// видна в /v0/image и селекторе прокси. false/true — как в start.
bool start_image(const std::string& repo_or_alias, std::string& err);

// Смета до старта: план (items с kind: trunk|mtp|mmproj у llm, слот у image),
// итоговый объём — до первого скачанного байта. Сеть — только метаданные HF
// (карточка, деревья; секунды). Состояние пулла не трогается и single-flight
// не занимается — смета работает и во время идущего скачивания; image-скаут
// раскладку НЕ записывает (побочных следов нет). kind — «llm»|«image»;
// false — err называет причину (400 без 202-и-молчания).
struct PlanResult {
  std::string repo;    // резолвленный репозиторий (llm); image — как названо
  std::string filter;  // итоговый фильтр (llm); image — пусто
  std::vector<lh::PlanItem> items;
  uint64_t total = 0;
};
bool dry_run(const std::string& repo_in, const std::string& file_filter,
             const std::string& kind, bool companions_on, PlanResult& plan,
             std::string& err);
std::string plan_json(const PlanResult& plan);

// state: idle | resolving | downloading | done | error | stopped (+ kind:
// llm|image, done/total/speed/error; поле stopping — пока отмена не дошла
// до конца)
std::string status_json();
bool busy();

// Остановить идущее скачивание: curl глушится на ближайшем тике прогресса
// (≤250 мс), .part остаётся на диске — повторный pull докачивает. false —
// скачивание не идёт (err с причиной). Конечное состояние — stopped.
bool cancel(std::string& err);

// Недокачанная загрузка: <models_dir>\<org>\<repo>\<файл>.part. Появляется,
// когда скачивание оборвалось (обрыв связи, перезапуск llmhost); докачивается
// через start(repo, file) — curl продолжает с места останова.
struct PartDownload {
  std::string path;  // путь .part
  std::string file;  // целевое имя (без .part)
  std::string repo;  // "org/repo" для докачки; пусто — путь не разложить
  uint64_t size = 0;  // сколько уже скачано
};

// Сканировать папку моделей на .part-хвосты (для меню трея).
std::vector<PartDownload> scan_parts(const std::string& models_dir);

} // namespace lh::pull
