// Каталог HuggingFace: поиск GGUF-репозиториев и предиктивная оценка «влезет ли»
// до скачивания. Точную прикидку даёт настоящий заголовок .gguf, дочитанный
// из сети Range-запросом (первые 512 КБ); пока его нет — вилка по имени модели
// (catalog_est.h). Ответы — готовые JSON для control API и окна каталога.
#pragma once
#include <string>

namespace lh::catalog {

// Переопределения секции модели для светофора: ручной ctx/cache-type/ubatch —
// оценка судит ту загрузку, которая поедет с секцией, а не общие ключи.
// Нули/пусто — ключей нет (репо не скачан или секция пуста).
struct FitOv {
  int ctx = 0;              // ручной ctx-size (≥256 — пин)
  int ubatch = 0;           // ручной ubatch (0 — глобальный ключ)
  std::string cache_type;   // f16/q8_0/q4_0; пусто — политика умной настройки
};

// Поиск: q — текст, limit ≤ 50. JSON {"results":[...]} либо err.
std::string search_json(const std::string& q, int limit, std::string& err);

// Один репозиторий: список квантов с размерами, светофор и рекомендация.
// JSON {"repo":..., "files":[...]} либо err.
std::string detail_json(const std::string& repo, std::string& err,
                        const FitOv& ov = {});

} // namespace lh::catalog
