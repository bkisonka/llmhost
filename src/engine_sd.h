// Image-движок (sd-server): доустановка из релизного ассета проекта. Второе
// семейство на общем низе engine_install.h; правила llama сохранены:
// манифест рядом с программой (manifest-sd.json) — единственный источник
// url+sha256, хост зафиксирован префиксом, установка = скачать (докачка,
// SHA256) → распаковать → стадия по VERSION-файлу → promote поверх.
// Отличия от llama: llama-резидентов установка не трогает (quiesce не нужен,
// llama-загрузки гейтом всё равно придерживаются), рецепты меняются атомарной
// подменой каталога — устаревшие не выживают (пин обновления = VERSION).
// Каталог установки один с ручной сборкой build_sd_server.sh —
// <app_dir>/engine/sd/, бинарник + recipes/ рядом (contract
// image_catalog::recipe_from_engine).
#pragma once

#include "engine.h"

#include <string>
#include <vector>

namespace lh::sd_engine {

#ifdef _WIN32
inline constexpr const char* kSdServerExe = "sd-server.exe";
#else
inline constexpr const char* kSdServerExe = "sd-server";
#endif

// Каталог установки image-движка: <app_dir>/engine/sd.
std::string engine_dir();

// Движок в штатном месте (бинарник на месте; пути из config (image-engine)
// и PATH здесь не учитываются — это зона sup_image::image_engine_path).
bool installed();
// Пин установленного (файл VERSION рядом с бинарником); пусто — нет/не читается.
std::string installed_pin();
// Идёт установка (downloading|extracting).
bool busy();
// state/build/done/total/speed/error + found/path/pin/release.
std::string status_json();

// Сборки манифеста (маршрут: неизвестный id — 404 до занятости).
std::vector<std::string> manifest_builds();

// Установка из манифеста: блокирующая, из worker-потока control
// (202-паттерн POST /v0/engine). Бронь GateTicket(Install) обычно
// приезжает готовой: обработчик /v0/engine/sd берёт её в HTTP-потоке
// до проверок занятости (проверка художника атомарна с бронёй) и
// передаёт сюда; пустой тикет — берём сами (прямой вызов в обход HTTP).
bool install(const std::string& build, std::string& err,
             engine::GateTicket gate = {});

// Сеть отделена для теста: готовый архив (sha256 проверен скачиванием),
// ожидаемый пин → стадия → приёмник. Рецепты — атомарная подмена каталога,
// остальное — promote. На Windows не собирается (v1 — Linux-ассеты).
bool install_from_pkg(const std::string& pkg, const std::string& dest,
                      const std::string& expected_release, std::string& err);

} // namespace lh::sd_engine
