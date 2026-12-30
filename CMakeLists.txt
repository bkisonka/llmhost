cmake_minimum_required(VERSION 3.20)
project(llmhost C CXX)

# Заморозка beta 12: без SO_REUSEPORT два демона на одном порту — честный EADDRINUSE.
add_compile_definitions(LH_NO_REUSEPORT)
# Заморозка beta 12: format(printf) на logf + ошибки формата —
# std::string в varargs и счёт аргументов ловятся компилятором.
add_compile_options(-Werror=format)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if (WIN32)
  add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
  # Статический рантайм (/MT): публичный zip должен запускаться на чистой
  # Windows без Visual C++ Redistributable (проверено: /MD импортировал
  # VCRUNTIME140.dll). Рост exe ~0,3 МБ — несущественно.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Статическая линковка релизных бинарей (Linux): аналогично /MT на Windows
# выше — тарболл запускается на любом дистрибутиве без системных зависимостей.
# В процессе весь HTTP ходит на числовые адреса, DNS/TLS делает внешний curl,
# dlopen(NVML/Vulkan) из статического glibc работает (проверено смоком).
option(LLMHOST_STATIC "Статически линковать llmhostd и lhctl (Linux-релиз)" OFF)

# Ядро без UI: демон llmhostd и (на Windows) GUI-приложение собирают одни и те
# же файлы. На Linux UI-файлов нет вовсе: tray/chatui/catalogui/wizard живут
# только в Windows-репо.
set(CORE_SRC
  src/util.cpp
  src/config.cpp
  src/gguf.cpp
  src/modelreg.cpp
  src/image.cpp
  src/image_catalog.cpp
  src/checkpoint.cpp
  src/quality.cpp
  src/mtp.cpp
  src/hw.cpp
  src/fit.cpp
  src/catalog.cpp
  src/proc.cpp
  src/download.cpp
  src/engine.cpp
  src/engine_sd.cpp
  src/family_runtime.cpp
  src/family_pipes.cpp
  src/pull.cpp
  src/bench.cpp
 
  src/sup_plan.cpp
  src/sup_overrides.cpp
  src/sup_spawn.cpp
  src/sup_draft.cpp
  src/sup_status.cpp
  src/sup_state.cpp
  src/sup_harness.cpp
  src/sup_watch.cpp
  src/sup_image.cpp
  src/supervisor.cpp
  src/profiles.cpp
  src/proxy.cpp
  src/control.cpp
  src/metrics.cpp
)

# Headless-демон: держит llama-server и даёт системе OpenAI-совместимый
# endpoint (:openai_port) и control API (:control_port).
add_executable(llmhostd
  src/daemond.cpp
  src/tokens.cpp
  ${CORE_SRC}
)
target_include_directories(llmhostd PRIVATE vendor src)
if (WIN32)
  target_link_libraries(llmhostd PRIVATE ws2_32 winhttp bcrypt advapi32 shell32 user32 gdi32 psapi)
  target_sources(llmhostd PRIVATE vendor/miniz.c)
  if (MSVC)
    set_source_files_properties(vendor/miniz.c PROPERTIES COMPILE_OPTIONS "/w")
  else()
    # mingw: рантайм-DLL (libstdc++-6/libgcc_s_seh) не тащим за собой —
    # вшиваем; на чистой Windows машине их нет.
    target_link_options(llmhostd PRIVATE -static-libgcc -static-libstdc++)
  endif()
else()
  find_package(Threads REQUIRED)
  target_link_libraries(llmhostd PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if (LLMHOST_STATIC)
    target_link_options(llmhostd PRIVATE -static)
  endif()
endif()

# manifest.json нужен демону рядом с бинарником (пины сборок движка).
# Только затравка: в живом билд-каталоге манифест принадлежит каналу
# «lhctl engine update» — пересборка его не трогает (cmake/manifest_seed.cmake).
# manifest-sd.json — то же для image-движка (канал «lhctl engine install sd»),
# manifest-anorthite.json — для anorthite (глубокий форк basalt; descriptor-семья).
# Имена артефактов исходного проекта не переименовываются: бинарь движка
# bin/basalt, каталог engine/basalt, паки .basalt.
add_custom_command(TARGET llmhostd POST_BUILD
  COMMAND ${CMAKE_COMMAND}
          -DSRC=${CMAKE_SOURCE_DIR}/manifest.json
          -DDST=$<TARGET_FILE_DIR:llmhostd>
          -P ${CMAKE_SOURCE_DIR}/cmake/manifest_seed.cmake
  COMMAND ${CMAKE_COMMAND}
          -DSRC=${CMAKE_SOURCE_DIR}/manifest-sd.json
          -DDST=$<TARGET_FILE_DIR:llmhostd>
          -P ${CMAKE_SOURCE_DIR}/cmake/manifest_seed.cmake
  COMMAND ${CMAKE_COMMAND}
          -DSRC=${CMAKE_SOURCE_DIR}/manifest-anorthite.json
          -DDST=$<TARGET_FILE_DIR:llmhostd>
          -P ${CMAKE_SOURCE_DIR}/cmake/manifest_seed.cmake)

if (WIN32)
  # GUI-приложение Windows (трей + чат): то же ядро + UI-слой. На Linux не собирается.
  add_executable(llmhost WIN32
    src/main.cpp
    ${CORE_SRC}
    src/catalogui.cpp
    src/chatui.cpp
    src/tray.cpp
    src/wizard.cpp
    src/app.rc
  )
  target_include_directories(llmhost PRIVATE vendor src)
  target_link_libraries(llmhost PRIVATE ws2_32 winhttp bcrypt advapi32 shell32 user32 gdi32 comctl32 comdlg32 dwmapi pdh)
  if (MSVC)
    target_compile_options(llmhost PRIVATE /W4 /permissive- /utf-8)
    target_link_options(llmhost PRIVATE "/MANIFEST:NO")
  endif()
endif()

# Консольный клиент control API: status / models / load / unload / quit.
# termui — панели/таблицы для интерактивного вывода (пайпы не задеты).
add_executable(lhctl src/lhctl.cpp src/util.cpp src/termui.cpp src/tui.cpp)
target_include_directories(lhctl PRIVATE vendor src)
if (WIN32)
  target_link_libraries(lhctl PRIVATE ws2_32 winhttp bcrypt advapi32 shell32 user32 gdi32)
  if (MSVC)
    target_compile_options(lhctl PRIVATE /W4 /permissive- /utf-8)
  endif()
else()
  find_package(Threads REQUIRED)
  target_link_libraries(lhctl PRIVATE Threads::Threads)
  if (LLMHOST_STATIC)
    target_link_options(lhctl PRIVATE -static)
  endif()
endif()

enable_testing()

# Тест парсера GGUF: файл создаётся сам из байтов — бинарных фикстур в репозитории нет.
add_executable(gguf_test tests/gguf_test.cpp src/gguf.cpp src/util.cpp)
target_include_directories(gguf_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(gguf_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(gguf_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME gguf COMMAND gguf_test)

add_executable(fit_test tests/fit_test.cpp src/fit.cpp)
target_include_directories(fit_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(fit_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME fit COMMAND fit_test)

add_executable(planner_ml_test tests/planner_ml_test.cpp)
target_include_directories(planner_ml_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(planner_ml_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME planner_ml COMMAND planner_ml_test)

# Контур «planner: auto» — header-only (датасет пар, ridge-обучатель,
# состояние цикла): util.cpp за app_dir/read_small_file.
add_executable(planner_train_test tests/planner_train_test.cpp src/util.cpp)
target_include_directories(planner_train_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(planner_train_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(planner_train_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME planner_train COMMAND planner_train_test)

add_executable(config_test tests/config_test.cpp src/config.cpp src/util.cpp)
target_include_directories(config_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(config_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(config_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME config COMMAND config_test)

add_executable(util_test tests/util_test.cpp src/util.cpp)
target_include_directories(util_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(util_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(util_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME util COMMAND util_test)

# Эвристики каталога — header-only, сетевое не тестируем: только чистые функции.
add_executable(catalog_test tests/catalog_test.cpp)
target_include_directories(catalog_test PRIVATE src)
if (MSVC)
  target_compile_options(catalog_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME catalog COMMAND catalog_test)

# Выбор языка интерфейса: приоритет LH_LANG → хинт конфига → локаль; фолбэк tr().
add_executable(i18n_test tests/i18n_test.cpp)
target_include_directories(i18n_test PRIVATE src)
if (MSVC)
  target_compile_options(i18n_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME i18n COMMAND i18n_test)

# Лестница попыток загрузки — тоже header-only.
add_executable(plan_test tests/plan_test.cpp)
target_include_directories(plan_test PRIVATE src)
if (MSVC)
  target_compile_options(plan_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME plan COMMAND plan_test)

# Разбор аргументов lhctl (cli_args.h, header-only): справка и незнакомые
# ключи не становятся позиционными аргументами (инцидент 03.12: `engine
# update --help` выполнил обновление и сдвинул пин рабочего сервера).
add_executable(cli_args_test tests/cli_args_test.cpp)
target_include_directories(cli_args_test PRIVATE src)
if (MSVC)
  target_compile_options(cli_args_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME cli_args COMMAND cli_args_test)

# Настройки думания из тела chat-запроса как kwargs шаблона (chat_kwargs.h,
# header-only): правила python-оракула (openai_to_messages — блок kwargs) против
# напечатанных оракулом ожиданий.
add_executable(chat_kwargs_test tests/chat_kwargs_test.cpp)
target_include_directories(chat_kwargs_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(chat_kwargs_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME chat_kwargs COMMAND chat_kwargs_test)

# Потолок ответа и причина завершения пайпового пути (pipe_cap.h, header-only):
# правила python-оракула (_checked_max_tokens, finish_reason) против напечатанных
# оракулом ожиданий.
add_executable(pipe_cap_test tests/pipe_cap_test.cpp)
target_include_directories(pipe_cap_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(pipe_cap_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pipe_cap COMMAND pipe_cap_test)

# stop-механика пайпового пути (pipe_stop.h): stop_strings и StopMatcher
# оракула (serve/util/text.py) против напечатанных оракулом ожиданий.
add_executable(pipe_stop_test tests/pipe_stop_test.cpp)
target_include_directories(pipe_stop_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(pipe_stop_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pipe_stop COMMAND pipe_stop_test)

# logit_bias пайпового пути (pipe_logit_bias.h): normalize/engine_key/checked
# оракула (serve/api/logit_bias.py) против напечатанных оракулом ожиданий.
add_executable(pipe_logit_bias_test tests/pipe_logit_bias_test.cpp)
target_include_directories(pipe_logit_bias_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(pipe_logit_bias_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pipe_logit_bias COMMAND pipe_logit_bias_test)

# Параметры сэмплинга пайпового запроса (pipe_sampling.h, header-only): проверка
# значений, n и хвост строки запроса — против напечатанных оракулом ожиданий.
add_executable(pipe_sampling_test tests/pipe_sampling_test.cpp)
target_include_directories(pipe_sampling_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(pipe_sampling_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pipe_sampling COMMAND pipe_sampling_test)

# Разметка вызова инструмента (pipe_markup.h, header-only): удержание текста
# от открывающей разметки, «мёртвый» хвост, поправка для повтора — порт
# serve/markup.py оракула.
add_executable(pipe_markup_test tests/pipe_markup_test.cpp)
target_include_directories(pipe_markup_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(pipe_markup_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pipe_markup COMMAND pipe_markup_test)

# Грамматика переопределений (overrides_kv.h, header-only): парсер INI,
# редактор секции, дрейф-гвард ключей, precision-first.
add_executable(overrides_test tests/overrides_test.cpp)
target_include_directories(overrides_test PRIVATE src)
if (MSVC)
  target_compile_options(overrides_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME overrides COMMAND overrides_test)

# Правило выбора глубины черновика (draft_depth.h, header-only): лестница,
# вердикты found/flat, стоп после двух худших подряд.
add_executable(draft_depth_test tests/draft_depth_test.cpp)
target_include_directories(draft_depth_test PRIVATE src)
if (MSVC)
  target_compile_options(draft_depth_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME draft_depth COMMAND draft_depth_test)

# План llama-пулла (pull_plan.h, header-only): алиас, спутники с kind,
# companions off, LFS-размеры, fail-closed случаи. Сеть — снаружи.
add_executable(pull_plan_test tests/pull_plan_test.cpp src/util.cpp)
target_include_directories(pull_plan_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(pull_plan_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(pull_plan_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME pull_plan COMMAND pull_plan_test)

# Рендер Markdown для чата — тоже header-only.
add_executable(mdrender_test tests/mdrender_test.cpp)
target_include_directories(mdrender_test PRIVATE src)
if (MSVC)
  target_compile_options(mdrender_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME mdrender COMMAND mdrender_test)

# Агрегатор метрик: счётчики, снифер usage, рендер Prometheus-текста.
add_executable(metrics_test tests/metrics_test.cpp src/metrics.cpp)
target_include_directories(metrics_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(metrics_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME metrics COMMAND metrics_test)

# Паркинг очереди пробуждения: глубина на ключ, TTL, поколения notify.
add_executable(park_test tests/park_test.cpp)
target_include_directories(park_test PRIVATE src)
if (MSVC)
  target_compile_options(park_test PRIVATE /W4 /permissive- /utf-8)
endif()
find_package(Threads REQUIRED)
target_link_libraries(park_test PRIVATE Threads::Threads)
add_test(NAME park COMMAND park_test)

# Достройка сборок манифеста из ассетов релиза: паттерны, скоуп, версии.
add_executable(engine_assets_test tests/engine_assets_test.cpp)
target_include_directories(engine_assets_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(engine_assets_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME engine_assets COMMAND engine_assets_test)

# Общий низ установки движков (engine_install.h): парс манифеста, валидация
# стадии, перенос, tar.gz. Общий для engine (llama) и engine_sd (sd-server).
add_executable(engine_install_test tests/engine_install_test.cpp src/proc.cpp src/util.cpp)
target_include_directories(engine_install_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(engine_install_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (NOT WIN32)
  target_link_libraries(engine_install_test PRIVATE Threads::Threads)
endif()
add_test(NAME engine_install COMMAND engine_install_test)

# Доустановка image-движка (sd-server): стадия/пин/подмена рецептов, границы
# fail-closed. Сеть отделена (install_from_pkg получает готовый архив).
add_executable(sd_engine_test tests/sd_engine_test.cpp src/engine_sd.cpp src/engine.cpp src/config.cpp src/download.cpp src/hw.cpp src/profiles.cpp src/proc.cpp src/util.cpp)
target_include_directories(sd_engine_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(sd_engine_test PRIVATE bcrypt ws2_32 advapi32)
endif()
target_link_libraries(sd_engine_test PRIVATE Threads::Threads)
add_test(NAME sd_engine COMMAND sd_engine_test)

# Рантайм descriptor-семей: установка из архива (стадия-допрос, fail-closed),
# env sync, скан/резолв/префиксы, гейджи фактов (HTTP и пайп). Супервизорные
# зависимости — стабами (tests/family_rt_stubs.cpp); LH_DATA_DIR тест ставит
# себе сам.
add_executable(family_runtime_test tests/family_runtime_test.cpp tests/family_rt_stubs.cpp src/family_runtime.cpp src/family_pipes.cpp src/engine.cpp src/config.cpp src/download.cpp src/hw.cpp src/profiles.cpp src/proc.cpp src/util.cpp src/gguf.cpp src/modelreg.cpp src/image.cpp src/metrics.cpp)
target_include_directories(family_runtime_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(family_runtime_test PRIVATE bcrypt ws2_32 advapi32)
endif()
target_link_libraries(family_runtime_test PRIVATE Threads::Threads)
add_test(NAME family_runtime COMMAND family_runtime_test)

# Пайповый драйвер движка: протокол против стаба (pipe_engine_stub.py) —
# готовность, генерация, STOP/смерть/таймаут, FIFO.
add_executable(family_pipes_test tests/family_pipes_test.cpp src/family_pipes.cpp src/proc.cpp src/util.cpp)
target_include_directories(family_pipes_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(family_pipes_test PRIVATE bcrypt ws2_32 advapi32)
endif()
target_link_libraries(family_pipes_test PRIVATE Threads::Threads)
add_test(NAME family_pipes COMMAND family_pipes_test)

# Хранилище профилей: ключ «id+форма», миграция, флаг попытки, штамп релиза.
add_executable(profiles_test tests/profiles_test.cpp src/profiles.cpp src/util.cpp)
target_include_directories(profiles_test PRIVATE vendor src)
if (MSVC)
  target_compile_options(profiles_test PRIVATE /W4)
endif()
add_test(NAME profiles COMMAND profiles_test)

# Рендер терминала: ширина UTF-8/ANSI, обрезка, сжатие таблиц, рамки.
add_executable(termui_test tests/termui_test.cpp src/termui.cpp)
target_include_directories(termui_test PRIVATE vendor src)
if (WIN32)
  target_compile_options(termui_test PRIVATE /W4)
endif()
add_test(NAME termui COMMAND termui_test)

add_executable(image_test tests/image_test.cpp src/image.cpp src/image_catalog.cpp src/download.cpp src/proc.cpp src/config.cpp src/util.cpp)
target_include_directories(image_test PRIVATE vendor src)
if (WIN32)
  target_compile_options(image_test PRIVATE /W4 /permissive- /utf-8)
  target_link_libraries(image_test PRIVATE bcrypt ws2_32 advapi32)
endif()
add_test(NAME image COMMAND image_test)

# Каталог именованных чекпоинтов и канонизатор prefix_hash (план
# precision-first, поток 1): писатель с сохранением чужих полей, sanitize,
# sha256, «смысл тот же — форма другая» → один хэш.
add_executable(checkpoint_test tests/checkpoint_test.cpp src/checkpoint.cpp src/util.cpp)
target_include_directories(checkpoint_test PRIVATE vendor src)
if (WIN32)
  target_compile_options(checkpoint_test PRIVATE /W4 /permissive- /utf-8)
  target_link_libraries(checkpoint_test PRIVATE bcrypt ws2_32 advapi32)
endif()
add_test(NAME checkpoint COMMAND checkpoint_test)

add_executable(modelreg_test tests/modelreg_test.cpp src/modelreg.cpp src/image.cpp src/config.cpp src/gguf.cpp src/util.cpp)
target_include_directories(modelreg_test PRIVATE vendor src)
if (WIN32)
  target_compile_options(modelreg_test PRIVATE /W4 /permissive- /utf-8)
  target_link_libraries(modelreg_test PRIVATE bcrypt ws2_32 advapi32)
endif()
add_test(NAME modelreg COMMAND modelreg_test)

# Дескриптор семей many-to-many (family.h): встроенные, валидация, подстановка
# шаблона спавна, файловые семьи fail-closed (план docs/plan-family-v1.md).
add_executable(family_test tests/family_test.cpp src/util.cpp)
target_include_directories(family_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(family_test PRIVATE bcrypt ws2_32 advapi32)
endif()
add_test(NAME family COMMAND family_test)

# Факты модели (modelfacts.h): .basalt-заголовок по раскладке реального пака,
# части пака, gguf-адаптер, диспетчер по расширению.
add_executable(modelfacts_test tests/modelfacts_test.cpp src/gguf.cpp src/modelreg.cpp src/image.cpp src/config.cpp src/util.cpp)
target_include_directories(modelfacts_test PRIVATE vendor src)
if (WIN32)
  target_compile_options(modelfacts_test PRIVATE /W4 /permissive- /utf-8)
  target_link_libraries(modelfacts_test PRIVATE bcrypt ws2_32 advapi32)
endif()
add_test(NAME modelfacts COMMAND modelfacts_test)

# Эвристики stderr-кольца: OOM ствола против падения по черновику (кейс 07.10).
add_executable(proc_test tests/proc_test.cpp src/proc.cpp src/util.cpp)
target_include_directories(proc_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(proc_test PRIVATE bcrypt ws2_32 advapi32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(proc_test PRIVATE Threads::Threads)
endif()
if (MSVC)
  target_compile_options(proc_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME proc COMMAND proc_test)

# История пинов движка — header-only писатель (util.cpp за app_dir/write).
add_executable(engine_history_test tests/engine_history_test.cpp src/util.cpp)
target_include_directories(engine_history_test PRIVATE vendor src)
if (WIN32)
  target_link_libraries(engine_history_test PRIVATE bcrypt ws2_32 advapi32)
endif()
if (MSVC)
  target_compile_options(engine_history_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME engine_history COMMAND engine_history_test)

# Тесты честные в любой конфигурации: Release несёт NDEBUG, assert() вырезается
# и прогоны становятся пустыми. Снимаем NDEBUG у всех тестовых таргетов.
# (Найдено побочкой: overrides/checkpoint/engine_assets/proc добавлены позже
# и в список не попали — их assert'ы молча вырезались Release-сборкой.)
foreach(t family_pipes_test gguf_test fit_test planner_ml_test planner_train_test config_test util_test catalog_test i18n_test plan_test cli_args_test overrides_test draft_depth_test pull_plan_test mdrender_test metrics_test park_test engine_assets_test engine_install_test sd_engine_test profiles_test termui_test image_test checkpoint_test modelreg_test proc_test engine_history_test family_test modelfacts_test family_runtime_test)
  if (MSVC)
    target_compile_options(${t} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${t} PRIVATE -UNDEBUG)
  endif()
  # Тестовые бинарники не лежат рядом с llmhostd: в релизной папке им не место.
  set_target_properties(${t} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/tests)
endforeach()

# Юниты не пишут в журнал рабочего сервера. app_dir() без LH_DATA_DIR
# резолвится в каталог установки (~/.local/share/llmhost), и строки прогонов
# («registry: /tmp/llmhost-modelreg-test-…») оседали в log.txt рабочего
# сервера — 1589 из 4825 строк на 03.12. Каждому таргету — свой каталог под
# сборкой; profiles и sd_engine ставят LH_DATA_DIR себе сами (их временные
# каталоги уникальны), их не трогаем. Имена — имена тестов ctest, не таргетов.
set(LH_TEST_DATA_TESTS gguf fit config util catalog i18n plan cli_args overrides
    draft_depth pull_plan mdrender metrics park engine_assets engine_install
    profiles termui image checkpoint modelreg proc)
foreach(name ${LH_TEST_DATA_TESTS})
  if(name STREQUAL "profiles")
    continue() # profiles_test выставляет LH_DATA_DIR сам
  endif()
  file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/test-data/${name})
  set_tests_properties(${name} PROPERTIES
    ENVIRONMENT "LH_DATA_DIR=${CMAKE_BINARY_DIR}/test-data/${name}")
endforeach()
