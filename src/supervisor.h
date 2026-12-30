// Супервизор: harness-режим — по llama-server на каждую модель в VRAM.
// Спавн (Job Object: умрёт вместе с llmhost), health, /props, прогрев,
// OOM-лестница (меньше -ngl, затем меньше -c), выгрузка по простою;
// спящую модель прокси будит сам.
#pragma once
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace lh::sup {

enum class St { Unloaded, Loading, Loaded, Asleep, Error, Stopping };

St state();
St state(std::string& model_path_out);   // какая модель в слоте (и у спящей)

// Гарантированно загруженная модель: будит спящую, дожидается идущей загрузки.
// true — Loaded; по выходу можно слать запросы. Будилка — load_harness
// с выселением незанятых и парковкой в очереди пробуждения (см.
// ensure_model_ex); loading — ждём до timeout_ms.
bool ensure_model(const std::string& id, int timeout_ms, std::string& err);

// Итог будилки с деталями очереди пробуждения (harness): queued_timeout —
// TTL очереди истёк, клиенту честный 504 с причиной, а не 502-буря;
// not_found — модели нет в реестре (ошибка клиента — 404, не 503);
// bad_request — подсказка состояния (чекпоинт restore-by-name/hash) не
// нашлась в каталоге: клиент явно попросил — отсутствие снимка ошибка
// клиента (400, не тихое «продолжаем без restore»).
struct WakeResult {
  bool ok = false;
  bool queued_timeout = false;
  bool not_found = false;
  bool bad_request = false;
  std::string err;
};
WakeResult ensure_model_ex(const std::string& id, int timeout_ms);
// То же с подсказкой состояния:
// restore_checkpoint — именованный чекпоинт для restore-after-load;
// prefix_hash — хэш канонизированных messages запроса (прокси считает на
// каждом чат-ходе): без имени будилка ищет чекпоинт с совпавшим хэшем.
// Применяется при холодной загрузке (restore-after-load); живой резидент
// не откатывается — его откатывает POST /v0/models/checkpoint/restore, а
// истину в любом случае несёт промпт клиента (cache_prompt префиллит от
// точки расхождения).
WakeResult ensure_model_ex(const std::string& id, int timeout_ms,
                           const std::string& restore_checkpoint,
                           const std::string& prefix_hash);

bool ensure_running(int timeout_ms, std::string& err);

// Адрес и ключ llama-server для прокси. true — модель Loaded.
// upstream_for: слот ЗАПРОШЕННОЙ модели (id или путь); пустой id — последний
// использованный Loaded слот.
bool upstream_for(const std::string& id, int& port, std::string& api_key);
bool upstream(int& port, std::string& api_key);

// Диагноз деградации формы спавна (harness): «загружено урезанно: … —
// варианты: …». Пусто — модель загружена по плану или не резидентна.
std::string model_note(const std::string& id);

// Хвост вывода llama-server (последние строки): диагностика ошибок запросов.
// Вариант с id — harness: хвост своего ребёнка (пусто — нет/неизвестен).
std::string server_log_tail();
std::string server_log_tail_for(const std::string& id);

// Блокирующая загрузка (из рабочего потока; прокси будит асинхронно сам).
// При нехватке видеопамяти параметры понижаются сами — см. лестницу в .cpp.
// Админский вход: путь вне реестра разрешён (в отличие от клиентского /v1).
bool load(const std::string& path, std::string& err);

// Выгрузить всё, кроме занятых (чужой стрим неубиваем). to_asleep — модели
// останутся в реестре, прокси разбудит по запросу.
void stop(bool to_asleep);

// Резидентория в state.json: llama-слоты и резиденты descriptor-семей —
// один список путей, восстановление при рестарте маршрутизирует по
// расширению. Пишется при изменении состава (вызов без изменений — дёшево).
// Публично: семейный рантайм отмечает свои переходы.
void save_resident_state();

// Выселить незанятых llama-резидентов с карт (LRU, с парковкой KV), пока
// свободно меньше need байт; итог — «свободно ≥ need». need 0 — никого не
// выселяет («свободно ≥ 0» сразу) — жильцы, а не гарантия; вызывающему,
// которому нужны жертвы, передавать фактическую нужду. Публично: семейная
// будка из сна освобождает карты слота, image-спавн — своя detail-ветка.
bool evict_idle_residents(const std::set<int>& cards, int settle_card,
                          uint64_t need, const std::string& who,
                          std::vector<std::string>* busy_out);

// Дождаться, пока драйвер вернёт видеопамять убитого llama-server'а: делает
// это с задержкой, и заспавненный сразу новый процесс ловит ложный OOM — или
// молча спиллит веса в shared-память (генерация падает в разы без единой
// ошибки в логе). expect_free — сколько должно стать свободно, когда память
// убитого вернётся (0 — неизвестно: ждём, пока свободная VRAM увидит скачок
// вверх и перестанет расти; 3 с без единого роста — освобождать нечего). card: -1 — следим за суммой всех планируемых
// карт, иначе — за указанной. held — сколько байт держал убитый ребёнок
// (снимок до его остановки; 0 — неизвестно) — только для журнала. Без NVML —
// фиксированная пауза. В журнал уходят: цель с пометкой достижимости (цель
// выше карты — вес модели в RAM, а не её след на карте: ждём стабилизации, а
// не недостижимой цифры) и каждый выход — длительностью и свободой до/после.
void vram_settle(uint64_t expect_free, int card = -1, uint64_t held = 0);

// Внешняя смерть наших детей (подметание сирот на старте) — штампует момент
// kill'а: первая после этого загрузка дождётся возврата VRAM, как после
// обычной замены модели (см. vram_settle).
void note_external_kill();

// Состояние для control API и тултипа трея.
nlohmann::json status_json();

// ---- чат-фасад ----------------------------------------------------------------

// Цель чата: не-эмбеддерная модель по умолчанию (пусто — пусть подставит прокси).
std::string chat_model();

struct ChatModel {
  std::string id;     // id реестра (имя файла без .gguf)
  std::string state;  // unloaded | loading | loaded
  bool embedding;     // эмбеддер: в чате не показывать
};

// Список моделей для выбора в чате (реестр + состояния слотов).
std::vector<ChatModel> chat_models();

// Архитектура-эмбеддер? (для пометки в меню; реализация знает bert-семейство)
bool embedding_arch(const std::string& arch);

// Карта, к которой привязана модель раскладкой (мульти-GPU); -1 — без пина.
int model_gpu(const std::string& path);

// System-промпт модели из model_overrides.json (пусто — нет).
std::string system_prompt_for(const std::string& id);

// Подложить system-сообщение модели в тело запроса, если клиент своего
// не прислал (аналог Modelfile SYSTEM). true — тело переписано.
bool inject_system(const std::string& id, std::string& body);

// Эффективный «model» для запроса: известный id — как есть; пустой/«any» —
// последняя не-эмбеддерная загруженная → единственная в реестре; неизвестный —
// как есть (ребёнок честно ответит «not found»).
std::string default_chat_model(const std::string& requested);

// Разобрать тело запроса прокси и подставить «model», если нужно. Возвращает
// эффективный id (пусто — не JSON / подсказать нечем). Тело может быть
// перезаписано.
std::string route_request(std::string& body);

// Запрос начат/закончен: «последнее использование» модели и её неупятивание
// сторожем простоя посреди генерации.
void touch_model(const std::string& id);

struct BusyModel {
  explicit BusyModel(const std::string& id);
  ~BusyModel();
  BusyModel(const BusyModel&) = delete;
  BusyModel& operator=(const BusyModel&) = delete;
private:
  std::string id_;
};

// Живое состояние моделей: {id: {state, failed}} по всему реестру.
nlohmann::json models_state();

// Точная телеметрия живых детей: [{model, series{llamacpp-ключи}}] — опрос
// их /metrics на чтение; для render() метрик. Пусто — ни одного Loaded.
nlohmann::json engine_metrics();

// id реестра для пути модели (пусто — нет такой).
std::string id_for_path(const std::string& path);

// Выгрузить одну (id или путь) или все незанятые (пусто). Занятая
// модель не выселяется НИКОГДА: стрим клиента посреди слова неубиваем —
// отказ (err) на конкретную модель, «busy_kept» в ответе на «все».
// force=true — явный люк в инварианте (выключатель против зомби-генерации):
// слот останавливается даже занятым, ВСЕ текущие генерации этой модели
// обрываются для всех её клиентов; KV не паркуется (снимок посреди
// генерации — мусор), прежние park-файлы не трогаются. Только для одной
// модели (на «все» не даётся — слишком легко выстрелить себе в руки).
nlohmann::json harness_unload_models(const std::string& id, std::string& err,
                                     bool force = false);

// Есть ли у модели ручной черновик в model_overrides.json (draft уже настроен).
bool has_draft_override(const std::string& id);

// Потянет ли карта плотную модель частично (CUDA-движок) с экстра-грузом
// extra_bytes (например, MTP-модулем): планировщик подвинет слои, модуль у
// него в бюджете. Для диалога MTP — свободной VRAM «в лоб» может не быть.
bool dense_partial_fits(const std::string& path, uint64_t extra_bytes);

// Включить MTP-черновик модели: дописать «model-draft»/«spec-type» в
// переопределения и перезагрузить модель. false — ошибка в err (модель
// остаётся без черновика).
bool enable_mtp(const std::string& id, const std::string& draft_stem,
                const std::string& main_path, std::string& err);

// Реестр изменился (докачана модель): карта id→путь перестраивается сразу.
void registry_changed();

// Удалить файлы парковки KV слотов этой модели (парковка — harness, см.
// [general] slot-park*); зовётся из DELETE /v0/models. Другие режимы файлов
// не создают — безопасный no-op.
void park_purge_for_path(const std::string& model_path);

// ---- именованные чекпоинты ----------------------------------------------------
// Транзакционное состояние агентского цикла: откат шага возможен, только
// если состояние слота сохраняемо и адресуемо. Два класса снимков слота: park
// (авто, потребляется) и checkpoint (именованный, пользователя, не
// потребляется и не выталкивается авто-LRU). Гейты: однослотный ребёнок
// (parallel > 1 — честный отказ), атомарный захват занятости; ответы — либо
// успех, либо 400/409-семантика в err, тихих «не сохранилось» нет.

// Save всех простаивающих слотов однослотного ребёнка под именем.
// out — {name, mib, tokens, prefix_hash, created}.
bool checkpoint_save(const std::string& id_or_path, const std::string& name,
                     nlohmann::json* out, std::string& err);
// Откат живого простаивающего резидента к чекпоинту (текущее состояние НЕ
// сохраняется — клиент делает это сам перед шагом).
bool checkpoint_restore(const std::string& id_or_path, const std::string& name,
                        std::string& err);
// Список чекпоинтов модели (id или путь): [{name, mib, tokens, date,
// prefix_hash}]; пусто у модели без чекпоинтов.
nlohmann::json checkpoint_list(const std::string& id_or_path);
// Удаление чекпоинта по имени: файл снимка + запись каталога (единственный
// путь выталкивания именованных чекпоинтов).
bool checkpoint_delete(const std::string& id_or_path, const std::string& name,
                       std::string& err);
// Наблюдаемость: число и суммарные байты чекпоинтов модели (0 — нет).
void checkpoint_stats_for_path(const std::string& model_path, int& count,
                               uint64_t& bytes);
// Файлы чекпоинтов + записи каталога удалённой модели (DELETE /v0/models):
// гигиена, а не выталкивание — снимки чужой геометрии не восстановить.
void checkpoint_purge_for_path(const std::string& model_path);
// Хэш канонизированных messages последнего чат-хода (прокси, prefix_hash):
// save записывает его в каталог — restore-by-hash находит снимок, KV
// которого покрывает префикс. Штамп только известным моделям.
void note_request_prefix(const std::string& id, const std::string& hash);

// Применить изменения реестра немедленно: перестроить карту id→путь и
// выселить слоты исчезнувших файлов (то же, что делает вотчер, только сразу).
void apply_registry_change();

// Ручной контекст модели: записать «ctx-size» в секцию модели llmhost.conf
// (ctx == 0 — убрать ключ), сохранив остальное содержимое файла. Применится
// при следующей загрузке модели (enable_mtp перегружает сразу).
// false — сбой, err — причина.
bool set_model_ctx(const std::string& model_path, int ctx, std::string& err);
// Пер-модельная карта (main-gpu секции): gpu >= 0 — ручной пин, < 0 — снять
// (пин-порядок планировщика снова решает). Применяется при следующей
// загрузке модели.
bool set_model_main_gpu(const std::string& model_path, int gpu, std::string& err);
// Пер-модельный размер кэша MoE: 0 — снять override ([general] moe-cache-mib
// снова решает), N — МиБ вручную. Применяется при следующей загрузке модели.
bool set_model_cache(const std::string& model_path, int mib, std::string& err);
// Пер-модельный mtp-mode: mode "auto" снимает переопределение.
bool set_model_mtp(const std::string& model_path, const std::string& mode,
                   std::string& err);
std::string override_mtp_for_path(const std::string& model_path);

// Пер-модельный vision-режим: "auto" снимает переопределение (своя проекция
// прицепляется сама, родство имён); "off" — ребёнок едет без --mmproj, что бы
// ни лежало рядом.
bool set_model_vision(const std::string& model_path, const std::string& mode,
                      std::string& err);
std::string override_vision_for_path(const std::string& model_path);
// Пер-модельный thinking-режим: "auto" снимает переопределение (движок сам
// детектит thinking по шаблону); "on"/"off" — форс --reasoning ребёнку.
bool set_model_thinking(const std::string& model_path, const std::string& mode,
                        std::string& err);
std::string override_think_for_path(const std::string& model_path);
// Пер-модельный cache-type KV: "auto" снимает переопределение (решает политика
// планировщика: q8_0, когда f16 не даёт обучающий потолок), "f16"/"q8_0"/
// "q4_0" — ручной выбор. Ручной выбор сильнее и фиделити-контракта, и
// раскладок (плотный сплит и частичный MoE считают KV по нему).
bool set_model_cache_type(const std::string& model_path, const std::string& type,
                          std::string& err);
std::string override_cache_type_for_path(const std::string& model_path);
// Пер-модельная глубина черновика MTP (--spec-draft-n-max): "auto" снимает
// переопределение (решает автоподбор: найденная в профиле → [general]),
// "0" — флага движку нет и подбор выключен, "1"…"64" — вручную; ручное
// значение сильнее автоматики. Применение — при следующей загрузке модели.
bool set_model_draft_n_max(const std::string& model_path, const std::string& n,
                           std::string& err);
// Переопределение секции ("", "0"…"64") — для карточки и lhctl.
std::string override_draft_n_max_for_path(const std::string& model_path);
// Что поедет движку при следующей загрузке этой модели: ручное → найденная
// автоподбором → [general] draft-n-max → 0 (флага нет). Одна точка с
// draft_depth_for — карточка и клиент не должны гадать.
int draft_n_max_effective_for_path(const std::string& model_path);
// Фиделити-контракт precision-first: on —
// KV f16 (если cache-type не задан явно), thinking on, нота в карточке,
// удвоенное окно простоя сторожа. Включение — осознанное решение владельца:
// авто-профили и умная настройка флаг не ставят никогда. Применение — при
// следующей загрузке модели (off снимает переопределение).
bool set_model_precision(const std::string& model_path, bool on, std::string& err);
bool precision_first_for_path(const std::string& model_path);
// Проекция, которая прицепится к модели сейчас (vision-mode и родство имён
// учтены — тот же ответ, что у load-путей); пусто — никакая.
std::string vision_mmproj_for_path(const std::string& model_path);
// Предупреждение для ручного контекста: непустая строка — «такой ctx
// исключает vision» (проекция не помещается, хотя без неё помещается).
std::string vision_ctx_note(const std::string& model_path, int ctx);

// Ручной ctx-size из llmhost.conf для пути модели (0 — не задан).
int override_ctx_for_path(const std::string& model_path);
int override_main_gpu_for_path(const std::string& model_path); // -1 — не задана
// Настройка descriptor-семьи в секции модели (ключи дескриптора семьи);
// пусто — не задана. Письмо: value пуст — ключ из секции убирается.
std::string family_setting_for_path(const std::string& model_path,
                                    const std::string& key);
bool set_family_setting(const std::string& model_path, const std::string& key,
                        const std::string& value, std::string& err);

// Переопределения модели для светофора каталога: по префиксу пути (org/repo
// в каталоге моделей) находит первую зарегистрированную модель и возвращает
// её ручные ключи — светофор судит ту загрузку, которая поедет с секцией.
// Нули/пусто — репо не скачан или секция пуста.
struct CatalogOv {
  int ctx = 0;            // ручной ctx-size (≥256 — пин)
  int ubatch = 0;         // ручной ubatch (учитывает и [general])
  std::string cache_type; // f16/q8_0/q4_0; пусто — политика умной настройки
};
CatalogOv catalog_overrides_for(const std::string& path_prefix);

// Имя секции модели в llmhost.conf (sanitize_id от стема файла).
std::string override_section_for(const std::string& model_path);

// Убить всех детей-модели (подмена exe установщиком движка — файлы моделей
// должны освободиться).
void stop_router();

void init();     // сторож простоя
void shutdown(); // остановить модель при выходе из программы

// Фоновая работа, которая зовёт load и wake_notify (загрузка по API,
// автозагрузка, форвард в llama-server). shutdown и reap_background
// дожидаются её, пока очередь пробуждения ещё жива.
void track_background(std::function<void()> fn);
// Дождаться фоновых потоков и добить ребёнка, которого они успели поднять.
void reap_background();

// ---- генерация изображений (второй движок, sd-server; отдельный слот) --------
// Второе семейство движков параллельно llama: свой ребёнок на своей карте
// (image-gpu), свой диапазон портов, свой сторож простоя. Авторизации у
// sd-server нет — ребёнок слушает только 127.0.0.1, наружу его выпускает
// OpenAI-порт с общей auth-проверкой. Каталог моделей — image::scan().
// Смена модели = останов старого ребёнка и спавн нового (NVMe/кэш страниц
// делают это секундами; рантайм-смена через /sdcpp/v1 — в отложенном).

// Состояние слота + карточки каталога (для GET /v0/image).
nlohmann::json image_status_json();

// Каталог движка sd-server (рядом с бинарником) — источник рецептов для
// image-pull (харвест build_sd_server.sh). Пусто — движок не найден.
std::string image_engine_dir();

// Движок sd-server вообще найден (image-engine / engine/sd / PATH)? Ранние
// гейты control/proxy: без движка генерация и load отвечают честным 400
// с подсказкой доустановки (lhctl engine install sd), ребёнок не будится.
bool image_engine_found();

// Канонический id художника: клиенты приходят с префиксом «img-» из
// /v1/models (image-модели там видны только с ним) — «img-x» → «x», если
// «x» есть в каталоге; самостоятельная модель с именем img-x сильнее.
std::string image_canonical_id(const std::string& id);

// Блокирующая загрузка модели каталога по id (рабочий поток: control зовёт
// через track_background, прокси — прямо; «img-»-префикс снимается).
// Пустой id — модель автостарта image-model, затем последняя загруженная.
// false — err объясняет.
bool image_load(const std::string& id, std::string& err);

// Остановить image-ребёнка (если жив).
void image_unload();

// Удалить модель каталога с сервера: файлы слотов + недокачки + рецепт (если
// свободен) и запись из llmhost-image.json. Загруженную останавливает сам;
// занятая загрузкой — отказ. false — err; report — удалённое для ответа.
bool image_remove(const std::string& id, nlohmann::json& report, std::string& err);

// Порт image-ребёнка для прокси. Ребёнок не поднят — автостарт (см.
// image_load); не вышло — false, err с причиной (клиенту 503). Селектор
// want_model (id из «model» запроса): живой резидент с другим id портом
// не отдаётся — запрос доезжает к названной модели (рантайм-смена или
// респавн на её карте). Пусто — как прежде. Ретрай после смерти ребёнка
// обязан вернуть запрос к той же модели: автостарт сажал чужого художника
// на чужую карту (27.11: 2048² уехали на z-image карту 0 — OOM добил
// драйвер, машина в перезагрузке).
bool image_upstream(int& port, std::string& err, const std::string& want_model = {});
// Модель занята запросом? Общий g_busy_set: и llama-слоты, и descriptor-семьи
// держат занятость id'ом модели (BusyModel — один механизм на всех).
bool model_busy(const std::string& id);

// Простой считается заново (прокси зовёт на каждый запрос).
void image_touch();

// Простой считается заново (прокси зовёт на каждый запрос) + счётчик
// активных запросов: сторож не остановит ребёнка посреди генерации.
struct ImageBusy {
  ImageBusy();
  ~ImageBusy();
  ImageBusy(const ImageBusy&) = delete;
  ImageBusy& operator=(const ImageBusy&) = delete;
};

} // namespace lh::sup
