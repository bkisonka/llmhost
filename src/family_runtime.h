// Общий рантайм descriptor-семей (family.h, impl: Descriptor) — many-to-many
// v1 (план docs/plan-family-v1.md). basalt — первый клиент; движок, вписавшийся
// в контракт, добавляется JSON-файлом семьи без C++. Роли делим по образу
// image-семьи: движок сам управляет памятью внутри модели (placement: self),
// супервизор владеет жизненным циклом (будка/выгрузка/TTL/эвикция) и прокси.
// Установка — общий низ engine_install.h: манифест → скачивание (SHA256,
// докачка) → распаковка → стадия по версии (допрос бинарника | файл VERSION)
// → promote → uv sync (если дескриптор велит). Спавн — по шаблону дескриптора,
// карта — окружением CUDA_VISIBLE_DEVICES, порт — из диапазона дескриптора.
#pragma once

#include "engine.h"
#include "family.h"
#include "family_pipes.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace lh::family_rt {

// --- Установка --------------------------------------------------------------

std::string engine_dir(const family::FamilyDesc& d);  // <app_dir>/engine/<id>
std::string exe_path(const family::FamilyDesc& d);    // найденный бинарник; пусто — нет
bool installed(const family::FamilyDesc& d);
// Пин установленного: допрос «<exe> --version» (строка без ведущей v) или
// файл VERSION; кэш по (размер, mtime). Пусто — не определить.
std::string installed_pin(const family::FamilyDesc& d);
std::vector<std::string> manifest_builds(const family::FamilyDesc& d);
bool busy(const family::FamilyDesc& d); // установка в полёте
// state/build/done/total/speed/found/path/pin/release[, error] — форма sd.
std::string status_json(const family::FamilyDesc& d);
// Установка из манифеста (блокирующе, из worker-потока control). Бронь
// GateTicket(Install) обычно приезжает готовой из HTTP-потока (проверка
// своего резидента атомарна с бронёй); пустой билет — берём сами.
bool install(const family::FamilyDesc& d, const std::string& build,
             std::string& err, engine::GateTicket gate = {});
// Сеть отделена для теста: готовый архив (sha256 проверен скачиванием),
// ожидаемый релиз → стадия → приёмник.
bool install_from_pkg(const family::FamilyDesc& d, const std::string& pkg,
                      const std::string& expected_release, std::string& err);

// --- Слотresident: загрузка/выгрузка/апстрим ---------------------------------

// Резидент одной модели: смена = respawn (у descriptor-семьи нет HTTP-
// переключения модели). Выгрузкой владеет супервизор: стоп-кран, TTL
// ([general] basalt-idle-min — тик сторожа простоя), эвикция по картам.
// Конкуренты чужой загрузки стоят в очереди будки (park::Lot, ключи
// [general] queue-ttl/queue-depth — как у llama): http_status получает 504
// по TTL и 503 в остальных отказах (пусто — просто false). После shutdown() —
// отказ «демон останавливается» (503) на входе, в точках ожидания (очередь,
// карта) и при публикации готового движка: загрузка в полёте не переживает
// останов слотов, а повтор запроса общего форварда не поднимает движок
// поверх останова. Флаг снимает init().
bool load_pipeline(const family::FamilyDesc& d, const std::string& model_path,
                   std::string& err, int* http_status = nullptr);
// Занятый (идёт генерация) не выгружается — инвариант «занятое не
// выселяется», err — «занята запросом». force — явный люк для одной модели
// (POST /v0/unload с force): пайповому драйверу подаётся отмена всех живых
// запросов (не начатые уходят из очереди, активный получает STOP; клиенту —
// отказ с причиной «выгружена принудительно», не обрыв без слов), и только
// затем дерево останавливается — иначе воркер общего форварда принял бы
// смерть движка за аварию и поднял модель заново. Загрузка в полёте с force
// не прерывается. HTTP-транспорт (basalt-pipes=false) останавливается
// деревом: его запросы обрываются, как при смерти движка.
bool unload(const family::FamilyDesc& d, std::string& err, bool force = false);
// Порт+ключ живого резидента; false — не загружен. Ждёт чужую загрузку,
// отказ — в err («загружается другая модель»).
// Пайповый upstream (basalt-pipes): доля владения драйвером слота; пусто —
// не пайп/не готов. Держащий долю (бэкенд общего форварда — pipe_forward_worker
// в proxy.cpp) может пережить отдачу: объект драйвера жив, пока жива доля.
std::shared_ptr<fpipe::Engine> pipe_upstream(const family::FamilyDesc& d);
// Штамп «последнего запроса» слота семьи — по концу ответа пайпового пути:
// простой считается от последнего использования, а генерация живёт минутами
// (потолок ответа — остаток контекста). Штампа начала запроса (pipe_upstream)
// хватало, пока ответ длился секунды: долгий ответ читался «простоявшим»
// TTL, и сторож выгружал модель следом за ним.
void touch(const family::FamilyDesc& d);

bool upstream(const family::FamilyDesc& d, int& port, std::string& key,
              std::string& err);
// Тик сторожа простоя: Loaded && не занят && idle истёк → сон (/sleep:
// VRAM освобождена, процесс, RAM-копия экспертов и разговоры живы);
// спящий при истечении basalt-idle-stop-min (0 — никогда), считенном ОТ
// ПЕРЕХОДА В СОН (не от последнего запроса — Д1 аудита 21.12), → останов.
// Зовёт супервизор из своего фонового тика (долки — образ image
// watch_loop).
void tick_idle(const family::FamilyDesc& d);
// Сон: /sleep ребёнка. Занятый не засыпает (инвариант «занятое не
// выселяется»). След ребёнка в VRAM снимается перед /sleep и оседает в
// слоте — need будки и «отданное сном» (М2 второго аудита); NVML
// недоступен — потребители откатываются к размеру пака. false — не
// заснул (слот остался Loaded) ИЛИ состояние слота изменилось за время
// HTTP-вызова — рапорт «спит» был бы ложью (С4); причина — в err.
bool sleep(const family::FamilyDesc& d, std::string& err);
// Будка из сна: /wake с дедлайном; перед ней незанятые llama-резиденты
// карт слота выселяются общим циклом супервизора (need — след при
// засыпании, не размер пака). Идущая чужая будка (Waking) — не отказ:
// дожидается её исхода и возвращает факт (Д3). false — не будится
// (err; слот остаётся Asleep с причиной в error — ждунов она отведёт);
// слот, остановленный за время вызова, — «состояние слота изменилось»,
// не ложное «разбужена» (М1).
bool wake(const family::FamilyDesc& d, std::string& err);
// Резерв VRAM (lending): POST /v1/vram {"reserve_mib": N|null}; null —
// вернуть стартовый. Резидент спал — движок применит резерв на будке
// (200 asleep). 202 pending — движок применит после текущих запросов:
// wait_s > 0 дожидается применения (эвикция), 0 — ответ как есть
// (маршрут). Возвращает статус ребёнка (0 — не достучались), resp —
// тело как есть, err — причина отказа для 4xx.
int vram_reserve(const family::FamilyDesc& d, const long long* reserve_mib,
                 int wait_s, std::string& resp, std::string& err);
// Эвикция по картам цели — ступени «резерв → сон → останов»: резидент
// одной карты с включённым vram-elastic жмёт кэш экспертов под резерв
// (need_bytes, 0 — ступень пропускается), затем /sleep (VRAM отдана,
// разговоры живы), отказ/таймаут/501 — прежний останов-фолбэк. Занятый —
// busy_blocked (инвариант жив); Waking — тоже блокер (становящийся
// занятый, С1 второго аудита: лестница паркуется, а не выбивает будку с
// карт). Сигнатура и семантика прежнего stop_for_cards; need_bytes —
// нужда лестницы (preflight); freed сна — фактический след (М2).
uint64_t evict_for_cards(const family::FamilyDesc& d, const std::set<int>& cards,
                         uint64_t need_bytes, const std::string& who,
                         bool* busy_blocked, std::string* model_id);
// Резидент-секция статуса: {state, model, id, port, gpu, bytes, error}.
nlohmann::json resident_json(const family::FamilyDesc& d);
// Путь резидента (Loaded) для резидентории state.json; пусто — не Loaded.
std::string resident_path(const family::FamilyDesc& d);

// --- Реестр и идентификация ---------------------------------------------------

// Части пака (NAME-NN, NN ≥ 02) рядом со стволом — спутники удаления и
// карточки (байты). Для пака без частей — пусто.
std::vector<std::string> parts_of(const family::FamilyDesc& d,
                                  const std::string& trunk);

// Паки семьи в каталоге моделей: путь → стем. Части (NAME-NN) не модели —
// не выдаются. Скан дешёвый (расширение + имя), факты — по запросу.
std::vector<std::pair<std::string, std::string>> scan_models(
    const family::FamilyDesc& d);
// raw → путь пака: «b-<стем>» или голый <стем>; пусто — не наш семья.
std::string resolve_model(const family::FamilyDesc& d, const std::string& raw);
// «b-<стем>» → <стем> (для журнала/апстрима); без префикса — как есть.
std::string canonical_id(const family::FamilyDesc& d, const std::string& raw);
// Префиксованный id для /v1/models.
std::string prefixed_id(const family::FamilyDesc& d, const std::string& stem);

// --- Метрики -----------------------------------------------------------------

// Сухая проба: план размещения движка без загрузки (basalt: «--gpu-plan»).
// Спавнится та же команда, что у load_pipeline (шаблон дескриптора + настройки
// семьи: проба → секция модели → умолчание), плюс флаг пробы и поправка на
// занятость: след дерева своего резидента (фактические байты NVML, не размер
// пака) уезжает в probe_reclaim_arg — проба отвечает на вопрос «влезет после
// останова резидента», как и отвечает загрузка. План — ответ движка как есть
// (verdict/why — в plan["memory"]); false — плана нет (err: отказ движка или
// наша среда).
struct ProbeOpts {
  long long context = 0; // 0 — как при загрузке: карточка модели, умолчание
                         // семьи; нет ни того, ни другого — умолчание движка
  std::map<std::string, std::string> settings; // переопределения настроек для пробы
};
bool probe(const family::FamilyDesc& d, const std::string& model_path,
           const ProbeOpts& opts, nlohmann::json& plan, std::string& err);

// Удалённая проба пака, которого нет на диске: движок basalt планирует
// размещение по заголовку и служебным секциям — весы не читаются («No weight
// is read...» в docs/configuration/gpus.md апстрима). Здесь они выкачиваются
// диапазонами Hugging Face в разреженный временный пак (25 МБ из 32 ГБ),
// план гоняется на нём, временный каталог удаляется. repo — «org/repo»,
// file — путь файла в репозитории (из каталога variants). false — err.
bool probe_remote(const family::FamilyDesc& d, const std::string& repo,
                  const std::string& file, const ProbeOpts& opts,
                  nlohmann::json& plan, std::string& err);

// Решение тика простоя (header-only — юнит гоняет без движка): Loaded и
// простаивающий idle_min минут — сон; Asleep и спящий stop_min минут —
// останов. Срок ступени останова считает время СНА (slept_for), не время от
// последнего запроса: при «сон через 15 мин, останов через 5» спящий живёт
// 5 минут сна, а не останавливается на первом же тике после засыпания
// (Д1 аудита 21.12). 0 у ключа — ступень выключена. slept_min — фактическое
// время сна для журнала.
enum class IdleAction { None, Sleep, Stop };
inline IdleAction idle_tick_decision(bool loaded, bool asleep,
                                     std::chrono::seconds idle_for,
                                     std::chrono::seconds slept_for,
                                     int idle_min, int stop_min,
                                     int* slept_min = nullptr) {
  if (slept_min) *slept_min = 0;
  if (loaded && idle_min > 0 && idle_for >= std::chrono::minutes(idle_min))
    return IdleAction::Sleep;
  if (asleep && stop_min > 0 && slept_for >= std::chrono::minutes(stop_min)) {
    if (slept_min)
      *slept_min =
          (int)std::chrono::duration_cast<std::chrono::minutes>(slept_for).count();
    return IdleAction::Stop;
  }
  return IdleAction::None;
}

// План из хвоста вывода ребёнка: последняя строка, разбирающаяся JSON-объектом
// (движок печатает план одной строкой; до неё — строки прогресса). false —
// объекта в хвосте нет. Header-only: юнит гоняет без движка.
inline bool parse_plan_output(const std::string& tail, nlohmann::json& plan) {
  size_t end = tail.size();
  while (end > 0) {
    // Границы строки в хвосте [begin, end).
    size_t nl = tail.rfind('\n', end - 1);
    size_t begin = nl == std::string::npos ? 0 : nl + 1;
    std::string line = tail.substr(begin, end - begin);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
      line.pop_back();
    if (!line.empty() && line[0] == '{') {
      try {
        nlohmann::json j = nlohmann::json::parse(line);
        if (j.is_object()) {
          plan = std::move(j);
          return true;
        }
      } catch (...) {}
    }
    if (nl == std::string::npos) break;
    end = nl;
  }
  return false;
}

// Свежая версия исходного проекта (GitHub releases/latest, тег без ведущей
// «v»); кэш 10 минут — экран движков открывают чаще, чем выходит релиз.
// Пусто — upstream_repo не задан или API не ответил (err).
std::string latest_version(const family::FamilyDesc& d, std::string& err);

// Удаление установленного движка: каталог engine/<id> целиком. Под бронью
// GateTicket(Install) на всю операцию (С3 второго аудита — тот же билет,
// что у install: каталог не стирается под спавном загрузки/пробы/promote).
// Резидент семьи в любом живом состоянии (Loaded/Loading/Asleep/Waking —
// Д4 аудита 21.12) и идущая установка — отказ (выгрузите/дождитесь).
bool uninstall(const family::FamilyDesc& d, std::string& err);

// Сторож простоя descriptor-семей: поток-тик (30 с) — tick_idle по каждой.
// Ставится супервизором при старте (sup::init).
void init();
// Останов всех семейных слотов (выход демона): каждому ребёнку stop_tree ДО
// stop_streams — смерть даёт EOF, и насос выходит из блокирующего чтения
// (join по живому ребёнку висел бы в статическом деструкторе). Зовёт
// супервизор после save_resident_state — резидентория уже с Loaded.
void shutdown();

// Гейджи фактов формы из Prometheus-текста ребёнка по карте дескриптора:
// {kv_bytes, experts_ram, queue} — то, что не купишь из лога у family-движка.
// Пустые строки в карте — поле отсутствует.
struct GaugeFacts {
  uint64_t kv_bytes = 0;
  uint64_t experts_ram = 0;
  long long queue = -1;
  long long protocol = 0;   // мажор протокола движка (0 = нет токена)
  bool have_kv = false, have_experts = false, have_queue = false,
       have_protocol = false;
};
GaugeFacts gauge_facts(const family::FamilyDesc& d, const std::string& prom_text);

// Те же гейджи у пайп-семьи (HTTP-ветки у ребёнка нет): INFO-факты драйвера
// и собственная правда демона. Источники — по списку питоновского
// prometheus.py форка: «basalt_ram_experts_bytes» — INFO ram_experts_mib
// (МиБ → байты), «basalt_gpu_memory_part_bytes{part="kv"}» — сумма KV-частей
// строки «INFO cards=» (МиБ на карту), «basalt_requests_running» — running()
// драйвера (активный + очередь). false — слот не пайповый/не готов. Скрейп
// метрик занятость не отмечает (last_used не трогается — сторож простоя
// не должен считать поллер за клиента).
bool pipe_gauge_facts(const family::FamilyDesc& d, GaugeFacts& out);

// KV-байты из значения «INFO cards=» движка (композит «шина/слоты/гбит/МиБ
// экспертов/МиБ KV» через «;», МиБ KV может быть «-»). true — хоть одна
// карта назвала KV; сумма по картам — в out. Header-only: юнит гоняет без
// движка (источник фигуры — src/program/serve/commands.cpp форка).
inline bool kv_bytes_of_cards(const std::string& cards, uint64_t& out) {
  out = 0;
  bool any = false;
  size_t pos = 0;
  while (pos <= cards.size() && !cards.empty()) {
    const size_t semi = cards.find(';', pos);
    const std::string card =
        cards.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
    int field = 0; // 0 шина, 1 слоты, 2 гбит/с, 3 МиБ экспертов, 4 МиБ KV
    size_t p = 0;
    std::string kv;
    while (field <= 4) {
      const size_t slash = card.find('/', p);
      const std::string tok =
          card.substr(p, slash == std::string::npos ? std::string::npos : slash - p);
      if (field == 4) {
        kv = tok;
        break;
      }
      if (slash == std::string::npos) break;
      ++field;
      p = slash + 1;
    }
    if (!kv.empty() && kv != "-") {
      try {
        out += (uint64_t)std::stoll(kv) << 20;
        any = true;
      } catch (...) {
      } // мусор в доле телеметрии не роняет разбор остальных карт
    }
    if (semi == std::string::npos) break;
    pos = semi + 1;
  }
  return any;
}

} // namespace lh::family_rt
