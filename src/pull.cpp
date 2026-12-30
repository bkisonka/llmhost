#include "pull.h"

#include "catalog.h"
#include "catalog_est.h"
#include "catalog_alias.h"
#include "config.h"
#include "download.h"
#include "fmt.h"
#include "image.h"
#include "image_catalog.h"
#include "modelreg.h"
#include "pull_plan.h"
#include "family.h"
#include "family_runtime.h"
#include "supervisor.h"
#include "util.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <strings.h>
#include <thread>
#include <vector>

namespace lh::pull {

namespace fs = std::filesystem;


namespace {

struct State {
  std::string state = "idle"; // idle | resolving | downloading | done | error
  std::string repo;
  std::string file;           // какой файл качается сейчас
  uint64_t done = 0, total = 0;
  double speed = 0;
  std::string error;
  // Скачано без SHA256 (только мелочь ниже порога LFS — для неё API хеша
  // не даёт). Крупное без хеша не качается вовсе: fail-closed.
  bool unverified = false;
  std::string kind = "llm";   // llm | image | anorthite — какой pull в статусе
};
std::mutex g_mtx;
State g_state;
// Запрос на остановку: ставится cancel() (DELETE /v0/pull, CtrlX TUI,
// lhctl pull stop), читается тиком прогресса download_one — false глушит
// curl; рабочие потоки поглощают флаг checkpoint'ами и в финале.
std::atomic<bool> g_cancel{false};

void set(State s) {
  std::lock_guard l(g_mtx);
  g_state = std::move(s);
  // GUI-уведомлений нет (headless): актуальный статус — lhctl pull / /v0/pull.
}

// Поглотить флаг отмены (checkpoint рабочей фазы между сетевыми вызовами).
// true — остановиться: флаг мог прийти, пока фаза шла.
bool take_cancel() { return g_cancel.exchange(false); }

// Конечное состояние по остановке: .part остаётся на диске, повторный pull
// докачивает; error несёт человеческое «остановлено» — его же покажут lhctl/TUI.
void set_stopped(const std::string& repo, const std::string& file, uint64_t done,
                 uint64_t total, const std::string& kind) {
  State s;
  s.state = "stopped";
  s.repo = repo;
  s.file = file;
  s.done = done;
  s.total = total;
  s.error = "остановлено";
  s.kind = kind;
  set(s);
  logf("pull: %s — остановлено по запросу", repo.c_str());
}

enum class Kind { Llm, Image, Family };

// Файл-кандидат. У llama репо одно на pull и dest = path; у image — у каждого
// слота свой репо и назначение (категория/имя в image-каталоге).
struct Cand {
  std::string path;     // путь файла в репо
  uint64_t size = 0;
  std::string sha;      // SHA256 из LFS-метаданных (пусто — мелочь без хеша)
  std::string repo;     // репо файла
  std::string dest;     // путь назначения относительно базового каталога
  std::string slot;     // слот рецепта (встроенный каталог); пусто — конвенция
};

// Репо открыт (не gated)? gated бывает bool или строкой ("manual"/"auto"/
// "false") — учитываем оба вида. err — готовый текст для статуса.
bool repo_open(const std::string& repo, std::string& err) {
  std::string out, e2;
  if (!lh::dl::get_string("https://huggingface.co/api/models/" + repo, out, e2)) {
    err = "репозиторий не читается: " + e2;
    return false;
  }
  nlohmann::json info;
  try {
    info = nlohmann::json::parse(out);
  } catch (...) {
    err = "ответ HuggingFace не разобрался";
    return false;
  }
  nlohmann::json gated = info.contains("gated") ? info["gated"] : nlohmann::json(false);
  bool locked = gated.is_boolean() ? gated.get<bool>()
                                   : (gated.is_string() && gated.get<std::string>() != "false");
  if (locked) {
    err = "репозиторий закрыт (gated) — нужен токен, скачивание недоступно";
    return false;
  }
  return true;
}

// Дерево файлов репо: path/size. blobs=true — дерево отдаёт и lfs.oid: второй
// источник SHA256, если paths-info не читается (падало на сетевом сбое — и
// pull молча качал неподтверждённые байты).
// SHA256 и точные размеры из LFS-метаданных; paths-info принимает
// {"paths": [...]}, не массив. Обрабатывает кандидатов своего репо — у
// image-ветки репо у слотов разные. Не читается — остаются oid'ы из дерева.
void enrich_sha(const std::string& repo, std::vector<Cand>& cands) {
  std::vector<Cand*> group;
  for (auto& c : cands)
    if (c.repo == repo) group.push_back(&c);
  if (group.empty()) return;
  nlohmann::json paths_req = {{"paths", nlohmann::json::array()}};
  for (auto& c : group) paths_req["paths"].push_back(c->path);
  std::string raw, e2;
  if (!lh::dl::post_json("https://huggingface.co/api/models/" + repo + "/paths-info/main",
                         paths_req.dump(), raw, e2)) {
    logf("pull: LFS-метаданные %s не читаются (%s) — полагаюсь на дерево", repo.c_str(),
         e2.c_str());
    return;
  }
  try {
    auto arr = nlohmann::json::parse(raw);
    for (auto& c : group)
      for (auto& p : arr)
        if (p.value("path", "") == c->path) {
          c->size = p.value("size", c->size);
          if (p.contains("lfs") && p["lfs"].is_object()) {
            c->size = p["lfs"].value("size", c->size);
            std::string oid = p["lfs"].value("oid", "");
            if (oid.rfind("sha256:", 0) == 0) oid = oid.substr(7);
            if (oid.size() == 64) c->sha = oid;
          }
        }
  } catch (...) { /* остаются oid'ы из дерева (blobs) — см. проверку ниже */ }
}

// Целостность — fail-closed: крупный файл (порог LFS у HF — 10 МиБ,
// с запасом 16) без SHA256 — это сбой обоих источников, а «качаем без
// проверки» превращал подмену тела ответа (CDN/зеркало) в тихий канал
// битого GGUF парсеру и детям. Мелочь, для которой API хеша не даёт,
// качаем, но с громкой записью в журнал и флагом unverified в статусе.
// st — текущее состояние (repo/kind): ошибка пишется от него.
bool sha_failclosed(std::vector<Cand>& cands, State& st) {
  for (auto& c : cands) {
    if (c.sha.size() != 64) c.sha.clear(); // мусор (не hex) — что нет хеша
    if (!c.sha.empty()) continue;
    if (c.size >= (16ull << 20)) {
      State e = st;
      e.state = "error";
      e.file = c.path;
      e.error = "не удалось получить SHA256 для «" + c.path +
                "» — крупный файл без проверки целостности не качаем";
      set(e);
      return false;
    }
    st.unverified = true;
    logf("pull: «%s» (%s) — SHA256 недоступен, качаем БЕЗ проверки целостности",
         c.path.c_str(), lh::fmt::human_bytes(c.size).c_str());
  }
  return true;
}

// Скачивание одного кандидата в base/dest: уже скачанное и целое — пропустить
// (уже скачанный файл перепроверяется хешем всегда: размер ловит только
// усечение/хвост, а не чужие байты того же размера — FN-DQ6_K 23.12; цена —
// минута sha256sum на большой пак при явном pull), иначе докачка .part
// curl'ом с прогрессом в общий стейт.
bool download_one(const std::string& base, const Cand& c, uint64_t done_before,
                  uint64_t total, std::string& err) {
  const std::string dest = base + c.dest;
  lh::ensure_dir(dest.substr(0, dest.find_last_of('/')));
  if (lh::file_exists(dest)) {
    uint64_t sz = lh::file_size(dest);
    if (sz == c.size) { // уже скачан
      // Anorthite-урок 23.12: файл ровно нужного размера с чужими байтами внутри
      // секции прошёл сверку размера (FN-DQ6_K: experts не тот, размер тот же) и
      // поехал в установку. Хеш — единственная проверка, которая ловит; она стоит
      // минуту на большом паке при явном ручном pull — приемлемо.
      bool intact = c.sha.empty() || lh::dl::sha256_file(dest) == c.sha;
      if (intact) return true;
      logf("pull: «%s» на диске не совпал с SHA256 — перекачиваем", c.dest.c_str());
    }
  }
  { std::lock_guard l(g_mtx); g_state.file = c.dest; }
  logf("pull: %s (%s)", c.dest.c_str(), lh::fmt::human_bytes(c.size).c_str());
  // Путь в URL — с процент-кодированием: пробелы и не-ASCII в именах
  // файлов HF иначе ломают строку HTTP-запроса.
  std::string url = "https://huggingface.co/" + c.repo + "/resolve/main/" +
                    lh::percent_encode_path(c.path);
  return lh::dl::download(url, dest, c.sha,
                          [&](const lh::dl::Progress& p) {
                            std::lock_guard l(g_mtx);
                            g_state.done = done_before + p.done;
                            g_state.total = total;
                            g_state.speed = p.speed;
                            return !g_cancel.load(std::memory_order_relaxed);
                          },
                          err);
}

// ---- image-ветка: художники ----------------------------------------------------
//
// Источники два. Встроенный каталог (image_catalog): слоты из разных репо
// (диффузия и энкодеры у квантизаторов, VAE в comfy-репо) + встроенный рецепт.
// Конвенция «org/repo»: в дереве репо recipes/*.json (ровно один) и по одному
// файлу в diffusion_models/ (.gguf), text_encoders/ (.gguf), vae/. Всё
// проверяется до первого байта — полуфабрикат в каталог не попадает; по
// завершении привязка дописывается в llmhost-image.json, и модель сразу видна
// в /v0/image и селекторе прокси (скан ходит в диск на каждый статус).

// Категория sd-server по слоту рецепта: имена полей привязки совпадают со
// слотами, имена каталогов — категориями sd-server. Единая точка — таблица
// слотов в image.h.
const char* category_of_slot(const std::string& slot) {
  return lh::image::category_of_slot(slot);
}

// План пулла из записи каталога (встроенная таблица или image-catalog.json):
// рецепт из набора движка + дерево каждого репо слота + файл точным именем.
// false — err называет причину (fail-closed до первого байта). Явная функция,
// а не рекурсия image_worker: скаут и быстрый путь зовут её с записью на
// руках, ре-вход по id с повторным чтением файла мог не найти запись
// обратно и уйти в бесконечность (аудит 30.11, С1).
bool catalog_entry_plan(const lh::image_catalog::Entry& a,
                        std::vector<Cand>& plan, std::string& recipe_id,
                        std::string& recipe_body, std::string& err) {
  recipe_id = a.id;
  // Рецепт — из набора движка (build_sd_server.sh харвестит recipes/
  // апстрима при установке — та же ревизия, что бинарник). Тела рецептов
  // в коде больше нет: единый источник — ревизия движка. recipe_src
  // переписывает поле id (qwen-image-2512 = апстримный qwen-image).
  // Fail-closed: без набора художник скачается, но рецепт для скана/
  // ребёнка не соберётся — честный отказ до первого байта.
  if (!lh::image_catalog::recipe_from_engine(lh::sup::image_engine_dir(), a,
                                             recipe_body, err))
    return false;
  // Дерево каждого уникального репо слота; файл — точным именем (пути VAE —
  // с подпапками comfy-репо).
  std::map<std::string, nlohmann::json> trees;
  for (const auto& s : a.slots) {
    const char* cat = category_of_slot(s.slot);
    if (!cat) {
      err = std::string("неизвестный слот «") + s.slot + "» в записи каталога";
      return false;
    }
    if (!trees.count(s.repo)) {
      if (!repo_open(s.repo, err) || !lh::dl::hf_tree(s.repo, trees[s.repo], err))
        return false;
    }
    bool hit = false;
    for (const auto& f : trees[s.repo]) {
      if (!f.is_object() || f.value("type", "") != "file") continue;
      std::string path = f.value("path", "");
      if (path != s.file) continue;
      Cand c;
      c.repo = s.repo;
      c.path = path;
      c.dest = std::string(cat) + "/" + s.dest;
      c.size = f.value("size", (uint64_t)0);
      c.sha = oid_of(f);
      c.slot = s.slot;
      plan.push_back(std::move(c));
      hit = true;
      break;
    }
    if (!hit) {
      err = "в " + std::string(s.repo) + " нет файла «" + s.file +
            "» — запись каталога устарела, источник переименовали";
      return false;
    }
  }
  return true;
}

// Резолв художника и план слотов: запись каталога → репо-конвенция → скаут.
// write_entry: скаут записывает собранную раскладку в image-catalog.json
// (рабочий пулл); смета (dry-run) — false, побочных эффектов ноль.
// false — err называет причину (fail-closed до первого байта). Явная функция,
// а не рекурсия: скаут и быстрый путь зовут её с записью на руках, ре-вход
// по id с повторным чтением файла мог не найти запись обратно и уйти в
// бесконечность (аудит 30.11, С1).
bool image_plan(const std::string& repo_or_alias, const std::string& dir,
                std::vector<Cand>& plan, std::string& recipe_id,
                std::string& recipe_body, bool write_entry, std::string& err) {
  lh::image_catalog::Entry a;
  if (lh::image_catalog::find(dir, repo_or_alias, a)) {
    std::string perr;
    if (!catalog_entry_plan(a, plan, recipe_id, recipe_body, perr)) {
      err = perr;
      return false;
    }
    return true;
  }
  nlohmann::json tree;
  std::string e2;
  if (!repo_open(repo_or_alias, e2) || !lh::dl::hf_tree(repo_or_alias, tree, e2)) {
    err = e2;
    return false;
  }
  // Конвенция — ровно один recipes/*.json. Не легла — скаут раскладок:
  // собираем запись по рецепту из набора движка и эвристикам источников,
  // пишем её в image-catalog.json и продолжаем как каталоговое имя.
  // (Семейства, которых движок не знает, скаут честно отклонит —
  // движок эту арку всё равно не умеет.)
  int n_recipes = 0;
  for (const auto& f : tree)
    if (f.is_object() && f.value("type", "") == "file") {
      std::string p = f.value("path", "");
      if (p.rfind("recipes/", 0) == 0 && p.size() > 13 &&
          strcasecmp(p.c_str() + p.size() - 5, ".json") == 0)
        ++n_recipes;
    }
  if (n_recipes != 1) {
    // Уже скаутили это семейство? Имя репо — не id записи; после первого
    // успеха повторный пулл по имени репо находит запись по
    // нормализованному id — без повторного скаута (HF API не дёргаем).
    lh::image_catalog::Entry known;
    if (lh::image_catalog::find(
            dir, lh::image_catalog::scout_id_for(repo_or_alias), known)) {
      // Быстрый путь: план по найденной записи, без рекурсии.
      std::string perr;
      if (!catalog_entry_plan(known, plan, recipe_id, recipe_body, perr)) {
        err = perr;
        return false;
      }
      return true;
    }
    lh::image_catalog::Entry sc;
    auto fetcher = [&](const std::string& r, nlohmann::json& t, std::string& e3) {
      if (r == repo_or_alias) {
        t = tree;
        return true;
      }
      return repo_open(r, e3) && lh::dl::hf_tree(r, t, e3);
    };
    if (!lh::image_catalog::scout_of(repo_or_alias, tree,
                                     lh::sup::image_engine_dir(), dir, fetcher,
                                     sc, e2)) {
      err = "в репозитории нет recipes/*.json — конвенция: рецепт sd-server + "
            "diffusion_models/ + text_encoders/ + vae/; скаут не разобрал: " +
            e2;
      return false;
    }
    if (write_entry) {
      std::string uerr;
      if (!lh::image_catalog::catalog_upsert(dir, sc, uerr)) {
        err = "скаут собрал раскладку, но в image-catalog.json не записал: " + uerr;
        return false;
      }
      logf("pull: скаут собрал раскладку «%s» из %s (диффузия %s) — запись в "
           "image-catalog.json, пулл по ней",
           sc.id.c_str(), repo_or_alias.c_str(),
           sc.slots.empty() ? "?" : sc.slots.front().file.c_str());
    }
    // План по записи скаута напрямую (имя репо — не id!): прежний
    // ре-вход image_worker(sc.id) был рекурсией без ограничителя —
    // запись, не читающаяся обратно, вела к повторному скауту или
    // бесконечному кругу (аудит 30.11, С1).
    std::string perr;
    if (!catalog_entry_plan(sc, plan, recipe_id, recipe_body, perr)) {
      err = perr;
      return false;
    }
    return true;
  }
  std::vector<std::string> recipes;
  for (const auto& f : tree) {
    if (!f.is_object() || f.value("type", "") != "file") continue;
    std::string path = f.value("path", "");
    if (!lh::safe_rel_path(path)) {
      err = "в репозитории небезопасное имя файла: " + path;
      return false;
    }
    size_t slash = path.find('/');
    std::string top = slash == std::string::npos ? "" : path.substr(0, slash);
    if (top == "recipes" && path.size() > 13 &&
        strcasecmp(path.c_str() + path.size() - 5, ".json") == 0) {
      recipes.push_back(path);
      continue;
    }
    if (!lh::image::is_catalog_dir_name(top)) continue; // README и прочее — мимо
    // Диффузия и энкодер — только GGUF (ребёнок ест только их), VAE — любая
    // раскладка (safetensors).
    if ((top == "diffusion_models" || top == "text_encoders") &&
        (path.size() <= 5 || strcasecmp(path.c_str() + path.size() - 5, ".gguf") != 0)) {
      err = top + ": только .gguf, а не «" + path + "»";
      return false;
    }
    Cand c;
    c.repo = repo_or_alias;
    c.path = path;
    c.dest = path; // категории уже в пути репо
    c.size = lh::size_of(f);
    c.sha = lh::oid_of(f);
    plan.push_back(std::move(c));
  }
  if (recipes.size() != 1) {
    err = recipes.empty()
              ? "в репозитории нет recipes/*.json — конвенция: рецепт sd-server + "
                "diffusion_models/ + text_encoders/ + vae/; или имя из каталога "
                "художников (lhctl image pull без имени)"
              : "в репозитории несколько рецептов — нужен ровно один recipes/*.json";
    return false;
  }
  recipe_id = recipes[0].substr(8, recipes[0].size() - 13); // без «recipes/» и «.json»
  if (!lh::image::id_ok(recipe_id)) {
    err = "id рецепта «" + recipe_id + "» — только [A-Za-z0-9._-]: переименуйте "
          "recipes/<id>.json";
    return false;
  }
  for (const char* cat : {"diffusion_models", "text_encoders", "vae"}) {
    int n = 0;
    std::string example;
    for (auto& c : plan)
      if (c.dest.rfind(std::string(cat) + "/", 0) == 0) {
        ++n;
        example = c.dest;
      }
    // Проектор в конвенции: в text_encoders/ рядом с энкодером может лежать
    // «mmproj*» (регистр по конвенциям HF плавает) — штатная раскладка
    // edit-моделей вне каталога; пара «ровно один проектор + ровно один
    // энкодер». Остальные категории — строго один файл.
    const bool projector_pair =
        std::string(cat) == "text_encoders" && n == 2 &&
        [&] {
          int mm = 0, plain = 0;
          for (auto& c : plan)
            if (c.dest.rfind("text_encoders/", 0) == 0) {
              std::string low = c.dest;
              for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
              (low.find("mmproj") != std::string::npos ? mm : plain) += 1;
            }
          return mm == 1 && plain == 1;
        }();
    if (n != 1 && !projector_pair) {
      err = std::string("в ") + cat + "/ должен быть ровно один файл, а их " +
            std::to_string(n) + (n ? " («" + example + "»…)" : "");
      if (std::string(cat) == "text_encoders" && n == 2)
        err += "; проектором считаем файл «mmproj*» рядом с одним энкодером";
      return false;
    }
  }
  return true;
}

void image_worker(const std::string& repo_or_alias) {
  const std::string dir = lh::image::models_dir_resolved(config::current());
  auto fail = [&](const std::string& msg, const std::string& file = "",
                  uint64_t done = 0, uint64_t total = 0) {
    State s;
    s.state = "error";
    s.repo = repo_or_alias;
    s.file = file;
    s.done = done;
    s.total = total;
    s.error = msg;
    s.kind = "image";
    set(s);
  };

  std::vector<Cand> plan;
  std::string recipe_id, recipe_body; // тело пусто — рецепт едет из репо-конвенции
  std::string perr;
  if (!image_plan(repo_or_alias, dir, plan, recipe_id, recipe_body,
                  /*write_entry=*/true, perr)) {
    fail(perr);
    return;
  }

  // Сборка плана — несколько сетевых вызовов (деревья репо слотов):
  // отмена, пришедшая сюда, поглощается до медленной SHA-фазы.
  if (take_cancel()) { set_stopped(repo_or_alias, "", 0, 0, "image"); return; }

  // SHA256 по группам репо; крупное без хеша — отказ (тот же fail-closed).
  State st;
  st.state = "resolving";
  st.repo = repo_or_alias;
  st.kind = "image";
  {
    std::set<std::string> repos;
    for (auto& c : plan) repos.insert(c.repo);
    for (const auto& r : repos) enrich_sha(r, plan);
    if (!sha_failclosed(plan, st)) return;
  }

  st.state = "downloading";
  uint64_t total = 0;
  for (auto& c : plan) total += c.size;
  st.total = total;
  set(st);
  if (take_cancel()) { set_stopped(repo_or_alias, "", 0, total, "image"); return; }

  uint64_t done_before = 0;
  for (auto& c : plan) {
    std::string de;
    if (!download_one(dir + "/", c, done_before, total, de)) {
      if (take_cancel()) { set_stopped(repo_or_alias, c.dest, done_before, total, "image"); return; }
      fail(de, c.dest, done_before, total);
      return;
    }
    done_before += c.size;
  }

  // Рецепт: отсутствующий — положить (правки пользователя ценнее повтора),
  // существующий — сверить с набором движка и при расхождении пожаловаться
  // один раз: рецепт на диске устаревает молча (29.11: ref_images не доехал
  // до скана, гейт отказывал до ручной правки). recipes/ может не существовать
  // (у встроенного каталога в неё ничего не качается — mkdir обязателен).
  if (!recipe_body.empty()) {
    std::string rp = (fs::path(dir) / "recipes" / (recipe_id + ".json")).string();
    std::string on_disk = lh::read_small_file(rp);
    if (on_disk.empty()) {
      lh::ensure_dir((fs::path(dir) / "recipes").string());
      if (!lh::write_small_file(rp, recipe_body)) {
        fail("рецепт не записался: " + rp);
        return;
      }
    } else if (on_disk != recipe_body) {
      logf("pull: рецепт %s на диске отличается от набора движка — "
           "правки пользователя на месте, но скан/гейты читают файл; "
           "свежий рецепт: <engine>/recipes/%s.json",
           recipe_id.c_str(), recipe_id.c_str());
    }
  }

  // Привязка: модель сразу видна в /v0/image и селекторе прокси. Слот известен
  // (встроенный каталог) — отображение прямое; конвенция — по префиксу: там
  // «ровно один файл на категорию» проверено выше (проектор/токенизатор
  // конвенцией не поддерживаются — см. «Отложенное» карты).
  lh::image::Binding b;
  b.id = recipe_id;
  b.recipe = recipe_id;
  for (const auto& c : plan) {
    if (!c.slot.empty()) {
      b.slots[c.slot] = c.dest;
    } else if (c.dest.rfind("diffusion_models/", 0) == 0) b.slots["diffusion_model"] = c.dest;
    else if (c.dest.rfind("text_encoders/", 0) == 0) {
      // Слот по имени: «mmproj*» — проектор ref-images (llm_vision), остальное
      // — энкодер; проверка пары выше.
      std::string low = c.dest;
      for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
      b.slots[low.find("mmproj") != std::string::npos ? "llm_vision" : "llm"] = c.dest;
    } else if (c.dest.rfind("vae/", 0) == 0) b.slots["vae"] = c.dest;
  }
  std::string berr;
  if (!lh::image::binding_upsert(dir, b, berr)) {
    fail("файлы скачаны, но привязка не записалась: " + berr);
    return;
  }

  logf("pull: image-модель «%s» готова (%s)", recipe_id.c_str(), dir.c_str());
  g_cancel = false; // отмена, пришедшая на последнем файле, не должна висеть
  {
    State fin;
    fin.state = "done";
    fin.repo = repo_or_alias;
    fin.done = fin.total = total;
    fin.unverified = st.unverified;
    fin.kind = "image";
    set(std::move(fin));
  }
}

} // namespace

bool busy() {
  std::lock_guard l(g_mtx);
  return g_state.state == "resolving" || g_state.state == "downloading";
}

bool cancel(std::string& err) {
  std::lock_guard l(g_mtx);
  if (g_state.state != "resolving" && g_state.state != "downloading") {
    err = "скачивание не идёт";
    return false;
  }
  g_cancel = true;
  return true;
}

std::string status_json() {
  std::lock_guard l(g_mtx);
  nlohmann::json j = {{"state", g_state.state},
                      {"kind", g_state.kind},
                      {"repo", g_state.repo},
                      {"file", g_state.file},
                      {"done", g_state.done},
                      {"total", g_state.total},
                      {"speed", g_state.speed}};
  if (!g_state.error.empty()) j["error"] = g_state.error;
  if (g_state.unverified) j["unverified"] = true;
  if (g_cancel.load(std::memory_order_relaxed)) j["stopping"] = true;
  return j.dump(2);
}

static void family_worker(const std::string& repo, const std::string& file_filter);

bool start_kind(Kind kind, const std::string& repo_in, const std::string& file_filter,
                const PullOpts& opts, std::string& err) {
  {
    std::lock_guard l(g_mtx);
    // Проверка и бронирование — под одним замком: два одновременных POST
    // /v0/pull иначе оба проходили проверку и качали в один и тот же .part
    // (государство «resolving» раньше ставилось только в рабочем потоке).
    if (g_state.state == "resolving" || g_state.state == "downloading") {
      err = "скачивание уже идёт";
      return false;
    }
    // Инвариант жизни флага: к моменту, когда состояние покинуло
    // resolving/downloading, рабочий поток его уже поглотил (checkpoint/
    // финал) или сбросил; сброс здесь — страховка от ранних выходов
    // (fail_idle и сбор image-плана), чтобы новый pull не унаследовал
    // чужую отмену и не умер мгновенным «stopped».
    g_cancel = false;
    g_state.state = "resolving";
    g_state.repo = repo_in;
    g_state.kind = kind == Kind::Image  ? "image"
                   : kind == Kind::Family ? "anorthite"
                                          : "llm";
    g_state.error.clear();
  }
  auto fail_idle = [&](const std::string& msg) {
    g_cancel = false; // отмена из окна «забронировано — не стартовало»
    std::lock_guard l(g_mtx);
    std::string k = g_state.kind;
    g_state = State{};
    g_state.kind = k;
    err = msg;
    return false;
  };
  std::string repo;
  bool aliased = false;
  if (kind == Kind::Family) {
    // Только «org/repo»: каталога имён у descriptor-семей нет (v1).
    // Нормализуем ПРИНЯТЫЙ repo_in: пустая локальная repo здесь —
    // «получено «»»» на каждом старте (дефект v1, пак не качался вовсе).
    repo = repo_in;
    if (!lh::normalize_hf_repo(repo, err)) return fail_idle(err);
    // Движок семьи должен быть установлен: без него качать можно (модель
    // дождётся движка), но честнее сразу назвать недостающее.
    const family::FamilyDesc fd = family::anorthite_desc();
    if (!family_rt::installed(fd))
      logf("pull: движок anorthite не установлен — пак дождёт установку "
           "(lhctl engine install anorthite)");
  } else if (kind == Kind::Image) {
    // Имя каталога художников или «org/repo» с раскладкой-конвенцией. Что это —
    // решает дерево репо в рабочем потоке; здесь только честный отказ для
    // строки, которая не может быть ни тем, ни другим.
    lh::image_catalog::Entry cat_probe;
    if (!lh::image_catalog::find(lh::image::models_dir_resolved(config::current()),
                                 repo_in, cat_probe)) {
      std::string norm_err;
      if (!lh::normalize_hf_repo(repo, norm_err)) { // нормализует repo на месте
        err = "«" + repo_in + "» нет в каталоге художников, и это не «org/repo» — " +
              norm_err + " (каталог: lhctl image pull без имени)";
        return fail_idle(err);
      }
    }
  } else if (!lh::resolve_llm_repo(repo_in, repo, aliased, err)) {
    return fail_idle(err); // сбои резолва — sync-400, не 202-и-молчание
  }

  std::thread([kind, repo, repo_in, file_filter, aliased, companions = opts.companions] {
    if (kind == Kind::Family) {
      family_worker(repo, file_filter);
      return;
    }
    if (kind == Kind::Image) {
      image_worker(repo_in);
      return;
    }
    // Карточка каталога нужна, когда фильтр — квант (модуль качается как
    // есть, рекомендовать нечего): лишнего вызова HF избегаем.
    std::string dj;
    if (file_filter.empty() || !lh::module_filter(file_filter)) {
      std::string e2d;
      dj = lh::catalog::detail_json(repo, e2d); // пусто — репо не в каталоге
    }
    State st;
    st.state = "resolving";
    st.repo = repo;
    set(st);
    logf("pull: %s", repo.c_str());

    std::string e2;
    if (!repo_open(repo, e2)) {
      State s = st;
      s.state = "error";
      s.error = e2;
      set(s);
      return;
    }

    nlohmann::json tree;
    if (!lh::dl::hf_tree(repo, tree, e2)) {
      State s = st;
      s.state = "error";
      s.error = e2;
      set(s);
      return;
    }
    if (take_cancel()) { set_stopped(repo, "", 0, 0, "llm"); return; }

    // План (кандидаты .gguf с kind) — общая функция с dry-run; сеть уже
    // позади: карточка, деревья, unsafe/empty/multi-проверки внутри.
    std::vector<lh::PlanItem> items;
    std::string filter, comp, perr;
    if (!lh::build_llm_plan(repo, aliased, dj, tree, file_filter, companions, items,
                            filter, comp, perr)) {
      State s = st;
      s.state = "error";
      s.error = perr;
      set(s);
      return;
    }
    if (!filter.empty() && aliased && file_filter.empty())
      logf("pull: «%s» → %s, выбор каталога: «%s»", repo_in.c_str(), repo.c_str(),
           filter.c_str());
    if (!comp.empty()) logf("pull: к кванту добавляю %s", comp.c_str());
    std::vector<Cand> cands;
    for (auto& it : items) {
      Cand c;
      c.repo = repo;
      c.path = it.path;
      c.dest = it.path;
      c.size = it.size;
      c.sha = it.sha;
      cands.push_back(std::move(c));
    }

    enrich_sha(repo, cands);
    if (!sha_failclosed(cands, st)) return;

    // Куда: <models_dir>/<org>/<repo>/<путь из репо>.
    config::Config cfg = config::current();
    std::string dir = config::models_dir_resolved(cfg);
    std::string repo_dir = dir + "/" + repo;
    lh::ensure_dir(repo_dir);

    st.state = "downloading";
    uint64_t total = 0;
    for (auto& c : cands) total += c.size;
    st.total = total;
    set(st);
    if (take_cancel()) { set_stopped(repo, "", 0, total, "llm"); return; }

    uint64_t done_before = 0;
    for (auto& c : cands) {
      std::string de;
      if (!download_one(repo_dir + "/", c, done_before, total, de)) {
        if (take_cancel()) { set_stopped(repo, c.dest, done_before, total, "llm"); return; }
        State s = st;
        s.state = "error";
        s.file = c.path;
        s.done = done_before;
        s.total = total;
        s.error = de;
        set(s);
        return;
      }
      done_before += c.size;
    }
    logf("pull: %s готово", repo.c_str());
    g_cancel = false; // отмена, пришедшая на последнем файле, не должна висеть
    lh::sup::registry_changed(); // пресет роутера: новая модель — не ждать вотчер
    {
      State fin;
      fin.state = "done";
      fin.repo = repo;
      fin.done = fin.total = total;
      fin.unverified = st.unverified; // флаг «качалось без хеша» доживает до статуса
      set(std::move(fin));
    }

    // Обратная подсказка: скачали маленькую модель той же семьи, что уже
    // стоит большой? Она — кандидат в draft (ключ «model-draft»).
    std::vector<std::string> done_files;
    for (auto& c : cands) done_files.push_back(repo_dir + "/" + c.path);
    auto locals = lh::modelreg::scan(dir);
    for (auto& f : done_files) {
      lh::gguf::Meta meta;
      std::string perr;
      uint64_t sz = lh::file_size(f);
      if (!lh::gguf::parse_header(f, meta, perr) || !meta.n_layers) continue;
      for (auto& big : locals) {
        if (big.arch != meta.arch || !big.meta.n_layers || big.size < sz * 4) continue;
        size_t s = f.find_last_of('/');
        std::string small = s == std::string::npos ? f : f.substr(s + 1);
        if (small.size() > 5) small.erase(small.size() - 5);
        logf("pull: «%s» подходит как draft для «%s»: добавьте в model_overrides.json "
             "ключ \"model-draft\": \"%s\".",
             small.c_str(), big.name.c_str(), small.c_str());
      }
    }
  }).detach();
  return true;
}

bool start(const std::string& repo_in, const std::string& file_filter, std::string& err,
           const PullOpts& opts) {
  return start_kind(Kind::Llm, repo_in, file_filter, opts, err);
}

bool start_image(const std::string& repo_or_alias, std::string& err) {
  return start_kind(Kind::Image, repo_or_alias, "", PullOpts{}, err);
}

bool start_family(const std::string& repo, const std::string& file_filter,
                  std::string& err) {
  return start_kind(Kind::Family, repo, file_filter, PullOpts{}, err);
}

// ---- смета до старта (dry-run) --------------------------------------------------

// Слот image-кандидата для сметы: из записи каталога; у конвенции слота нет —
// назначение читается по категории dest (проектор/токенизатор конвенцией не
// поддерживаются — см. «Отложенное» карты).
std::string item_kind_of(const Cand& c) {
  if (!c.slot.empty()) return c.slot;
  if (c.dest.rfind("diffusion_models/", 0) == 0) return "diffusion_model";
  if (c.dest.rfind("text_encoders/", 0) == 0) return "llm";
  if (c.dest.rfind("vae/", 0) == 0) return "vae";
  return c.slot;
}

// Скачивание пака descriptor-семьи: план «контейнер+части», enrich, download,
// реестр. Раскладка dest — та же «org/repo/», механика одна с llama-веткой.
void family_worker(const std::string& repo, const std::string& file_filter) {
  const family::FamilyDesc fd = family::anorthite_desc();
  State st;
  st.state = "resolving";
  st.repo = repo;
  st.kind = "anorthite";
  set(st);
  std::string e2;
  nlohmann::json tree;
  if (!repo_open(repo, e2) || !lh::dl::hf_tree(repo, tree, e2)) {
    State s = st;
    s.state = "error";
    s.error = e2;
    set(s);
    return;
  }
  std::vector<lh::PlanItem> items;
  std::string filter;
  if (!lh::build_family_plan(fd.container.trunk_ext, tree, file_filter, items,
                             filter, e2)) {
    State s = st;
    s.state = "error";
    s.error = e2;
    set(s);
    return;
  }
  st.file = filter;
  set(st);
  const std::string base =
      (std::filesystem::path(config::models_dir_resolved(config::current())) / repo)
          .string();
  lh::ensure_dir(base);
  // Cand = единая форма для enrich_sha (LFS-oid'ы) и download_one (.part,
  // докачка, прогресс в общий стейт — как в llama/image ветках).
  std::vector<Cand> cands;
  uint64_t total = 0;
  for (auto& it : items) {
    Cand c;
    c.path = it.path;
    c.size = it.size;
    c.sha = it.sha;
    c.repo = repo;
    c.dest = "/" + it.path.substr(it.path.find_last_of('/') + 1);
    cands.push_back(std::move(c));
    total += it.size;
  }
  enrich_sha(repo, cands);
  for (auto& c : cands)
    if (c.sha.empty()) {
      // Fail-closed: большой файл без хеша не качаем (тот же порог, что
      // у llama-ветки — sha_failclosed).
      if (c.size >= (16ull << 20)) {
        State s = st;
        s.state = "error";
        s.error = "нет sha256 у " + c.path + " — качаемое без проверки не берём";
        set(s);
        return;
      }
      c.sha = "";
    }
  uint64_t done_before = 0;
  for (auto& c : cands) {
    if (g_cancel.load(std::memory_order_relaxed)) {
      State s = st;
      s.state = "stopped";
      set(s);
      return;
    }
    if (!download_one(base, c, done_before, total, e2)) {
      State s = st;
      s.state = g_cancel.load(std::memory_order_relaxed) ? "stopped" : "error";
      if (!g_cancel.load(std::memory_order_relaxed)) s.error = e2;
      set(s);
      return;
    }
    done_before += c.size;
  }
  sup::registry_changed();
  State fin = st;
  fin.state = "done";
  fin.total = total;
  fin.done = total;
  set(fin);
  logf("pull: %s — пак готов (%zu шт., %s)", repo.c_str(), cands.size(),
       lh::fmt::human_bytes(total).c_str());
}

bool dry_run(const std::string& repo_in, const std::string& file_filter,
             const std::string& kind, bool companions_on, PlanResult& out,
             std::string& err) {
  out = PlanResult{};
  if (kind == "anorthite") {
    std::string repo = repo_in;
    if (!lh::normalize_hf_repo(repo, err)) return false;
    nlohmann::json tree;
    std::string e2;
    if (!repo_open(repo, e2) || !lh::dl::hf_tree(repo, tree, e2)) {
      err = e2;
      return false;
    }
    std::vector<lh::PlanItem> items;
    std::string filter;
    if (!lh::build_family_plan("anorthite" == kind ? family::anorthite_desc().container.trunk_ext
                                                : ".basalt",
                               tree, file_filter, items, filter, err))
      return false;
    out.repo = repo;
    out.filter = filter;
    out.items = std::move(items);
    for (const auto& it : out.items) out.total += it.size;
    return true;
  }
  if (kind == "image") {
    // Строка, которая не может быть ни именем каталога, ни «org/repo», —
    // честный отказ до сети (та же проверка, что у start перед 202).
    std::string repo = repo_in;
    lh::image_catalog::Entry probe;
    if (!lh::image_catalog::find(lh::image::models_dir_resolved(config::current()),
                                 repo_in, probe)) {
      std::string norm_err;
      if (!lh::normalize_hf_repo(repo, norm_err)) {
        err = "«" + repo_in + "» нет в каталоге художников, и это не «org/repo» — " +
              norm_err + " (каталог: lhctl image pull без имени)";
        return false;
      }
    }
    // Resolve + план без записи: скаут не пишет image-catalog.json —
    // смета не оставляет побочных следов.
    const std::string dir = lh::image::models_dir_resolved(config::current());
    std::vector<Cand> plan;
    std::string recipe_id, recipe_body;
    if (!image_plan(repo_in, dir, plan, recipe_id, recipe_body,
                    /*write_entry=*/false, err))
      return false;
    out.repo = repo_in;
    for (const auto& c : plan) {
      out.items.push_back({c.path, item_kind_of(c), c.sha, c.size});
      out.total += c.size;
    }
    return true;
  }

  // llm: алиас → repo, карточка (пустая строка — репо не в каталоге),
  // дерево, план. Сеть — только метаданные HF (секунды), состояние пулла
  // не трогается и single-flight не занимается: смета работает и во время
  // идущего скачивания.
  std::string repo;
  bool aliased = false;
  if (!lh::resolve_llm_repo(repo_in, repo, aliased, err)) return false;
  out.repo = repo;
  std::string dj;
  if (file_filter.empty() || !lh::module_filter(file_filter)) {
    std::string e2d;
    dj = lh::catalog::detail_json(repo, e2d);
  }
  std::string e2;
  nlohmann::json tree;
  if (!repo_open(repo, e2) || !lh::dl::hf_tree(repo, tree, e2)) {
    err = e2;
    return false;
  }
  std::vector<lh::PlanItem> items;
  std::string filter, comp;
  if (!lh::build_llm_plan(repo, aliased, dj, tree, file_filter, companions_on, items,
                          filter, comp, err))
    return false;
  out.filter = filter;
  out.items = std::move(items);
  for (const auto& it : out.items) out.total += it.size;
  return true;
}

std::string plan_json(const PlanResult& p) {
  nlohmann::json items = nlohmann::json::array();
  for (const auto& it : p.items)
    items.push_back({{"path", it.path}, {"kind", it.kind}, {"size", it.size},
                     {"sha", it.sha}});
  nlohmann::json j = {{"repo", p.repo}, {"filter", p.filter}, {"items", items},
                      {"total", p.total}};
  return j.dump(2);
}

// ---- недокачанные загрузки ----------------------------------------------------

std::vector<PartDownload> scan_parts(const std::string& models_dir) {
  std::vector<PartDownload> out;
  std::vector<std::string> dirs{models_dir};
  for (int depth = 0; depth < 3 && !dirs.empty(); ++depth) {
    std::vector<std::string> next;
    for (auto& d : dirs) {
      std::error_code ec;
      fs::directory_iterator it(d, ec), end;
      if (ec) continue;
      for (; it != end; it.increment(ec)) {
        if (ec) break;
        const fs::directory_entry& e = *it;
        std::string full = e.path().string();
        std::string name = e.path().filename().string();
        std::error_code ec2;
        if (e.is_directory(ec2)) {
          // Каталоги image-моделей — другая раскладка: .part там докачивается
          // повторным image-pull, а «repo» из двух компонентов бессмыслен.
          if (depth > 0 || !lh::image::is_catalog_dir_name(name)) next.push_back(full);
          continue;
        }
        size_t n = name.size();
        if (n <= 5 || strcasecmp(name.c_str() + n - 5, ".part") != 0) continue;
        PartDownload p;
        p.path = full;
        p.size = lh::file_size(full);
        name.erase(name.size() - 5); // без ".part"
        p.file = name;
        // repo для докачки: первые два уровня каталогов относительно models_dir.
        std::string rel = full.substr(models_dir.size() + 1);
        std::vector<std::string> comps;
        size_t pos = 0;
        while ((pos = rel.find('/')) != std::string::npos) {
          comps.push_back(rel.substr(0, pos));
          rel.erase(0, pos + 1);
        }
        if (comps.size() >= 2) p.repo = comps[0] + "/" + comps[1];
        out.push_back(std::move(p));
        if (out.size() >= 20) return out;
      }
    }
    dirs = std::move(next);
  }
  return out;
}

} // namespace lh::pull
