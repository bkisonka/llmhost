#include "image_catalog.h"

#include "image.h"
#include "download.h"
#include "util.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <mutex>
#include <set>

#include <nlohmann/json.hpp>

namespace lh::image_catalog {

namespace fs = std::filesystem;

namespace {

// Битые записи файла жалуемся один раз на состояние файла — статус ходит в
// каталог часто, спамить нельзя (как complain_once в image.cpp).
std::mutex g_complained_mtx;
std::set<std::string> g_complained;

void complain_once(const std::string& key, const std::string& msg) {
  std::lock_guard l(g_complained_mtx);
  if (g_complained.insert(key).second) logf("image catalog: %s", msg.c_str());
}

// Встроенная таблица — дефолт для свежих установок. Файл-надстройка
// перекрывает записи по id (см. шапку заголовка).
const std::vector<Entry>& builtin() {
  static const std::vector<Entry> k = {
      {.id = "z-image-turbo", .note = "Z-Image Turbo (Tongyi), 9 шагов, турбо-дистилл",
       .slots = {{"diffusion_model", "unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q8_0.gguf",
         "z-image-turbo-Q8_0.gguf"},
        {"llm", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
         "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"},
        {"vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors",
         "flux1-ae.safetensors"}}},
      {.id = "qwen-image-21-turbo", .note = "Qwen Image 2.1 Turbo (Qwen), 8 шагов, турбо-дистилл",
       // Рецепт — встроенный qwen-image-21-turbo sd-server (id совпадает —
       // ребёнок узнаёт его при рантайм-смене); custom_sigmas из него —
       // фиксированное расписание дистиллята, скан несёт его --custom-sigmas.
       .slots = {{"diffusion_model", "unsloth/Qwen-Image-2.1-Turbo-GGUF",
         "qwen-image-2.1-turbo-F16.gguf", "qwen-image-2.1-turbo-F16.gguf"},
        {"llm", "unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
         "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"},
        // Проектор для редактирования: движку обязателен, когда энкодер —
        // отдельный GGUF (без него edits — честный отказ ребёнка «provide
        // --llm_vision»; dest — именной, чтобы не делить generic-файл с чужой
        // моделью в text_encoders/).
        {"llm_vision", "unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-BF16.gguf",
         "qwen3-vl-8b-mmproj-BF16.gguf"},
        {"vae", "Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors",
         "qwen-image-2.1-vae.safetensors"}}},
      // 20B MMDiT — на 24 ГБ карте вместе с энкодером Q8_0 не влезает
      // (диффузия 20.3 ГиБ + энкодер 4.4 ГиБ), Q5_K_M — крупнейший квант
      // с запасом под активации (в сумме ~19 ГиБ, как у 2.1-turbo).
      // Рецепт — встроенный qwen-image sd-server (арка та же,
      // 2512 обновляет только веса), дефолт flow_shift 3.0 у ребёнка
      // совпадает с рекомендацией; t2i без edits (ref_images нет) —
      // эксперимент «ref на base-весах» закрыт: канал якорится композицию,
      // инструкции не следует (29.11).
      {.id = "qwen-image-2512", .note = "Qwen Image 2512 (Qwen), 20B, t2i",
       // Рецепта qwen-image-2512 в наборе движка нет — это апстримный
       // qwen-image с переписанным id (арка та же, 2512 меняет только веса).
       .recipe_src = "qwen-image",
       .slots = {{"diffusion_model", "unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q5_K_M.gguf",
         "qwen-image-2512-Q5_K_M.gguf"},
        {"llm", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
         "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"},
        {"vae", "Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors",
         "qwen-image-vae.safetensors"}}},
      // Редактор — отдельная линейка весов на той же арке (official:
      // карточка 2512 заявляет только t2i, редактирование — Qwen-Image-Edit).
      // Рецепт — встроенный qwen-image-edit-2511; context.model_args
      // (zero_cond_t) ребёнок выводит из весов сам (тензор
      // __index_timestep_zero__). Энкодер/проектор/VAE общие с 2512 —
      // повторный pull существующие файлы не перекачивает. Q5_K_M — тот же
      // весовой след, что проверен живьём на 2512+проектор (20.2 ГиБ весов,
      // edits 1024² — 21 ГиБ resident).
      {.id = "qwen-image-edit-2511", .note = "Qwen Image Edit 2511 (Qwen), 20B, ref-images",
       .slots = {{"diffusion_model", "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q5_K_M.gguf",
         "qwen-image-edit-2511-Q5_K_M.gguf"},
        {"llm", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
         "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"},
        {"llm_vision", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-BF16.gguf",
         "qwen2.5-vl-7b-mmproj-BF16.gguf"},
        {"vae", "Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors",
         "qwen-image-vae.safetensors"}}},
      // MOSS-Image-SFT (OpenMOSS), 5.1B MMDiT, t2i (ref_images в рецепте нет
      // — edits-гейт прикрывает). Первый слот tokenizer по таблице kSlots:
      // ребёнок без официального Qwen3.5 tokenizer.json MOSS отказывает
      // («requires the official Qwen3.5 tokenizer.json»), required-гейт не
      // пускает генерацию до докачки. Энкодер — Qwen3.5-9B (конвенция слота
      // llm — Q4_K_M). Nunchaku-линейка lite-infer (NVFP4 W4A4, Diffusers-
      // форк, только Blackwell) — не наш путь: движок GGUF-ный, sd-server
      // MOSS поддерживает нативно.
      // 5.1B диффузия: Q8_0 5.11 ГиБ — влезает на 24 ГБ карту с энкодером
      // Q4_K_M (5.29) и VAE с запасом (~13 ГиБ суммарно с буферами).
      {.id = "moss-image-sft", .note = "MOSS Image SFT (OpenMOSS), 5.1B, t2i, слот tokenizer",
       .slots = {{"diffusion_model", "unsloth/MOSS-Image-SFT-GGUF", "MOSS-Image-SFT-Q8_0.gguf",
         "MOSS-Image-SFT-Q8_0.gguf"},
        {"llm", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf",
         "Qwen3.5-9B-Q4_K_M.gguf"},
        {"tokenizer", "OpenMOSS-Team/MOSS-Image-SFT", "tokenizer/tokenizer.json",
         "qwen3.5-tokenizer.json"},
        // VAE от FLUX.2 (так у апстрима; Comfy-Org-репак FLUX.2 Klein).
        // flux-художники из каталога убраны (30.11: не наш фокус) — файл
        // качается только как слот moss.
        {"vae", "Comfy-Org/Flux-2-Klein-4B", "split_files/vae/flux2-vae.safetensors",
         "flux2-ae.safetensors"}}},
  };
  return k;
}

// Одна запись файла: false — запись бита (пропускается, diag). even_bad_id —
// наружу id, который распознался (по нему встроенная запись всё равно
// Грамматика слота записи — одна для файла каталога (parse_entry) и для
// скаута: слот из таблицы kSlots; репо «org/name» без пробелов (URL HF
// строится конкатенацией); file без пробелов; dest — голое безопасное имя
// файла. why — человеческая причина, для diag и отказа скаута.
bool valid_slot_source(const SlotSource& s, std::string& why) {
  if (!image::slot_spec_of(s.slot)) {
    why = "неизвестный слот «" + s.slot + "» (нет в таблице kSlots)";
    return false;
  }
  auto bad_repo = [](const std::string& r) {
    return r.empty() || r.find('/') == std::string::npos ||
           r.find(' ') != std::string::npos;
  };
  if (bad_repo(s.repo) || s.file.empty() || s.file.find(' ') != std::string::npos ||
      s.dest.empty() || s.dest.find('/') != std::string::npos ||
      !lh::safe_local_filename(s.dest)) {
    why = "слот «" + s.slot + "» — ждём repo org/name, file и голый dest";
    return false;
  }
  return true;
}

// убирается: намерение «перекрыть» ценнее старины).
bool parse_entry(const nlohmann::json& j, const std::string& path, Entry& e,
                 std::string& even_bad_id) {
  try {
    if (!j.is_object()) return false;
    e.id = j.value("id", "");
    if (!image::id_ok(e.id)) {
      complain_once(path + ":id:" + e.id,
                    path + ": плохой id «" + e.id + "» — запись пропущена");
      return false;
    }
    even_bad_id = e.id;
    e.note = j.value("note", e.id);
    if (!j.contains("slots") || !j["slots"].is_array() || j["slots"].empty()) {
      complain_once(path + ":slots:" + e.id,
                    path + ": «" + e.id + "»: нет slots[] — запись пропущена");
      return false;
    }
    for (const auto& s : j["slots"]) {
      if (!s.is_object()) {
        complain_once(path + ":slot:" + e.id,
                      path + ": «" + e.id + "»: мусорный элемент slots[]");
        return false;
      }
      SlotSource src;
      src.slot = s.value("slot", "");
      src.repo = s.value("repo", "");
      src.file = s.value("file", "");
      src.dest = s.value("dest", "");
      // Грамматика одна с скаутом (valid_slot_source); ключ жалобы — с
      // именем слота, второй битый слот записи виден в журнале.
      std::string why;
      if (!valid_slot_source(src, why)) {
        complain_once(path + ":slot:" + e.id + ":" + src.slot,
                      path + ": «" + e.id + "»: " + why + " — запись пропущена");
        return false;
      }
      e.slots.push_back(std::move(src));
    }
    return !e.slots.empty();
  } catch (const nlohmann::json::exception& ex) {
    complain_once(path + ":entry", path + ": запись модели: " + ex.what());
    return false;
  }
}

} // namespace

std::vector<Entry> all(const std::string& models_dir) {
  std::vector<Entry> out;
  std::set<std::string> file_ids; // id файла, включая биты записи — перекрытие
  const std::string path = (fs::path(models_dir) / "image-catalog.json").string();
  std::string raw = read_small_file(path);
  if (!raw.empty()) {
    try {
      nlohmann::json j = nlohmann::json::parse(raw);
      if (j.is_object() && j.contains("artists") && j["artists"].is_array()) {
        for (const auto& a : j["artists"]) {
          Entry e;
          std::string seen_id;
          if (parse_entry(a, path, e, seen_id)) {
            out.push_back(std::move(e));
            file_ids.insert(out.back().id);
          } else if (!seen_id.empty()) {
            file_ids.insert(seen_id);
          }
        }
      } else {
        complain_once(path + ":shape",
                      path + ": ожидается {\"artists\": [...]} — файл мимо, работает встроенная таблица");
      }
    } catch (const nlohmann::json::exception& ex) {
      complain_once(path + ":parse", path + ": " + ex.what() + " — файл мимо, работает встроенная таблица");
    }
  }
  // Встроенные записи, НЕ перекрытые файлом (по id, включая битовую запись
  // с тем же id — «заменить» значит заменить).
  for (const auto& b : builtin())
    if (!file_ids.count(b.id)) out.push_back(b);
  return out;
}

bool find(const std::string& models_dir, const std::string& id, Entry& out) {
  for (const auto& e : all(models_dir))
    if (id == e.id) {
      out = e;
      return true;
    }
  return false;
}

bool recipe_from_engine(const std::string& engine_dir, const Entry& e,
                        std::string& body, std::string& err) {
  if (engine_dir.empty()) {
    err = "движок sd-server не найден — рецептам взяться неоткуда "
          "(установите движок: lhctl engine install sd)";
    return false;
  }
  const std::string src_id = e.recipe_src.empty() ? e.id : e.recipe_src;
  body = read_small_file(
      (fs::path(engine_dir) / "recipes" / (src_id + ".json")).string());
  if (body.empty()) {
    err = "в наборе движка нет рецепта «" + src_id + "» (" + engine_dir +
          "/recipes/) — обновите движок: lhctl engine install sd";
    return false;
  }
  if (src_id != e.id) {
    // Апстримный рецепт под другим id (qwen-image → qwen-image-2512):
    // переписываем поле id, иначе ребёнок ключал файл не тем именем и
    // рантайм-смена не находила рецепт.
    try {
      nlohmann::json j = nlohmann::json::parse(body);
      if (!j.is_object() || !j.contains("id") || !j["id"].is_string()) {
        err = "рецепт «" + src_id + "» без строкового поля id";
        return false;
      }
      j["id"] = e.id;
      body = j.dump(2);
    } catch (const nlohmann::json::exception& ex) {
      err = "рецепт «" + src_id + "» не разобрался: " + ex.what();
      return false;
    }
  }
  return true;
}

// --- Скаут раскладок ---------------------------------------------------------

namespace {

// «Qwen 3.5 9B» из лейбла рецепта: склейка токенов без дефиса — только
// когда следующий токен чистый номер версии («Qwen»+«3» → «Qwen3»);
// всё остальное — через дефис, как в реальных именах HF-репо
// («3.5»+«9B» → «3.5-9B», «VL»+«4B» → «VL-4B»).
std::string squeeze_label(const std::string& label) {
  std::vector<std::string> toks;
  std::string cur;
  for (char c : label) {
    if (c == ' ') { if (!cur.empty()) { toks.push_back(cur); cur.clear(); } }
    else cur += c;
  }
  if (!cur.empty()) toks.push_back(cur);
  auto pure_version = [](const std::string& t) {
    if (t.empty()) return false;
    for (char c : t)
      if (!isdigit((unsigned char)c) && c != '.') return false;
    return true;
  };
  std::string out;
  for (size_t i = 0; i < toks.size(); ++i) {
    if (i) {
      char prev = toks[i - 1].back();
      // Склейка — только с чистым номером версии («Qwen»+«3» → «Qwen3»);
      // «VL»+«4B» и «3.5»+«9B» — через дефис (реальные имена HF-репо).
      bool glue = isalpha((unsigned char)prev) && pure_version(toks[i]);
      out += glue ? "" : "-";
    }
    out += toks[i];
  }
  return out;
}

// «MOSS-Image-SFT-GGUF» → семейство «MOSS-Image-SFT»; id рецепта —
// нормализация в алфавит [a-z0-9-] (FLUX.2-klein-4B → flux2-klein-4b).
std::string family_of(const std::string& repo) {
  std::string name = repo;
  size_t slash = name.rfind('/');
  if (slash != std::string::npos) name = name.substr(slash + 1);
  const std::string suf = "-GGUF";
  if (name.size() > suf.size()) {
    std::string tail = name.substr(name.size() - suf.size());
    for (char& c : tail) c = (char)toupper((unsigned char)c);
    if (tail == suf) name = name.substr(0, name.size() - suf.size());
  }
  return name;
}

std::string recipe_id_of(const std::string& family) {
  std::string out;
  for (char c : family) {
    if (isalnum((unsigned char)c)) out += (char)tolower((unsigned char)c);
    else if (c == '-' || c == '_') {
      if (!out.empty() && out.back() != '-') out += '-';
    }
    // Точка выпадает без дефиса: версии «2.1»/«FLUX.2» в id рецепта
    // апстрима слипшиеся («qwen-image-21», «flux2-klein-4b»).
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  return out;
}

bool ends_with_ic(const std::string& s, const std::string& suf) {
  if (s.size() < suf.size()) return false;
  for (size_t i = 0; i < suf.size(); ++i)
    if (tolower((unsigned char)s[s.size() - suf.size() + i]) !=
        tolower((unsigned char)suf[i]))
      return false;
  return true;
}

bool starts_with_ic(const std::string& s, const std::string& pre) {
  if (s.size() < pre.size()) return false;
  for (size_t i = 0; i < pre.size(); ++i)
    if (tolower((unsigned char)s[i]) != tolower((unsigned char)pre[i])) return false;
  return true;
}

// GGUF-файлы дерева с путём/размером; mmproj и tokenizer-файлы мимо.
struct TreeFile { std::string path; uint64_t size; };
std::vector<TreeFile> ggufs_of(const nlohmann::json& tree) {
  std::vector<TreeFile> out;
  if (!tree.is_array()) return out;
  for (const auto& f : tree) {
    if (!f.is_object() || f.value("type", "") != "file") continue;
    std::string p = f.value("path", "");
    if (p.size() <= 5 || !ends_with_ic(p, ".gguf")) continue;
    std::string base = p.substr(p.find_last_of('/') + 1);
    if (starts_with_ic(base, "mmproj")) continue;
    out.push_back({p, f.value("size", (uint64_t)0)});
  }
  return out;
}

// Классификация кванта по имени файла (llama.cpp-зоопарк: Q2_K..Q8_0,
// Q4_0/Q4_1/Q5_0/Q5_1, IQ*_*, UD-динамики unsloth, F16/BF16/F32).
// Конвенции HF (единого стандарта нет): суффикс «-<QUANT>.gguf»; шард —
// «-NNNNN-of-NNNNN.gguf», части лежат в подкаталоге с именем кванта
// («BF16/Model-BF16-00001-of-00017.gguf»); регистр плавает.
struct QuantClass {
  bool sharded = false; // часть многотомника — слот не один файл, скаут мимо
  bool fp = false;      // F16/BF16/F32 — полный вес, не квант
  int rank = 12;        // лестница предпочтения (меньше — лучше)
};

int quant_rank(const std::string& q) {
  // XL-варианты — динамики unsloth (часто под «UD-»), ранжируются рядом
  // с базовым квантом: без них UD-Q4_K_XL оказывался ниже Q3_K_S
  // (аудит 30.11, С3).
  static const std::pair<const char*, int> kLadder[] = {
      {"Q8_0", 0}, {"Q8_K_XL", 0}, {"Q6_K", 1}, {"Q6_K_XL", 1},
      {"Q5_K_M", 2}, {"Q5_K_XL", 2}, {"Q5_K_S", 3}, {"Q5_0", 4},
      {"Q5_1", 4}, {"Q4_K_M", 5}, {"Q4_K_XL", 5}, {"Q4_K_S", 6},
      {"Q4_0", 7}, {"Q4_1", 7}, {"IQ4_XS", 8}, {"IQ4_NL", 8},
      {"Q3_K_L", 9}, {"Q3_K_M", 9}, {"Q3_K_XL", 9}, {"Q3_K_S", 10},
      {"IQ3_XS", 11}, {"IQ3_M", 11}, {"Q2_K", 14}, {"Q2_K_XL", 14},
      {"IQ2_M", 15}, {"IQ2_S", 15}, {"IQ1_S", 18}, {"TQ1_0", 19}, {"TQ2_0", 19},
  };
  for (const auto& [name, r] : kLadder)
    if (strcasecmp(q.c_str(), name) == 0) return r;
  return 12; // незнакомый «квант» — середина лестницы
}

QuantClass classify_gguf(const std::string& path) {
  QuantClass qc;
  std::string base = path.substr(path.find_last_of('/') + 1);
  // Шард: «-NNNNN-of-NNNNN.gguf».
  {
    // ищем "-of-" и проверяем цифр по обе стороны
    size_t of = base.rfind("-of-");
    if (of != std::string::npos) {
      auto digits = [&](size_t from, size_t to) {
        if (from >= to) return false;
        for (size_t i = from; i < to; ++i)
          if (!isdigit((unsigned char)base[i])) return false;
        return true;
      };
      size_t a = of;
      while (a > 0 && isdigit((unsigned char)base[a - 1])) --a;
      size_t b = of + 4;
      size_t e = b;
      while (e < base.size() && isdigit((unsigned char)base[e])) ++e;
      if (digits(a, of) && digits(b, e)) qc.sharded = true;
    }
  }
  // Суффикс кванта: токен stem после последнего дефиса.
  std::string stem = base.substr(0, base.size() - 5); // без «.gguf»
  std::string q = stem.substr(stem.find_last_of('-') + 1);
  if (starts_with_ic(q, "UD") && q.size() > 2 && q[2] == '-')
    q = q.substr(3); // UD-динамики unsloth ранжируются по базовому имени
  if (strcasecmp(q.c_str(), "F16") == 0 || strcasecmp(q.c_str(), "BF16") == 0 ||
      strcasecmp(q.c_str(), "F32") == 0) {
    qc.fp = true;
    qc.rank = strcasecmp(q.c_str(), "F16") == 0 ? 80
              : (strcasecmp(q.c_str(), "BF16") == 0 ? 81 : 82);
  } else {
    qc.rank = quant_rank(q);
    // Имя файла без кванта? Возможно, он в подкаталоге-кванте
    // («BF16/Model-BF16-…» — суффикс съел шард-хвост; «Q4_K_M/Model.gguf»).
    if (qc.rank == 12 && !qc.sharded) {
      size_t slash = path.find_last_of('/');
      if (slash != std::string::npos) {
        size_t dslash = path.find_last_of('/', slash - 1);
        std::string dir = path.substr(dslash + 1, slash - dslash - 1);
        int dr = quant_rank(dir);
        if (dr != 12 || strcasecmp(dir.c_str(), "F16") == 0 ||
            strcasecmp(dir.c_str(), "BF16") == 0 || strcasecmp(dir.c_str(), "F32") == 0)
          qc.rank = dr == 12 ? 80 : dr;
      }
    }
  }
  return qc;
}

// Квант-токен имени файла: «MOSS-Image-SFT-UD-Q4_K_XL.gguf» → «Q4_K_XL».
std::string quant_suffix_of(const std::string& path) {
  std::string base = path.substr(path.find_last_of('/') + 1);
  std::string stem = base.substr(0, base.size() - 5); // без «.gguf»
  std::string q = stem.substr(stem.find_last_of('-') + 1);
  if (strncasecmp(q.c_str(), "UD-", 3) == 0) q = q.substr(3);
  return q;
}

// Выбор файла по лестнице: сначала точное совпадение с предпочитаемым
// квантом, затем минимум rank, при равенстве — больший размер.
const TreeFile* pick_by_quant(const std::vector<TreeFile>& cands,
                              const std::string& preferred) {
  const TreeFile* best = nullptr;
  QuantClass best_qc;
  for (const auto& f : cands) {
    QuantClass qc = classify_gguf(f.path);
    if (qc.sharded) continue; // многотомник слотом не собирается
    bool better;
    if (!best) better = true;
    else {
      bool cur_pref = strcasecmp(quant_suffix_of(f.path).c_str(), preferred.c_str()) == 0;
      bool best_pref = strcasecmp(quant_suffix_of(best->path).c_str(), preferred.c_str()) == 0;
      if (cur_pref != best_pref) better = cur_pref;
      else if (qc.rank != best_qc.rank) better = qc.rank < best_qc.rank;
      else better = f.size > best->size;
    }
    if (better) { best = &f; best_qc = qc; }
  }
  return best;
}

const nlohmann::json* find_file(const nlohmann::json& tree, const std::string& path) {
  if (!tree.is_array()) return nullptr;
  for (const auto& f : tree)
    if (f.is_object() && f.value("type", "") == "file" && f.value("path", "") == path)
      return &f;
  return nullptr;
}

// LFS oid элемента дерева (SHA256 кандидата); пусто — файла нет в LFS.
std::string oid_of(const nlohmann::json& tree, const std::string& path) {
  const nlohmann::json* f = find_file(tree, path);
  if (!f || !f->contains("lfs") || !(*f)["lfs"].is_object()) return "";
  std::string oid = (*f)["lfs"].value("oid", "");
  if (oid.rfind("sha256:", 0) == 0) oid = oid.substr(7);
  return oid.size() == 64 ? oid : "";
}

// Размер файла из дерева (для отбора до хеширования); 0 — файла нет.
uint64_t size_of(const nlohmann::json& tree, const std::string& path) {
  const nlohmann::json* f = find_file(tree, path);
  return f ? f->value("size", (uint64_t)0) : 0;
}


// Первый .safetensors под каталогом prefix (vae/ и split_files/vae/).
std::string safetensors_under(const nlohmann::json& tree, const std::string& prefix) {
  std::string best;
  for (const auto& f : tree) {
    if (!f.is_object() || f.value("type", "") != "file") continue;
    std::string p = f.value("path", "");
    if (p.rfind(prefix, 0) != 0 || !ends_with_ic(p, ".safetensors")) continue;
    if (best.empty()) best = p;
  }
  return best;
}

} // namespace

std::string scout_id_for(const std::string& repo) {
  return recipe_id_of(family_of(repo));
}

// (а) источник repo+file уже слот чьей-то записи каталога → её dest.
std::string dest_by_source(const std::string& models_dir, const std::string& slot_id,
                           const std::string& repo, const std::string& file) {
  for (const auto& e : all(models_dir))
    for (const auto& s : e.slots)
      if (s.slot == slot_id && s.repo == repo && s.file == file) return s.dest;
  return "";
}

// (б) файл в категории с тем же SHA256, что у кандидата (LFS oid дерева).
// Отбор ДО хеширования: дерево несёт размер кандидата — на диске читаются
// только файлы того же размера (иначе каждый скаут-пулл с проектором
// хешировал все гигабайтные энкодеры категории, аудит 30.11 С2). Потолок —
// тот же, что в перепроверке pull: крупнее 2 ГиБ не хешируем — скауту
// остаётся имя без дедупа.
std::string dest_by_sha(const std::string& models_dir, const std::string& category,
                        const std::string& oid, uint64_t size) {
  if (oid.empty() || size == 0 || size > (2ull << 30)) return "";
  std::string sha = oid;
  if (sha.rfind("sha256:", 0) == 0) sha = sha.substr(7);
  if (sha.size() != 64) return "";
  std::error_code ec;
  fs::path dir = fs::path(models_dir) / category;
  if (!fs::is_directory(dir, ec)) return "";
  for (auto it = fs::directory_iterator(dir, ec); it != fs::directory_iterator();
       it.increment(ec)) {
    if (ec || !it->is_regular_file(ec)) continue;
    std::string p = it->path().string();
    if (lh::file_size(p) != size) continue; // чужой размер даже не читаем
    if (lh::dl::sha256_file(p) == sha) {
      logf("image catalog: скаут переиспользует %s — SHA256 совпал с кандидатом",
            p.c_str());
      return it->path().filename().string();
    }
  }
  return "";
}

bool scout_of(const std::string& repo, const nlohmann::json& tree,
              const std::string& engine_dir, const std::string& models_dir,
              const TreeFetcher& fetch_tree, Entry& out, std::string& err) {
  const std::string family = family_of(repo);
  Entry e;
  e.id = recipe_id_of(family);
  e.note = "Скаут: " + repo;
  std::string body;
  if (!recipe_from_engine(engine_dir, e, body, err)) {
    err = "семейство «" + family + "» не распознано в наборе движка (" + err +
          ") — скаут работает только для арок, которые умеет сам движок; "
          "добавьте запись в image-catalog.json вручную";
    return false;
  }
  nlohmann::json recipe;
  try {
    recipe = nlohmann::json::parse(body);
  } catch (const nlohmann::json::exception& ex) {
    err = std::string("рецепт не разобрался: ") + ex.what();
    return false;
  }

  // Диффузия: GGUF из входного репо, приоритет кванта Q8_0, иначе крупнейший.
  std::vector<TreeFile> ggufs = ggufs_of(tree);
  if (ggufs.empty()) {
    err = "в " + repo + " нет GGUF-файлов диффузии";
    return false;
  }
  // Шард-репо (только многотомники «-NNNNN-of-NNNNN.gguf») — честный отказ:
  // слот привязки — один файл, многотомник не собирается.
  {
    bool any_single = false;
    for (const auto& f : ggufs)
      if (!classify_gguf(f.path).sharded) any_single = true;
    if (!any_single) {
      err = "в " + repo + " только многотомные кванты — слот собирается из "
            "одного файла, скаут такие репо не поддерживает";
      return false;
    }
  }
  // Лестница квантов: Q8_0 предпочтителен, BF16/F16 (38 ГиБ у 20B!) —
  // только когда квантов нет вовсе.
  const TreeFile* diff = pick_by_quant(ggufs, "Q8_0");
  std::string diff_base = dest_by_source(models_dir, "diffusion_model", repo, diff->path);
  if (diff_base.empty())
    diff_base = diff->path.substr(diff->path.find_last_of('/') + 1);
  e.slots.push_back({"diffusion_model", repo, diff->path, diff_base});

  // Официальный репо (model_url) — источник tokenizer и VAE.
  std::string official;
  if (recipe.contains("model_url") && recipe["model_url"].is_string()) {
    official = recipe["model_url"].get<std::string>();
    const std::string hf = "https://huggingface.co/";
    if (official.rfind(hf, 0) == 0) official = official.substr(hf.size());
    while (!official.empty() && official.back() == '/') official.pop_back();
  }
  nlohmann::json official_tree;
  // Свой err: отказ официального репо — не отказ раскладки (VAE уйдёт в
  // Comfy-фолбэк, tokenizer — честный отказ своей ветки); затирать err
  // скаута чужим текстом — обман при отладке (аудит 30.11, М3).
  std::string e_off;
  bool official_ok = !official.empty() && official != repo &&
                     fetch_tree(official, official_tree, e_off);

  // Лейблы рецепта: slot id → label.
  std::map<std::string, std::string> labels;
  if (recipe.contains("slots") && recipe["slots"].is_array())
    for (const auto& s : recipe["slots"])
      if (s.is_object() && s.contains("id") && s["id"].is_string() &&
          s.contains("label") && s["label"].is_string())
        labels[s["id"].get<std::string>()] = s["label"].get<std::string>();

  // Репо энкодера (для проектора) — заполняется в ветке llm.
  nlohmann::json enc_tree;
  bool enc_ok = false;

  for (const auto& s : recipe["slots"]) {
    const std::string sid = s.value("id", "");
    const bool required = s.contains("required") && s["required"].is_boolean() &&
                          s["required"].get<bool>();
    if (sid == "diffusion_model" || sid == "tae") continue; // диффузия собрана, tae не качаем
    if (sid == "llm") {
      // Энкодер: unsloth/<лейбл без «Text Encoder»>-GGUF (+ вариант -Instruct),
      // квант Q4_K_M (иначе первый GGUF без mmproj).
      std::string X = labels.count(sid) ? labels[sid] : "";
      const std::string te = " Text Encoder";
      if (ends_with_ic(X, te)) X = X.substr(0, X.size() - te.size());
      X = squeeze_label(X);
      if (X.empty()) {
        if (required) { err = "у рецепта нет лейбла энкодера — не знаю, где искать"; return false; }
        continue;
      }
      bool got = false;
      for (const std::string& variant : {X, X + "-Instruct"}) {
        std::string r = "unsloth/" + variant + "-GGUF";
        nlohmann::json t;
        std::string e2;
        if (!fetch_tree(r, t, e2)) continue;
        std::vector<TreeFile> cands = ggufs_of(t);
        if (cands.empty()) continue;
        const TreeFile* pick = pick_by_quant(cands, "Q4_K_M");
        if (!pick) continue; // одни шарды в репо энкодера
        enc_tree = t;
        enc_ok = true;
        std::string base = dest_by_source(models_dir, "llm", r, pick->path);
        if (base.empty())
          base = pick->path.substr(pick->path.find_last_of('/') + 1);
        e.slots.push_back({"llm", r, pick->path, base});
        got = true;
        break;
      }
      if (!got) {
        if (required) {
          err = "GGUF-энкодер «" + X + "» не нашёлся у unsloth (варианты -GGUF и "
                "-Instruct-GGUF) — добавьте запись в image-catalog.json вручную";
          return false;
        }
        continue;
      }
      continue;
    }
    if (sid == "llm_vision") {
      // Проектор: mmproj* из репо энкодера (предпочтительно BF16).
      if (!enc_ok) {
        if (required) { err = "проектор: энкодер не найден — mmproj взять неоткуда"; return false; }
        continue;
      }
      std::string pick;
      for (const auto& f : enc_tree) {
        if (!f.is_object() || f.value("type", "") != "file") continue;
        std::string p = f.value("path", "");
        std::string base = p.substr(p.find_last_of('/') + 1);
        if (!starts_with_ic(base, "mmproj")) continue;
        if (pick.empty() || ends_with_ic(base, "-BF16.gguf")) pick = p;
      }
      if (pick.empty()) {
        if (required) { err = "в репо энкодера нет mmproj*"; return false; }
        continue;
      }
      std::string enc_repo;
      for (const auto& sl : e.slots)
        if (sl.slot == "llm") enc_repo = sl.repo;
      std::string dest = dest_by_source(models_dir, "llm_vision", enc_repo, pick);
      if (dest.empty())
        dest = dest_by_sha(models_dir, "text_encoders", oid_of(enc_tree, pick),
                           size_of(enc_tree, pick));
      if (dest.empty()) dest = e.id + "-mmproj.gguf";
      e.slots.push_back({"llm_vision", enc_repo, pick, dest});
      continue;
    }
    if (sid == "tokenizer") {
      // Официальный репо: tokenizer.json в любом каталоге.
      std::string pick;
      if (official_ok && official_tree.is_array()) {
        for (const auto& f : official_tree) {
          if (!f.is_object() || f.value("type", "") != "file") continue;
          std::string p = f.value("path", "");
          std::string base = p.substr(p.find_last_of('/') + 1);
          if (base == "tokenizer.json") { pick = p; break; }
        }
      }
      if (pick.empty()) {
        if (required) {
          err = "tokenizer.json не нашёлся в официальном репо «" +
                (official.empty() ? "?" : official) + "» — добавьте запись вручную";
          return false;
        }
        continue;
      }
      std::string dest = dest_by_source(models_dir, "tokenizer", official, pick);
      if (dest.empty())
        dest = dest_by_sha(models_dir, "tokenizers", oid_of(official_tree, pick),
                           size_of(official_tree, pick));
      if (dest.empty()) dest = e.id + "-tokenizer.json";
      e.slots.push_back({"tokenizer", official, pick, dest});
      continue;
    }
    if (sid == "vae") {
      // Официальный репо: vae/*.safetensors; фолбэк —
      // Comfy-Org/<варианты семейства> split_files/vae/*.safetensors.
      std::string src_repo, pick;
      nlohmann::json vae_tree;
      if (official_ok && official_tree.is_array()) {
        pick = safetensors_under(official_tree, "vae/");
        if (!pick.empty()) { src_repo = official; vae_tree = official_tree; }
      }
      if (pick.empty()) {
        // Варианты имени Comfy-репака: как в семействе, нижний регистр,
        // нижний с подчёркиваниями (Comfy-Org/z_image_turbo). Явный порядок
        // (точное имя первым) — std::set перебирал алфавитно и лишь
        // случайно совпадал с намерением; каждый промах — запрос к HF
        // (лимит 429 мы уже ловили). Дедуп вручную: семейство уже бывает
        // нижним регистром и без дефисов (аудит 30.11, С4).
        std::string low = family;
        for (char& c : low) c = (char)tolower((unsigned char)c);
        std::string low_us = low;
        for (char& c : low_us)
          if (c == '-') c = '_';
        std::vector<std::string> cands;
        for (const std::string& v :
             {std::string("Comfy-Org/") + family, "Comfy-Org/" + low,
              "Comfy-Org/" + low_us})
          if (std::find(cands.begin(), cands.end(), v) == cands.end())
            cands.push_back(v);
        for (const std::string& cand : cands) {
          nlohmann::json t;
          std::string e2;
          if (!fetch_tree(cand, t, e2)) continue;
          pick = safetensors_under(t, "split_files/vae/");
          if (pick.empty()) pick = safetensors_under(t, "vae/");
          if (!pick.empty()) { src_repo = cand; vae_tree = t; break; }
        }
      }
      if (pick.empty()) {
        err = "VAE не нашёлся ни в официальном репо «" +
              (official.empty() ? "?" : official) + "», ни в Comfy-Org/<семейство> — "
              "добавьте запись в image-catalog.json вручную";
        return false;
      }
      std::string dest = dest_by_source(models_dir, "vae", src_repo, pick);
      if (dest.empty())
        dest = dest_by_sha(models_dir, "vae", oid_of(vae_tree, pick),
                           size_of(vae_tree, pick));
      if (dest.empty()) dest = e.id + "-vae.safetensors";
      e.slots.push_back({"vae", src_repo, pick, dest});
      continue;
    }
    if (required) {
      err = "слот «" + sid + "» скауту незнаком — добавьте запись вручную";
      return false;
    }
  }
  // Грамматика записи одна с файлом каталога: скаут обязан собрать запись,
  // которая читается обратно через parse_entry. Прежде невалидный слот
  // (пробел в имени файла HF и т.п.) записывался в image-catalog.json, а
  // при чтении молча выпадал с diag — пулл «успешен», модель в каталоге не
  // видна, повторный пулл снова гонит скаута в сеть (ревизия аудита 30.11).
  for (const auto& s : e.slots) {
    std::string why;
    if (!valid_slot_source(s, why)) {
      err = "скаут собрал запись, но слот «" + s.slot +
            "» не проходит грамматику записи (" + why +
            ") — добавьте запись в image-catalog.json вручную";
      return false;
    }
  }
  out = std::move(e);
  return true;
}

bool catalog_upsert(const std::string& models_dir, const Entry& e, std::string& err) {
  static std::mutex g_cat_mtx; // писатель каталога один (как g_bind_mtx);
                               // читатели (all/find) без замка — полагаются
                               // на атомарный rename
  std::lock_guard l(g_cat_mtx);
  if (!image::id_ok(e.id)) {
    err = "плохой id художника «" + e.id + "»";
    return false;
  }
  const std::string path = (fs::path(models_dir) / "image-catalog.json").string();
  // На свежей установке models/ ещё не существует (скаут пишет каталог ДО
  // первого скачивания) — mkdir обязателен.
  lh::ensure_dir(models_dir);
  nlohmann::json j = nlohmann::json::object();
  std::string raw = read_small_file(path);
  if (!raw.empty()) {
    try {
      j = nlohmann::json::parse(raw);
    } catch (const nlohmann::json::exception& ex) {
      err = std::string("image-catalog.json битый, вслепую не перезаписываю: ") + ex.what();
      return false;
    }
    if (!j.is_object()) {
      err = "image-catalog.json: ожидается объект {\"artists\": [...]}";
      return false;
    }
  }
  if (!j.contains("artists") || !j["artists"].is_array()) j["artists"] = nlohmann::json::array();
  nlohmann::json rec = {{"id", e.id}, {"note", e.note}};
  if (!e.recipe_src.empty()) rec["recipe_src"] = e.recipe_src;
  nlohmann::json slots = nlohmann::json::array();
  for (const auto& s : e.slots)
    slots.push_back({{"slot", s.slot}, {"repo", s.repo}, {"file", s.file}, {"dest", s.dest}});
  rec["slots"] = std::move(slots);
  bool replaced = false;
  for (auto& a : j["artists"])
    if (a.is_object() && a.value("id", "") == e.id) {
      // Чужие ключи существующей записи сохраняются, слоты заменяются.
      nlohmann::json extra = nlohmann::json::object();
      for (auto it = a.begin(); it != a.end(); ++it)
        if (it.key() != "id" && it.key() != "note" && it.key() != "recipe_src" &&
            it.key() != "slots")
          extra[it.key()] = it.value();
      a = rec;
      for (auto it = extra.begin(); it != extra.end(); ++it) a[it.key()] = it.value();
      replaced = true;
      break;
    }
  if (!replaced) j["artists"].push_back(rec);
  const std::string tmp = path + ".tmp." + lh::random_hex(6);
  std::error_code ec;
  bool ok = lh::write_small_file(tmp, j.dump(2)) && (fs::rename(tmp, path, ec), !ec);
  if (!ok) {
    err = "запись " + path + " не удалась" + (ec ? ": " + ec.message() : "");
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

} // namespace lh::image_catalog
