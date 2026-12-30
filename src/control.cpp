#include "control.h"
#include "i18n.h"
#include "webui.h"

#include "bench.h"
#include "catalog.h"
#include "catalog_alias.h"
#include "config.h"
#include "download.h"
#include "engine.h"
#include "engine_sd.h"
#include "family.h"
#include "family_runtime.h"
#include "fit.h"
#include "gguf.h"
#include "hw.h"
#include "image.h"
#include "image_catalog.h"
#include "metrics.h"
#include "modelreg.h"
#include "modelfacts.h"
#include "pull.h"
#include "quit.h"
#include "supervisor.h"
#include "tokens.h"
#include "util.h"

#include <future>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <set>
#include <strings.h>
#include <thread>

using lh::i18n::tr;

namespace lh::control {

namespace {

void json(httplib::Response& res, const nlohmann::json& j, int status = 200) {
  res.status = status;
  res.set_content(j.dump(2), "application/json");
}

void err(httplib::Response& res, int status, const std::string& msg) {
  // Тот же стабильный конверт, что у OpenAI-прокси: {"error":{message,type,code}}.
  const char* type = status == 401 ? "authentication_error"
                   : status < 500 ? "invalid_request_error"
                                  : "api_error";
  json(res, {{"error", {{"message", msg}, {"type", type}, {"code", status}}}}, status);
}

// Строковое поле тела: чужой тип — не повод для 500 nlohmann-исключением,
// это ошибка клиента (helper + non_string ниже ловят её до value()).
std::string sfield(const nlohmann::json& b, const char* k) {
  if (!b.is_object()) return {};
  auto it = b.find(k);
  if (it == b.end() || !it->is_string()) return {};
  return it->get<std::string>();
}

// true — поле есть, но не строка (и не null): ответ 400 уже записан.
bool non_string(const nlohmann::json& b, const char* k, httplib::Response& res) {
  if (!b.is_object()) return false;
  auto it = b.find(k);
  if (it == b.end() || it->is_string() || it->is_null()) return false;
  err(res, 400, std::string("\"") + k + "\" должен быть строкой");
  return true;
}

// Обёртка: проверка токена + перехват исключений на каждом маршруте.
// Control API всегда за токеном; токен не создался — fail-closed (503),
// а не «пускаем всех».
httplib::Server::Handler auth_wrap(httplib::Server::Handler h) {
  return [h = std::move(h)](const httplib::Request& req, httplib::Response& res) {
    switch (config::check_bearer(req.get_header_value("Authorization"))) {
      case config::BearerVerdict::Ok:
        break;
      case config::BearerVerdict::Wrong:
        err(res, 401, tr("нужен Bearer-токен"));
        return;
      case config::BearerVerdict::NoToken:
        err(res, 503, "Bearer-токен не создался — API закрыт (подробности в журнале)");
        return;
    }
    try {
      h(req, res);
    } catch (const std::exception& e) {
      // e.what() — в журнал (для админа путь к истине), клиенту — общая фраза:
      // text исключений nlohmann/fs содержит фрагменты путей и разбора.
      lh::logf("control: %s %s — внутренняя ошибка: %s", req.method.c_str(),
               req.target.c_str(), e.what());
      err(res, 500, tr("внутренняя ошибка — подробности в журнале демона"));
    }
  };
}

// Тело запроса → JSON: пустое тело читается как «{}»; strict — не-JSON даёт
// 400 и nullptr (вызывающий выходит), иначе — пустой объект. Раньше этот
// бойлерплейт был отрукописан 14 раз с расхождениями: часть эндпоинтов
// отвечала 400 на пустое тело, часть молча терпела.
nlohmann::json body_json(const httplib::Request& req, httplib::Response& res,
                         bool strict) {
  nlohmann::json body;
  try {
    body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
  } catch (...) {
    if (strict) {
      err(res, 400, tr("тело запроса — не JSON"));
      return nlohmann::json();
    }
    body = nlohmann::json::object();
  }
  return body;
}

// Резолв «path» или «name» из тела запроса в путь модели (как в /v0/load).
// При сбое ответ уже записан (400/404) — вызывающему достаточно выйти.
std::string resolve_model_arg(const nlohmann::json& body, httplib::Response& res) {
  std::string path = sfield(body, "path");
  if (path.empty() && body.contains("name")) {
    std::string want = sfield(body, "name");
    // Явный префикс descriptor-семьи (b-...) — однозначно семья.
    for (auto& fd : family::all())
      if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0) {
        std::string p = family_rt::resolve_model(fd, want);
        if (!p.empty()) return p;
      }
    auto list = modelreg::scan(config::models_dir_resolved(config::current()));
    const modelreg::Model* tail = nullptr;
    for (auto& m : list) {
      std::string file = m.path;
      size_t slash = file.find_last_of("/\\");
      if (slash != std::string::npos) file = file.substr(slash + 1);
      size_t dot = file.find_last_of('.');
      if (dot != std::string::npos) file = file.substr(0, dot);
      std::string stem = modelreg::registry_stem(m.path);
      bool hit = m.name == want || strcasecmp(file.c_str(), want.c_str()) == 0 ||
                 strcasecmp(stem.c_str(), want.c_str()) == 0;
      if (!hit) continue;
      // Имя части 2..N — всё равно эта модель; грузить надо первую часть.
      if (modelreg::is_shard_continuation(m.path)) {
        if (!tail) tail = &m;
        continue;
      }
      path = m.path;
      break;
    }
    if (path.empty() && tail) {
      std::string base = modelreg::shard_base(tail->path);
      for (auto& m : list) {
        int i = 0, c = 1;
        modelreg::shard_info(m.path, i, c);
        if (i == 1 && c > 1 && modelreg::shard_base(m.path) == base) {
          path = m.path;
          break;
        }
      }
      if (path.empty()) path = tail->path;
    }
    // Не нашлось в реестре — descriptor-семьи по голому стему (llama-карта
    // старше: коллизия стемов разрешается в её пользу).
    if (path.empty())
      for (auto& fd : family::all()) {
        if (fd.impl != family::Impl::Descriptor) continue;
        std::string p = family_rt::resolve_model(fd, want);
        if (!p.empty()) return p;
      }
    if (path.empty()) {
      err(res, 404, tr("модель «") + want + tr("» не найдена в реестре"));
      return {};
    }
  }
  if (path.empty()) err(res, 400, tr("укажите \"path\" или \"name\""));
  // Явный путь части 2..N — всё равно эта модель: движку нужна первая часть.
  if (modelreg::is_shard_continuation(path)) {
    std::string base = modelreg::shard_base(path);
    for (auto& m : modelreg::scan(config::models_dir_resolved(config::current()))) {
      int i = 0, c = 1;
      modelreg::shard_info(m.path, i, c);
      if (i == 1 && c > 1 && modelreg::shard_base(m.path) == base) {
        path = m.path;
        break;
      }
    }
  }
  return path;
}

nlohmann::json models_json() {
  config::Config cfg = config::current();
  hw::Gpu gpu = hw::query();
  auto list = modelreg::scan(config::models_dir_resolved(cfg));
  // Живое состояние моделей знает супервизор; один раз.
  nlohmann::json live = nlohmann::json();
  live = sup::models_state();
  nlohmann::json arr = nlohmann::json::array();
  std::string loaded_path;
  sup::state(loaded_path);
  for (auto& m : list) {
    // MTP-модуль и vision-проекция — не самостоятельные модели: первый
    // прицепляется черновиком к своей модели, вторая прикладывается через
    // --mmproj. Черновик DFlash2 — тот же случай (spec-type draft-dflash2).
    // В списки моделей они не попадают.
    if (modelreg::is_mtp_module(m.path)) continue;
    if (modelreg::is_mmproj_module(m.path)) continue;
    if (modelreg::is_dflash_module(m.path)) continue;
    // Части 2..N — та же модель. В списке одна запись, путь — первая часть.
    if (modelreg::is_shard_continuation(m.path)) continue;
    int shard_idx = 0, shard_cnt = 1;
    modelreg::shard_info(m.path, shard_idx, shard_cnt);
    const uint64_t weights =
        shard_cnt > 1 ? modelreg::shard_group_bytes(m.path) : m.size;
    if (!m.family.empty() && m.family != "llama") {
      // descriptor-семья: gguf-меты нет, светофор и модули-спутники
      // неприменимы; состояние — семейный слот, id — префиксованный,
      // спутники удаления — части пака.
      nlohmann::json e = {
        {"path", m.path},
        {"name", m.name},
        {"arch", m.arch},
        {"quant", m.quant},
        {"family", m.family},
        {"size", weights},
        {"loaded", false},
        {"embedding", false},
      };
      // Список семей держим живым в области видимости: find возвращает
      // указатель ВНУТРЬ вектора all() — временный умирает в конце
      // выражения, и дескриптор (pid, settings) оказался бы use-after-free
      // (ASAN: family_rt::prefixed_id, models_json).
      const std::vector<family::FamilyDesc> fams = family::all();
      const family::FamilyDesc* fd = family::find(fams, m.family);
      if (!fd) {
        // Тег записи реестра — имя формата файла («basalt»), id descriptor-
        // семьи тегу следовать не обязан (anorthite; переименование 28.12
        // оставило записи паков без префиксованного id — регрессия,
        // найдена в TUI). Матч по расширению контейнера — тот же
        // маршрутизатор, что у /v0/load и восстановления резидентории
        // при рестарте.
        for (auto& f : fams) {
          if (f.impl != family::Impl::Descriptor) continue;
          const std::string& ext = f.container.trunk_ext;
          if (!ext.empty() && m.path.size() > ext.size() &&
              m.path.compare(m.path.size() - ext.size(), ext.size(), ext) == 0) {
            fd = &f;
            break;
          }
        }
      }
      if (fd) {
        const std::string pid = family_rt::prefixed_id(*fd, m.name);
        e["id"] = pid;
        e["family"] = fd->id;   // семья карточки (TUI: цикл спекуляции anorthite)
        const nlohmann::json rj = family_rt::resident_json(*fd);
        const bool mine = rj.value("model", "") == pid;
        const std::string rst = mine ? rj.value("state", "") : "Unloaded";
        e["state"] = rst == "Loading" || rst == "Waking" ? "loading"
                     : rst == "Loaded" ? "loaded"
                     : rst == "Asleep" ? "asleep" : "unloaded";
        e["loaded"] = e["state"].get<std::string>() == "loaded";
        e["gpu"] = mine ? rj.value("gpu", -1) : -1;
        if (e["loaded"].get<bool>())
          e["form"] = {{"port", rj.value("port", 0)},
                       {"gpu", rj.value("gpu", -1)},
                       {"ctx", sup::override_ctx_for_path(m.path)}};
        uint64_t pbytes = 0;
        nlohmann::json comps = nlohmann::json::array();
        for (auto& pp : family_rt::parts_of(*fd, m.path)) {
          const uint64_t sz = lh::file_size(pp);
          pbytes += sz;
          comps.push_back({{"path", pp}, {"kind", "packpart"}, {"size", sz}});
        }
        e["companions"] = comps;
        e["companions_bytes"] = pbytes;
      }
      e["ctx_override"] = sup::override_ctx_for_path(m.path);
    e["gpu_override"] = sup::override_main_gpu_for_path(m.path);
      // Thinking-переключатель карточки для basalt: reasoning-effort none
      // в секции (его пишет маршрут thinking) → off, иначе auto — умолчание
      // пака. Настройку читает append_setting_flags на спавне.
      if (m.path.size() > 7 &&
          m.path.compare(m.path.size() - 7, 7, ".basalt") == 0)
        e["think_mode"] =
            sup::family_setting_for_path(m.path, "reasoning-effort") == "none"
                ? "off"
                : "auto";
      // Факты заголовка пака (modelfacts читает meta-секцию): слои,
      // натуральный контекст, эксперты, vision — карточка семьи той же
      // полноты, что у gguf-моделей. Не читается — поля не едут.
      modelfacts::Facts fcts;
      std::string ferr;
      if (modelfacts::facts_for(m.path, fcts, ferr) && fcts.ok)
        e["facts"] = {{"arch", fcts.arch},
                      {"layers", fcts.layers},
                      {"ctx_native", fcts.ctx_native},
                      {"experts", fcts.experts},
                      {"expert_used", fcts.expert_used},
                      {"vision", fcts.vision},
                      {"drafter", fcts.drafter}};
      // Настройки семьи для карточки: спекуляция (черновик basalt) и класс KV.
      e["spec_setting"] = sup::family_setting_for_path(m.path, "spec");
      e["kv_setting"] = sup::family_setting_for_path(m.path, "kv");
      // Панель настроек строится из дескриптора: любая семья (файловая в том
      // числе) со своими настройками подхватывается карточкой без правки
      // клиента — перечень, текущие значения секций, правила и умолчания.
      if (fd) {
        nlohmann::json stset = nlohmann::json::object();
        for (auto& [key, sp] : fd->settings)
          stset[key] = {{"value", sup::family_setting_for_path(m.path, key)},
                        {"default", sp.def},
                        {"rule", sp.rule},
                        {"flag", sp.flag}};
        e["settings"] = stset;
      }
      arr.push_back(std::move(e));
      continue;
    }
    nlohmann::json e = {
      {"path", m.path},
      {"name", m.name},
      {"arch", m.arch},
      {"quant", m.quant},
      {"family", m.family.empty() ? "llama" : m.family},
      {"size", weights},
      {"n_layers", m.meta.n_layers},
      {"n_ctx_train", m.meta.n_ctx_train},
      {"loaded", m.path == loaded_path},
      {"embedding", sup::embedding_arch(m.arch)},
    };
    if (!live.is_null()) {
      std::string id = sup::id_for_path(m.path);
      e["id"] = id;
      if (!id.empty() && live.contains(id) && live[id].is_object()) {
        e["state"] = live[id].value("state", "unloaded");
        e["loaded"] = e["state"].get<std::string>() == "loaded";
      } else {
        e["state"] = "unloaded";
        e["loaded"] = false;
      }
      // Карта по раскладке: −1 — модель размазана по всем (без пина).
      e["gpu"] = sup::model_gpu(m.path);
      // Телеметрия петли самоизмерения — models_state уже собрал её по id;
      // карточка (lhctl show / TUI) рисует по ключу «loop».
      if (!id.empty() && live.contains(id) && live[id].is_object() &&
          live[id].contains("loop"))
        e["loop"] = live[id]["loop"];
      // Форма фактического спавна — тем же ключом, что «loop»: карточка и
      // /v0/models показывают то же, что models_state (форма лестницы, не
      // намерение конфига).
      if (!id.empty() && live.contains(id) && live[id].is_object() &&
          live[id].contains("form"))
        e["form"] = live[id]["form"];
    }
    // «Светофор»: влезет ли в свободную VRAM при текущем контексте и какой максимум.
    if (gpu.vram_total > 0) {
      auto est = fit::estimate(m.meta, weights, (uint32_t)cfg.ctx, gpu);
      uint32_t cap = m.meta.n_ctx_train ? (uint32_t)m.meta.n_ctx_train : 8192u;
      e["fit"] = {
        {"ctx", cfg.ctx},
        {"vram_needed", est.total},
        {"fits", est.fits},
        {"max_ctx", fit::max_ctx(m.meta, weights, gpu, cap)},
      };
    }
    // Спутники: что уйдёт с диска вместе с моделью при удалении — показывают
    // подтверждения rm и TUI. У одиночной модели без модулей пусто.
    uint64_t comp_bytes = 0;
    nlohmann::json comps = nlohmann::json::array();
    for (auto& c : modelreg::companions_of(m.path, list)) {
      comps.push_back({{"path", c.path}, {"kind", c.kind}, {"size", c.size}});
      comp_bytes += c.size;
    }
    e["companions"] = comps;
    e["companions_bytes"] = comp_bytes;
    // Ручной контекст и пер-модельный mtp-mode из llmhost.conf — карточка
    // и подсказки к планировщику. mtp_mode — эффективный (override или [general]).
    e["ctx_override"] = sup::override_ctx_for_path(m.path);
    e["gpu_override"] = sup::override_main_gpu_for_path(m.path);
    {
      const std::string ovr = sup::override_mtp_for_path(m.path);
      e["mtp_override"] = ovr;
      e["mtp_mode"] = ovr.empty() ? cfg.mtp_mode : ovr;
    }
    // Thinking-режим карточки: переопределение или auto (движок сам детектит
    // по шаблону). Basalt: переключатель карточки — настройка семьи
    // reasoning-effort (маршрут thinking пишет none при off и снимает при
    // auto/on; «умолчание пака» для карточки — auto).
    {
      std::string t = sup::override_think_for_path(m.path);
      if (t.empty() && m.path.size() > 7 &&
          m.path.compare(m.path.size() - 7, 7, ".basalt") == 0 &&
          sup::family_setting_for_path(m.path, "reasoning-effort") == "none")
        t = "off";
      e["think_override"] = t;
      e["think_mode"] = t.empty() ? "auto" : t;
    }
    // Vision-режим карточки: переопределение или auto; mmproj — проекция,
    // которая прицепится (пусто — выключено или не найдено). Один ответ
    // с load-путём (mmproj_for_load), чтобы карточка не обещала лишнего.
    {
      const std::string vovr = sup::override_vision_for_path(m.path);
      e["vision_override"] = vovr;
      e["vision_mode"] = vovr.empty() ? "auto" : vovr;
      e["mmproj"] = sup::vision_mmproj_for_path(m.path);
    }
    // Фиделити-контракт precision-first: флаг секции (on/off) — один ответ
    // с load-путём; карточка (fmt.h) и клавиша P читают его отсюда.
    e["precision"] = sup::precision_first_for_path(m.path);
    // Класс KV карточки: переопределение секции и то, чем он станет на деле.
    // Пустое переопределение + precision-first — контракт форсит f16 при
    // спавне; иначе «auto» (политика планировщика: q8_0, когда f16 не даёт
    // обучающий потолок). Форму загруженного ребёнка карточка берёт из
    // /v0/models (поле form), не отсюда: там факт, здесь намерение.
    {
      const std::string covr = sup::override_cache_type_for_path(m.path);
      e["cache_type_override"] = covr;
      e["cache_type"] =
          !covr.empty() ? covr
                        : (sup::precision_first_for_path(m.path) ? "f16" : "auto");
    }
    // Глубина черновика: переопределение секции и то, что поедет движку при
    // следующей загрузке (ручное → найденная автоподбором → [general]).
    {
      const std::string dov = sup::override_draft_n_max_for_path(m.path);
      e["draft_n_max_override"] = dov; // пусто — auto: решает автоподбор
      e["draft_n_max"] = sup::draft_n_max_effective_for_path(m.path);
    }
    arr.push_back(e);
  }
  return arr;
}

// ---- descriptor-семьи: каталог паков с вариантами --------------------------
// Дерево HF даёт ВСЕ варианты стволов репозитория (у basalt один репо
// несёт несколько квантов пака — NVFP4 и MXFP8 — это разные модели);
// размер — из LFS-блоба, «скачано» — по скану семьи. Деревья кэшируются
// на 10 минут: каталог открывают чаще, чем меняются репозитории.
static std::mutex g_famtree_mtx;
static std::map<std::string,
                std::pair<std::chrono::steady_clock::time_point,
                          nlohmann::json>>
    g_famtree;
static bool fam_repo_tree(const std::string& key, const std::string& repo,
                          nlohmann::json& tree, std::string& err) {
  std::lock_guard l(g_famtree_mtx);
  auto it = g_famtree.find(key);
  if (it != g_famtree.end() &&
      std::chrono::steady_clock::now() - it->second.first <
          std::chrono::minutes(10)) {
    tree = it->second.second;
    return true;
  }
  if (!lh::dl::hf_tree(repo, tree, err)) return false;
  g_famtree[key] = {std::chrono::steady_clock::now(), tree};
  return true;
}


void setup_routes(httplib::Server& svr) {
  // Веб-дашборд: один статический файл (webui.h) без секретов внутри — все
  // данные ходят через /v0/* под auth. Раздаётся без auth, чтобы браузер
  // открывал страницу обычной навигацией; без токена дашборд видит только
  // свои 401. Токен UI хранит в localStorage и прикладывает к fetch сам.
  svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
    // Клиентские заголовки: страница живёт на localhost с токеном в
    // localStorage — встраивание в чужой iframe (кликджекинг кнопки
    // «удалить модель») запрещаем, кэширование — нет (одностраничный
    // дашборд всегда должен быть свежим; секретов в HTML нет).
    // Только frame-ancestors: полноценный default-src ломает кросс-портовый
    // чат дашборда (OpenAI-порт — другой origin, отсюда база из
    // location.hostname), а JS у нас инлайновый. XSS-поверхности это не
    // касается — экранирование в webui.h на месте.
    res.set_header("Content-Security-Policy", "frame-ancestors 'none'");
    res.set_header("X-Frame-Options", "DENY");
    res.set_header("Cache-Control", "no-store");
    res.set_content(lh::WEBUI_HTML, "text/html; charset=utf-8");
  });
  svr.Get("/v0/status", auth_wrap([](const httplib::Request&, httplib::Response& res) {
           json(res, sup::status_json());
         }));

  // Prometheus-текст: счётчики прокси (запросы/ошибки/токены/длительности)
  // + карты и состояния моделей из живых источников. За токеном, как весь
  // control API — Prometheus умеет bearer_token в scrape-конфиге.
  svr.Get("/v0/metrics", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            res.set_content(metrics::render(sup::status_json(), sup::models_state(),
                                            sup::engine_metrics()),
                            "text/plain; version=0.0.4; charset=utf-8");
          }));

  svr.Get("/v0/hardware", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            json(res, {{"gpu", sup::status_json()["gpu"]}});
          }));

  svr.Get("/v0/models", auth_wrap([](const httplib::Request&, httplib::Response& res) {
           json(res, {{"models", models_json()}});
         }));

  // Удаление модели с диска — чистое: вместе со спутниками (шард-части,
  // mmproj, MTP-модули из её репозитория), безвозвратно — корзин на headless-
  // сервере нет; загруженную демон выгрузит, пересобрав пресет роутера.
  // «path» — файл, «name» — ищется в реестре, как в /v0/load.
  svr.Delete("/v0/models", auth_wrap([](const httplib::Request& req,
                                        httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             // Путь обязан лежать внутри папки моделей: эндпоинт — про удаление
             // моделей, а не «удали что угодно, до чего дотянется демон».
             // Проверка каноническая (симлинки раскрываются) — «models/../secrets»
             // и ссылки наружу отсекаются.
             const std::string root = config::models_dir_resolved(config::current());
             std::string canon;
             {
               std::error_code cep;
               canon = std::filesystem::weakly_canonical(path, cep).string();
               if (cep || canon.empty()) { err(res, 404, tr("файл не найден: ") + path); return; }
               if (canon != root && canon.rfind(root + "/", 0) != 0) {
                 err(res, 400, tr("путь вне папки моделей: ") + path);
                 return;
               }
             }
             if (!lh::file_exists(path)) {
               err(res, 404, tr("файл не найден: ") + path);
               return;
             }
             // Чистое удаление: модель уходит вместе с тем, что скачалось вместе
             // с ней, — частями шард-группы и модулями (mmproj, MTP), лежащими в
             // её репозитории. Модуль, нужный ещё живой основной модели, не
             // трогаем; переданный явно модуль удаляется поодиночке.
             struct Item { std::string path, kind; uint64_t size; };
             std::vector<Item> items{{path, "model", lh::file_size(path)}};
             std::set<std::string> seen{path};
             auto add = [&](const std::string& p, const char* kind, uint64_t sz) {
               if (p.empty() || !seen.insert(p).second) return;
               std::error_code cep;
               std::string c = std::filesystem::weakly_canonical(p, cep).string();
               if (cep || c.empty() || (c != root && c.rfind(root + "/", 0) != 0))
                 return; // та же страховка, что и для основного пути
               items.push_back({p, kind, sz});
             };
             if (!modelreg::is_mtp_module(path) && !modelreg::is_mmproj_module(path) &&
                 !modelreg::is_dflash_module(path)) {
               auto list = modelreg::scan(root);
               for (auto& c : modelreg::companions_of(path, list))
                 add(c.path, c.kind.c_str(), c.size);
               // Защитный проход по папке: части шарда, до которых реестр не
               // дошёл (растущий файл, предел скана).
               std::string dir = path.substr(0, path.find_last_of("/\\"));
               std::error_code dep;
               for (const auto& e : std::filesystem::directory_iterator(dir, dep)) {
                 if (dep) break;
                 std::string fp = e.path().string();
                 int i2, c2;
                 modelreg::shard_info(fp, i2, c2);
                 if (c2 > 1 && modelreg::shard_base(fp) == modelreg::shard_base(path))
                   add(fp, "shard", lh::file_size(fp));
               }
             }
             // Descriptor-семья: резидент на этом паке выгружается до стирания
             // (файл под mmap живого ребёнка), части пака уходят со стволом.
             if (path.size() > 7 && path.compare(path.size() - 7, 7, ".basalt") == 0) {
               const family::FamilyDesc fd = family::anorthite_desc();
               const nlohmann::json rj = family_rt::resident_json(fd);
               const std::string rid = rj.value("model", "");
               std::string stem = std::filesystem::path(path).stem().string();
               size_t dash = stem.rfind('-');
               if (dash != std::string::npos && stem.size() - dash - 1 == 2)
                 stem = stem.substr(0, dash);
               if (!rid.empty() && rid == fd.id_prefix + stem) {
                 std::string uerr;
                 // Вердикт unload читается (Д1): занятый генерацией резидент —
                 // 409, стирание не начинается. У llama этот поток легален без
                 // проверки — пересборка реестра выселяет слоты удалённых
                 // моделей; у семей своего «выселения исчезнувших» нет, и
                 // удаление паков под живым ребёнком оставило бы его на
                 // удалённых файлах. Спящего unload гасит сам — удаление
                 // спящего пака работает без ручного lhctl unload.
                 if (!family_rt::unload(fd, uerr)) {
                   err(res, 409, uerr);
                   return;
                 }
               }
               for (auto& pp : family_rt::parts_of(fd, path))
                 add(pp, "packpart", lh::file_size(pp));
             }
             for (size_t k = 0; k < items.size(); ++k) // недокачки .part тех же файлов
               if (lh::file_exists(items[k].path + ".part"))
                 add(items[k].path + ".part", "part", lh::file_size(items[k].path + ".part"));

             uint64_t bytes = 0;
             nlohmann::json files = nlohmann::json::array();
             std::string fail;
             for (auto& it : items) {
               std::error_code ec;
               bool removed = std::filesystem::remove(it.path, ec);
               if (ec) { fail = it.path + ": " + ec.message(); break; }
               if (removed) {
                 bytes += it.size;
                 files.push_back(
                     {{"path", it.path}, {"kind", it.kind}, {"size", it.size}});
               }
             }
             // Пустые папки репозитория (включая MTP/) не оставляем — выметаем
             // вверх до корня папки моделей; не пустая папка остановит цепочку.
             std::vector<std::string> parents;
             for (auto& it : items) {
               size_t s = it.path.find_last_of("/\\");
               if (s == std::string::npos) continue;
               std::string d = it.path.substr(0, s);
               if (std::find(parents.begin(), parents.end(), d) == parents.end())
                 parents.push_back(d);
             }
             std::sort(parents.begin(), parents.end(),
                       [](const std::string& a, const std::string& b) {
                         return a.size() > b.size();
                       });
             for (auto& d : parents)
               for (std::string p = d; p.size() > root.size() &&
                                       p.compare(0, root.size() + 1, root + "/") == 0;) {
                 std::error_code ec;
                 if (!std::filesystem::remove(p, ec) || ec) break;
                 size_t s = p.find_last_of("/\\");
                 if (s == std::string::npos) break;
                 p = p.substr(0, s);
               }
             // Файлы парковки KV слотов и чекпоинты удалённых моделей — вместе
             // с моделями (снимки чужой геометрии не восстановить никогда —
             // гигиена, не выталкивание).
             for (auto& it : items) {
               sup::park_purge_for_path(it.path);
               sup::checkpoint_purge_for_path(it.path);
             }
             sup::registry_changed(); // выгрузить удалённое и обновить карту сразу
             if (!fail.empty()) {
               err(res, 500, tr("удалено ") + std::to_string(files.size()) + tr(" из ") +
                                 std::to_string(items.size()) + tr(", останов на: ") + fail);
               return;
             }
             json(res, {{"deleted", path}, {"recycle", false},
                        {"files", files}, {"bytes", bytes}});
           }));

  // Ручной контекст модели: {"path"|"name", "ctx": N} — пишет «ctx-size» в
  // секцию модели llmhost.conf (0 — убрать override) и сразу пересобирает
  // пресет: дети перезапускаются плавно с новым контекстом.
  svr.Post("/v0/models/ctx",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("ctx") || !body["ctx"].is_number_integer()) {
               err(res, 400, "\"ctx\" — целое число токенов (0 — убрать ручной контекст)");
               return;
             }
             long long ctx = body["ctx"].get<long long>();
             if (ctx < 0 || (ctx > 0 && ctx < 256) || ctx > 2097152) {
               err(res, 400, "\"ctx\" — 0 (авто) или от 256 до 2097152 токенов");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_ctx(path, (int)ctx, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"ctx", ctx},
                        {"applied", true},
                        // Ручной контекст может исключить vision: проекция
                        // перестаёт помещаться. Предупреждение — клиенту.
                        {"note", ctx > 0 ? sup::vision_ctx_note(path, (int)ctx)
                                         : std::string()}});
           }));

  // Пер-модельная карта (main-gpu секции): целое 0..карт-1 — ручной пин
  // (gpu_target_for берёт его раньше пин-порядка), -1 — снять (авто).
  // Применится при следующей загрузке. Диапазон валидируется по фактическому
  // числу карт: пин вне диапазона доезжал бы до раскладки и вёл себя
  // неопределённо.
  svr.Post("/v0/models/gpu",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             { // Ключ llama-специфичен: у семей карта — настройка gpu (панель S)
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("карта семьи задаётся настройкой gpu (панель S, "
                                  "POST /v0/models/family-setting)"));
                 return;
               }
             }
             if (!body.contains("gpu") || !body["gpu"].is_number_integer()) {
               err(res, 400, "\"gpu\" — целое: -1 (авто) или номер карты");
               return;
             }
             const int gpu = body["gpu"].get<int>();
             const int ngpu = (int)hw::query_all().size();
             if (gpu >= ngpu) {
               err(res, 400, tr("карт нет: номер ") + std::to_string(gpu) +
                                 tr(" — на машине ") + std::to_string(ngpu));
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_main_gpu(path, gpu, e2)) {
               err(res, 500, e2);
               return;
             }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"gpu", gpu},
                        {"applied", true}});
           }));

  // Пер-модельный mtp-mode: "auto" снимает переопределение (глобальный
  // [general] снова решает), "on"/"off" — детерминированно включить/выключить
  // спекуляцию независимо от сторожа и наличия голов. Слот уходит в сон —
  // первый запрос поднимет ребёнка с новым режимом.
  svr.Post("/v0/models/mtp",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("mode") || !body["mode"].is_string()) {
               err(res, 400, "\"mode\" — строка: auto, on или off");
               return;
             }
             std::string mode = body["mode"].get<std::string>();
             for (char& ch : mode)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             if (mode != "auto" && mode != "on" && mode != "off") {
               err(res, 400, "\"mode\" — auto (умолчание), on или off");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_mtp(path, mode, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"mode", mode},
                        {"applied", true}});
           }));

  // Пер-модельный размер кэша MoE: {"path"|"name", "mib": N}. 0 — снять
  // override ([general] moe-cache-mib снова решает), N — МиБ вручную
  // (оптимум у моделей разный: Flash-Next 8192, Next-80B 10752 — 30.10).
  // Применение — при следующей загрузке модели.
  svr.Post("/v0/models/cache",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("mib") || !body["mib"].is_number_integer()) {
               err(res, 400, "\"mib\" — целое: -1 (снять override), 0 (выключить "
                             "кэш модели) или 1…65536 МиБ");
               return;
             }
             long long mib = body["mib"].get<long long>();
             if (mib < -1 || mib > 65536) {
               err(res, 400, "\"mib\" — -1 (снять override), 0 (выключить кэш "
                             "модели) или 1…65536 МиБ");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_cache(path, (int)mib, e2)) {
               err(res, 500, e2);
               return;
             }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"mib", mib},
                        {"applied", true}});
           }));

  // Пер-модельный cache-type KV: "auto" снимает переопределение (решает
  // политика планировщика — q8_0, когда f16 не даёт обучающий потолок),
  // f16/q8_0/q4_0 — ручной выбор, сильнее и precision-first, и раскладок.
  // Слот уходит в сон — первый запрос поднимет ребёнка с новым классом KV.
  svr.Post("/v0/models/cache-type",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("type") || !body["type"].is_string()) {
               err(res, 400, "\"type\" — строка: auto, f16, q8_0 или q4_0");
               return;
             }
             std::string type = body["type"].get<std::string>();
             for (char& ch : type)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             if (type != "auto" && type != "f16" && type != "q8_0" && type != "q4_0") {
               err(res, 400, "\"type\" — auto (политика планировщика), f16, q8_0 или q4_0");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_cache_type(path, type, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"type", type},
                        {"applied", true}});
           }));

  // Пер-модельная глубина черновика MTP (--spec-draft-n-max): "auto" снимает
  // переопределение (решает автоподбор: найденная в профиле → [general]
  // draft-n-max), "0" — флага движку нет и подбор выключен, "1"…"64" —
  // вручную; ручное сильнее автоматики. Слот уходит в сон — первый запрос
  // поднимет ребёнка с новой глубиной.
  svr.Post("/v0/models/draft-n-max",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("n") || !body["n"].is_string()) {
               err(res, 400, "\"n\" — строка: auto или целое 0…64");
               return;
             }
             std::string n = body["n"].get<std::string>();
             for (char& ch : n)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             bool ok_num = !n.empty() && n.size() <= 2;
             for (char ch : n)
               if (!std::isdigit((unsigned char)ch)) ok_num = false;
             const int val = ok_num ? std::atoi(n.c_str()) : -1;
             if (n != "auto" && (val < 0 || val > 64)) {
               err(res, 400,
                   "\"n\" — auto (решает автоподбор) или целое 0…64, а не «" +
                       body["n"].get<std::string>() + "»");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_draft_n_max(path, n, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"n", n},
                        {"applied", true}});
           }));

  // Пер-модельный vision-режим: "auto" снимает переопределение (своя
  // проекция прицепляется сама — родство имён, mmproj_for_load), "off" —
  // ребёнок едет без --mmproj. Слот уходит в сон — первый запрос поднимет
  // ребёнка с новым режимом.
  svr.Post("/v0/models/vision",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("mode") || !body["mode"].is_string()) {
               err(res, 400, "\"mode\" — строка: auto или off");
               return;
             }
             std::string mode = body["mode"].get<std::string>();
             for (char& ch : mode)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             if (mode != "auto" && mode != "off") {
               err(res, 400, "\"mode\" — auto (умолчание) или off");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_vision(path, mode, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"mode", mode},
                        {"applied", true}});
           }));

  // Пер-модельный thinking-режим: "auto" снимает переопределение (движок
  // сам детектит thinking по шаблону), "on"/"off" — форс --reasoning
  // ребёнку. Слот уходит в сон — первый запрос поднимет ребёнка с новым
  // режимом.
  svr.Post("/v0/models/thinking",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("mode") || !body["mode"].is_string()) {
               err(res, 400, "\"mode\" — строка: auto (умолчание), on или off");
               return;
             }
             std::string mode = body["mode"].get<std::string>();
             for (char& ch : mode)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             if (mode != "auto" && mode != "on" && mode != "off") {
               err(res, 400, "\"mode\" — auto (умолчание), on или off");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             // Descriptor-семья: thinking off → reasoning-effort none на спавне
             // (настройка семьи в секции модели); auto/on — умолчание пака.
             if (path.size() > 7 &&
                 path.compare(path.size() - 7, 7, ".basalt") == 0) {
               std::string werr;
               if (!sup::set_family_setting(path, "reasoning-effort",
                                            mode == "off" ? "none" : "", werr)) {
                 err(res, 500, werr);
                 return;
               }
               json(res, {{"model", path}, {"thinking", mode}, {"applied", true}});
               return;
             }
             // Связка настроек: thinking off снимает precision-first (контракт
             // без рассуждений конфликтен) — честно сообщаем клиенту.
             const bool pf_before = sup::precision_first_for_path(path);
             std::string e2;
             if (!sup::set_model_thinking(path, mode, e2)) { err(res, 500, e2); return; }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"mode", mode},
                        {"applied", true},
                        {"precision_removed",
                         pf_before && mode == "off" &&
                             !sup::precision_first_for_path(path)}});
           }));

  // Фиделити-контракт precision-first:
  // {"path"|"name", "mode": on|off}. on — KV f16 (если cache-type не задан
  // явно), thinking on, нота в карточке, удвоенное окно простоя сторожа.
  // Включение — пер-модельное осознанное решение владельца: авто-профили
  // и умная настройка флаг не ставят никогда. Применение — при следующей
  // загрузке модели (слот уходит в сон внутри set_model_precision).
  svr.Post("/v0/models/precision",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             { // Ключ llama-специфичен: моделям descriptor-семей — честный отказ
               std::string want = sfield(body, "name");
               std::string pth = sfield(body, "path");
               bool fam = pth.size() > 7 &&
                          pth.compare(pth.size() - 7, 7, ".basalt") == 0;
               if (!fam && !want.empty())
                 for (auto& fd : family::all())
                   if (!fd.id_prefix.empty() && want.rfind(fd.id_prefix, 0) == 0)
                     fam = true;
               if (fam) {
                 err(res, 400, tr("ключ не применяется к моделям descriptor-семей — "
                                  "у движка свои настройки"));
                 return;
               }
             }
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("mode") || !body["mode"].is_string()) {
               err(res, 400, "\"mode\" — строка: on или off");
               return;
             }
             std::string mode = body["mode"].get<std::string>();
             for (char& ch : mode)
               if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
             if (mode != "on" && mode != "off") {
               err(res, 400, "\"mode\" — on (фиделити-контракт) или off (умолчание)");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::set_model_precision(path, mode == "on", e2)) {
               err(res, 500, e2);
               return;
             }
             json(res, {{"model", path},
                        {"section", sup::override_section_for(path)},
                        {"mode", mode},
                        {"applied", true}});
           }));

  // ---- именованные чекпоинты -----------------------------------------------
  // Транзакционное состояние агентского цикла: второй класс снимков слота
  // рядом с потребляемым park'ом — именованные, пользователя, restore не
  // потребляет и авто-LRU не выталкивает. Гейты: однослотный ребёнок
  // (parallel > 1 — честный 400), атомарный захват занятости (занята — 409);
  // ответы — либо успех, либо 400/409 с причиной, тихих «не сохранилось» нет.

  // POST /v0/models/checkpoint {"path"|"name", "checkpoint": имя} — save.
  svr.Post("/v0/models/checkpoint",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("checkpoint") || !body["checkpoint"].is_string() ||
                 body["checkpoint"].get<std::string>().empty()) {
               err(res, 400, "\"checkpoint\" — непустое имя снимка");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             nlohmann::json saved;
             if (!sup::checkpoint_save(path, body["checkpoint"].get<std::string>(),
                                       &saved, e2)) {
               err(res, e2.find("занята") != std::string::npos ? 409 : 400, e2);
               return;
             }
             json(res, {{"model", path}, {"saved", saved}});
           }));

  // GET /v0/models/checkpoint[?model=...] — список {model, name, MiB,
  // токены, дата, prefix_hash}; без ?model= — все модели.
  svr.Get("/v0/models/checkpoint",
          auth_wrap([](const httplib::Request& req, httplib::Response& res) {
            nlohmann::json out;
            if (const std::string want = req.get_param_value("model"); !want.empty()) {
              nlohmann::json body{{"name", want}};
              std::string path = resolve_model_arg(body, res);
              if (path.empty()) return;
              out = sup::checkpoint_list(path);
            } else {
              out = sup::checkpoint_list({});
            }
            json(res, {{"checkpoints", out}});
          }));

  // DELETE /v0/models/checkpoint {"path"|"name", "checkpoint": имя} — явное
  // выталкивание (авто-LRU именованные чекпоинты не трогает никогда).
  svr.Delete("/v0/models/checkpoint",
             auth_wrap([](const httplib::Request& req, httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (non_string(body, "path", res)) return;
               if (non_string(body, "name", res)) return;
               if (!body.contains("checkpoint") || !body["checkpoint"].is_string()) {
                 err(res, 400, "\"checkpoint\" — имя снимка");
                 return;
               }
               std::string path = resolve_model_arg(body, res);
               if (path.empty()) return;
               std::string e2;
               if (!sup::checkpoint_delete(path,
                                           body["checkpoint"].get<std::string>(), e2)) {
                 err(res, 404, e2);
                 return;
               }
               json(res, {{"model", path},
                          {"deleted", body["checkpoint"].get<std::string>()}});
             }));

  // POST /v0/models/checkpoint/restore {"path"|"name", "checkpoint": имя} —
  // откат живого простаивающего резидента (save текущего состояния — забота
  // клиента перед шагом; restore очищает слот и возвращает снимок).
  svr.Post("/v0/models/checkpoint/restore",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             if (!body.contains("checkpoint") || !body["checkpoint"].is_string()) {
               err(res, 400, "\"checkpoint\" — имя снимка");
               return;
             }
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return;
             std::string e2;
             if (!sup::checkpoint_restore(path, body["checkpoint"].get<std::string>(),
                                          e2)) {
               err(res, e2.find("занята") != std::string::npos ? 409 : 400, e2);
               return;
             }
             json(res, {{"model", path},
                        {"restored", body["checkpoint"].get<std::string>()}});
           }));

  svr.Post("/v0/load", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;

             if (non_string(body, "path", res)) return;
             if (non_string(body, "name", res)) return;
             // Установка движка глушит загрузки (гейт в engine.h): честный 409
             // сразу, а не 202 с тихим провалом в фоне. Чтение для UX;
             // авторитетная бронь — в трубах загрузки (sup::load и др.).
             if (engine::install_in_progress()) {
               err(res, 409, tr("идёт установка движка — загрузка моделей недоступна до её конца"));
               return;
             }
             // Descriptor-семья: имя с префиксом (b-...) — конвейер семьи,
             // GGUF-санити не применяется (контейнер другой). Путь ствола
             // тоже узнаётся — по расширению контейнера, тот же
             // маршрутизатор, что у восстановления резидентории при
             // рестарте: F5 главной таблицы шлёт только path, и b-пак
             // прежде проваливался в GGUF-санити llama («файл не читается
             // как GGUF»).
             std::string fam_path;
             {
               const std::string p = sfield(body, "path");
               for (auto& fd : family::all()) {
                 if (fd.impl != family::Impl::Descriptor) continue;
                 fam_path = family_rt::resolve_model(fd, sfield(body, "name"));
                 if (!fam_path.empty()) break;
                 if (!fd.container.trunk_ext.empty() &&
                     p.size() > fd.container.trunk_ext.size() &&
                     p.compare(p.size() - fd.container.trunk_ext.size(),
                               fd.container.trunk_ext.size(),
                               fd.container.trunk_ext) == 0 &&
                     lh::file_exists(p)) {
                   fam_path = p;
                   break;
                 }
               }
             }
             if (!fam_path.empty()) {
               if (engine::install_in_progress()) {
                 err(res, 409, tr("идёт установка движка — загрузка моделей недоступна до её конца"));
                 return;
               }
               if (!family_rt::installed(family::anorthite_desc())) {
                 err(res, 400, tr("движок anorthite не установлен — установите: lhctl engine install anorthite"));
                 return;
               }
               sup::track_background([p = fam_path] {
                 std::string e;
                 family_rt::load_pipeline(family::anorthite_desc(), p, e);
                 if (!e.empty()) logf("family anorthite: загрузка не удалась: %s", e.c_str());
               });
               json(res, {{"state", "loading"}}, 202);
               return;
             }
             // Единый резолв с rm/ctx/mtp: name/файл/стем + redirect шард-части
             // 2..N на первую (раньше здесь был inline-поиск без redirect —
             // load по имени части вёл себя иначе, чем rm той же модели).
             std::string path = resolve_model_arg(body, res);
             if (path.empty()) return; // ответ уже записан (400/404)
             // Несуществующий файл — честный 404 сразу, а не 202 «грузимся»
             // с тихим провалом загрузки в фоне.
             if (!lh::file_exists(path)) {
               err(res, 404, tr("файл не найден: ") + path);
               return;
             }
             // Битый/обрезанный GGUF — честный 400 сразу: заголовок читается
             // за миллисекунды, а 202 с провалом в фоне выглядит как
             // зависание (заморозка beta 12, сценарий 5.3). Части шард-группы
             // сюда не доезжают: резолв уводит на первую.
             {
               gguf::Meta meta0;
               if (!lh::modelreg::model_meta(path, meta0)) {
                 err(res, 400, tr("файл не читается как GGUF: ") + path);
                 return;
               }
             }

            nlohmann::json ack = {{"state", "loading"}};
            // harness: каждая модель — свой слот. «Уже загружена» —
            // идемпотентно; та же модель в Loading — честный 409 (спавны
            // сериализованы, вторая нога всё равно ждала бы).
            std::string id = sup::id_for_path(path);
            if (!id.empty()) {
              auto ms = sup::models_state();
              if (ms.contains(id)) {
                const std::string st = ms[id].value("state", "unloaded");
                if (st == "loading") {
                  err(res, 409, tr("уже идёт загрузка модели «") + id + "»");
                  return;
                }
                if (st == "loaded") {
                  err(res, 409, tr("модель уже загружена"));
                  return;
                }
              }
              ack["model"] = id;
            }

             sup::track_background([p = path] {
               std::string e;
               sup::load(p, e);
             });
             json(res, ack, 202);
           }));

  svr.Post("/v0/unload", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, false);
             // Занятая модель не выселяется никогда — идёт генерация.
             // Конкретная занятая → 409 с причиной; «все» → занятые остаются
             // (busy_kept), их приберёт сторож простоя. force=true — явный
             // люк в инварианте для конкретной модели: зомби-генерация
             // (клиент оборвал, а стрим жил) гасится принудительно, ВСЕ
             // генерации модели обрываются; на «все» не даётся.
             if (non_string(body, "model", res)) return;
             std::string want = sfield(body, "model");
             bool force = false;
             if (body.contains("force") && !body["force"].is_null()) {
               if (!body["force"].is_boolean()) {
                 err(res, 400, "\"force\" должен быть булевым");
                 return;
               }
               force = body["force"].get<bool>();
             }
             if (force && want.empty()) {
               err(res, 400,
                   "\"force\" выгружает одну занятую модель — назовите её "
                   "в \"model\" (принудительная выгрузка «всех» не даётся)");
               return;
             }
             // Descriptor-семья: имя с префиксом (b-...) или резидент семьи —
             // выгрузка конвейером семьи. При «всём» (пустой want) резидент
             // выгружается наравне с llama-слотами (С2); занятый остаётся с
             // пометкой busy_kept в ответе llama-ветки — семантика «кроме
             // занятых», её выгрузка не срывается.
             std::string fam_busy_rid; // «всё»: занятый резидент семьи
             {
               family::FamilyDesc fam;
               bool fam_hit = false;
               std::string want_stem;
               for (auto& fd : family::all()) {
                 if (fd.impl != family::Impl::Descriptor) continue;
                 const nlohmann::json rj = family_rt::resident_json(fd);
                 const std::string rid = rj.value("model", "");
                 if (!want.empty() && rid == want) {
                   fam = fd;
                   fam_hit = true;
                 } else if (!want.empty()) {
                   std::string p = family_rt::resolve_model(fd, want);
                   if (!p.empty()) {
                     fam = fd;
                     fam_hit = true;
                     want_stem = family_rt::canonical_id(fd, want);
                   }
                 } else if (!rid.empty()) {
                   fam = fd; // «всё»: живой резидент семьи — тоже цель (С2)
                   fam_hit = true;
                 }
               }
               if (fam_hit) {
                 const nlohmann::json rj = family_rt::resident_json(fam);
                 const std::string rid = rj.value("model", "");
                 if (!want.empty()) {
                   if (!rid.empty() && rid != want &&
                       family_rt::canonical_id(fam, want) != rid) {
                     err(res, 409, tr("резидент семьи «") + rid +
                                         tr("» — unload по имени другой модели"));
                     return;
                   }
                   // force — тот же люк, что у слота llama: генерации пака
                   // обрываются (пайповому драйверу — STOP и снятие очереди),
                   // резидент останавливается.
                   std::string uerr;
                   if (!family_rt::unload(fam, uerr, force)) {
                     err(res, 409, uerr);
                     return;
                   }
                   json(res, {{"unloaded", rid.empty() ? nlohmann::json::array()
                                                       : nlohmann::json::array({rid})}});
                   return;
                 }
                 std::string uerr;
                 if (!family_rt::unload(fam, uerr)) {
                   fam_busy_rid = rid; // занят — llama-ветка доедет, он в busy_kept
                 }
               }
             }
             if (!want.empty()) {
               std::string id = sup::id_for_path(want);
               if (id.empty() && !sup::models_state().contains(want) &&
                   want.find(".gguf") == std::string::npos) {
                 err(res, 404, "модель «" + want + tr("» не известна"));
                 return;
               }
             }
             std::string uerr;
             nlohmann::json r = sup::harness_unload_models(want, uerr, force);
             if (!uerr.empty()) {
               err(res, 409, uerr);
               return;
             }
             if (!fam_busy_rid.empty()) {
               if (!r.contains("busy_kept"))
                 r["busy_kept"] = nlohmann::json::array();
               r["busy_kept"].push_back(fam_busy_rid);
             }
             json(res, r);
           }));

  // ---- генерация изображений (второй движок, sd-server) --------------------
  // Слот и каталог моделей — sup_image.cpp/image.cpp; наружу генерация идёт
  // через OpenAI-порт (/v1/images/*), control отвечает за состояние и загрузку.

  svr.Get("/v0/image", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            json(res, sup::image_status_json());
          }));

  // Каталог художников со слотами: для экрана каталога F7 (движок sd) —
  // варианты = слоты записи (диффузия, энкодер, VAE, …), «скачано» — по
  // факту файла в каталоге image-моделей. ?name=<id> — один художник.
  svr.Get("/v0/image/catalog",
          auth_wrap([](const httplib::Request& req, httplib::Response& res) {
            const std::string want =
                req.has_param("name") ? req.get_param_value("name") : "";
            auto cat = nlohmann::json::array();
            std::error_code ec;
            const std::string dir =
                lh::image::models_dir_resolved(lh::config::current());
            for (auto& e : lh::image_catalog::all(dir)) {
              if (!want.empty() && e.id != want) continue;
              nlohmann::json slots = nlohmann::json::array();
              for (auto& sl : e.slots) {
                const std::string category = lh::image::category_of_slot(sl.slot);
                const std::string abs = dir + "/" + category + "/" + sl.dest;
                slots.push_back(nlohmann::json{{"slot", sl.slot},
                                               {"file", sl.file},
                                               {"dest", sl.dest},
                                               {"downloaded",
                                                std::filesystem::exists(abs, ec)}});
              }
              cat.push_back(nlohmann::json{{"id", e.id},
                                           {"note", e.note},
                                           {"slots", std::move(slots)}});
              if (!want.empty()) break;
            }
            if (!want.empty() && cat.empty()) {
              err(res, 404, tr("в каталоге нет «") + want + "»");
              return;
            }
            json(res, {{"catalog", std::move(cat)}});
          }));

  svr.Post("/v0/image/load", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "model", res)) return;
             std::string id = sfield(body, "model");
             // img- префикс выдачи /v1/models снимаем на входе: known-
             // проверка и журнал видят канонический id. Нормализация внутри
             // image_load для control-входа мертва — 404 «в каталоге нет»
             // отстреливает раньше (аудит 30.11, Д3).
             id = sup::image_canonical_id(id);
             // Каталог и модель проверяем сразу: 400/404 до 202 — «грузимся»
             // с тихим провалом в фоне выглядит зависанием (ср. /v0/load).
             nlohmann::json st = sup::image_status_json();
             if (!st.value("configured", false)) {
               err(res, 400, tr("каталог image-моделей не настроен: ") +
                                  st.value("models_dir", std::string()) +
                                  tr(" — нужен llmhost-image.json"));
               return;
             }
             // Ранний гейт доустановки: 202-и-молчание через
             // track_background выглядело бы зависанием — движка нет,
             // отказываем честно с подсказкой (202-паттерн — только для
             // медленной работы, не для заведомого отказа).
             if (!sup::image_engine_found()) {
               err(res, 400, tr("движок sd-server не установлен — установите: "
                                "lhctl engine install sd"));
               return;
             }
             if (!id.empty()) {
               // id едет в журнал и сообщения ошибок: charset как в каталоге
               // (image.cpp id_ok) — иначе «\n» рисует фальшивые строки лога.
               for (unsigned char ch : id) {
                 if (!isalnum(ch) && ch != '-' && ch != '_' && ch != '.') {
                   err(res, 400, tr("id модели — [A-Za-z0-9._-], а не «") + id + "»");
                   return;
                 }
               }
               bool known = false;
               for (const auto& m : st["models"])
                 if (m.value("id", "") == id) { known = true; break; }
               if (!known) {
                 err(res, 404, tr("в каталоге image-моделей нет «") + id + tr("»"));
                 return;
               }
             }
             if (engine::install_in_progress()) {
               err(res, 409, tr("идёт установка движка — загрузка моделей недоступна до её конца"));
               return;
             }
             nlohmann::json ack = {{"state", "loading"}};
             if (!id.empty()) ack["model"] = id;
             sup::track_background([id] {
               std::string e;
               sup::image_load(id, e);
             });
             json(res, ack, 202);
           }));

  svr.Post("/v0/image/unload",
           auth_wrap([](const httplib::Request&, httplib::Response& res) {
             sup::image_unload();
             json(res, {{"state", "unloaded"}});
           }));

  // Удаление художника с сервера — файлы слотов + недокачки + свободный рецепт
  // и запись привязки; загруженную демон выгружает сам (как DELETE /v0/models).
  svr.Delete("/v0/image", auth_wrap([](const httplib::Request& req,
                                       httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (non_string(body, "model", res)) return;
               std::string id = sfield(body, "model");
               // img- префикс — на входе, до charset- и known-проверок
               // (аудит 30.11, Д3); id_ok «img-x» проходит и так, но
               // каталог знает запись без префикса.
               id = sup::image_canonical_id(id);
               // Charset сразу: id едет в журнал и сообщения ошибок.
               if (!image::id_ok(id)) {
                 err(res, 400, tr("id модели — [A-Za-z0-9._-], а не «") + id + "»");
                 return;
               }
               // Именованный локальный: подписка временного из range-for —
               // висячая ссылка (временный умирает до тела цикла).
               nlohmann::json st = sup::image_status_json();
               bool known = false;
               for (const auto& m : st["models"])
                 if (m.value("id", "") == id) { known = true; break; }
               if (!known) {
                 err(res, 404, tr("в каталоге image-моделей нет «") + id + tr("»"));
                 return;
               }
               nlohmann::json report;
               std::string e2;
               if (!sup::image_remove(id, report, e2)) {
                 // Занятая загрузкой — гонка со спавном не вскрывается.
                 err(res, e2.find("загружается") != std::string::npos ? 409 : 500, e2);
                 return;
               }
               json(res, report);
             }));

  // ---- движок llama-server -------------------------------------------------

  svr.Get("/v0/engine", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            // active/selected считает сам движок (active_build — зеркало
            // каскада find_server: с учётом установки и явного пути).
            json(res, nlohmann::json::parse(engine::status_json()));
          }));

  // Свежий b-релиз llama.cpp (GitHub, кэш внутри движка) — меню движка в
  // TUI показывает «установлен / актуальный» без собственного сетевого кода.
  svr.Get("/v0/engine/latest",
          auth_wrap([](const httplib::Request&, httplib::Response& res) {
            std::string e2;
            std::string rel = engine::latest_release(e2);
            if (rel.empty()) json(res, {{"error", e2}});
            else json(res, {{"release", rel}});
          }));

  // Выбрать сборку для запуска: {"build": "cuda12"} — явно, {"build": ""} или
  // «auto» — снова по железу. Выбор живёт в llmhost.conf [general]
  // (engine-build), дети подхватывают её при плавном перезапуске роутера.
  // Сборка должна быть пиннута и установлена (ставить: lhctl engine install
  // <сборка>).
  svr.Post("/v0/engine/build",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "build", res)) return;
             std::string build = sfield(body, "build");
             if (build == "auto") build.clear();
             if (!build.empty()) {
               bool known = false, installed = false;
               for (auto& b : engine::list())
                 if (b.id == build) {
                   known = b.pinned;
                   installed = b.installed;
                   break;
                 }
               if (!known)
                 err(res, 404, tr("в manifest.json нет пиннутой сборки «") + build + "»");
               else if (!installed)
                 err(res, 409, tr("сборка «") + build + tr("» не установлена — lhctl engine install ") + build);
               else {
                 config::Config cfg = config::current();
                 cfg.engine_build = build;
                 config::set_current(cfg);
                 config::save(cfg);
                 sup::apply_registry_change(); // пресет + плавный перезапуск детей
                 json(res, {{"selected", build},
                            {"active", engine::active_build(cfg)},
                            {"restarted", true}});
               }
               return;
             }
             config::Config cfg = config::current();
             cfg.engine_build.clear();
             config::set_current(cfg);
             config::save(cfg);
             sup::apply_registry_change();
             json(res, {{"selected", "auto"},
                        {"active", engine::active_build(cfg)},
                        {"restarted", true}});
           }));

  // Настройки [general] llmhost.conf — один источник правды (плюс per-model
  // секции, которые правит lhctl ctx). GET — вся таблица ключей; POST —
  // {"key": "...", "value": "..."}: валидация → запись в conf → применение
  // на лету (порты/bind/auth/cors/router-mode живьём не применяются — в
  // ответе restart_required: true и подсказка).
  svr.Get("/v0/settings", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            nlohmann::json arr = nlohmann::json::array();
            for (auto& [k, v] : config::settings_table(config::current()))
              arr.push_back({{"key", k},
                             {"value", v},
                             {"restart_required", config::needs_daemon_restart(k)}});
            json(res, {{"conf", config::conf_path()}, {"settings", arr}});
          }));

  svr.Post("/v0/settings",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "key", res)) return;
             if (non_string(body, "value", res)) return;
             const std::string key = body["key"].get<std::string>();
             const std::string value = body["value"].get<std::string>();
             std::string norm, e2;
             if (!config::check_setting(key, value, engine::manifest_builds(), norm, e2)) {
               err(res, 400, e2);
               return;
             }
             config::Config cfg = config::current();
             config::set_field(cfg, key, norm);
             config::set_current(cfg);
             config::save(cfg);
             const bool restart_required = config::needs_daemon_restart(key);
             if (!restart_required)
               sup::apply_registry_change(); // пресет + плавный перезапуск детей
             else
               logf("config: %s изменён через API — вступит после рестарта демона",
                    key.c_str());
             json(res, {{"key", key},
                        {"value", norm},
                        {"applied", !restart_required},
                        {"restart_required", restart_required}});
           }));

  // Обновить пин манифеста на релиз llama.cpp: {"release": "bNNNNN"|"latest",
  // "reason": "зачем", "source": "api|tui|lhctl"}. Синхронно (GitHub API +
  // запись файла — секунды). Бинарники не трогаются, поэтому модель в памяти
  // не мешает; установка после пина — POST /v0/engine и по-прежнему требует
  // выгрузки. reason/source — в историю пинов (engine-history.json).
  svr.Post("/v0/engine/pin",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "release", res)) return;
             if (non_string(body, "reason", res)) return;
             if (non_string(body, "source", res)) return;
             std::string tag = body.value("release", std::string("latest"));
             if (engine::busy()) { err(res, 409, tr("установка уже идёт")); return; }
             engine::PinResult out;
             std::string e2;
             if (!engine::pin(tag, out, e2, body.value("source", std::string("api")),
                              body.value("reason", std::string()))) {
               err(res, 502, e2);
               return;
             }
             json(res, {{"release", out.release},
                        {"files", out.files},
                        {"path", out.path},
                        {"added", out.added}});
           }));

  // Онбординг первого запуска (plan-onboarding.md): TUI фиксирует итог
  // выбора движков. Маркер — состояние демона (state.json), не конфиг:
  // фактическая правда об установленных движках — наличие engine/<id>.
  svr.Post("/v0/onboard",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             const std::string r = sfield(body, "result");
             if (r != "done" && r != "later") {
               err(res, 400, tr("result — «done» или «later»"));
               return;
             }
             config::State s = config::load_state();
             s.onboarded = r;
             config::save_state(s);
             json(res, {{"onboarded", r}});
           }));

  svr.Post("/v0/engine", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "build", res)) return;
             std::string build = body.contains("build") && body["build"].is_string()
                                     ? body["build"].get<std::string>()
                                     : "vulkan";
             // Список сборок проверяем ДО занятости: неизвестное имя — всегда
             // 404, даже когда роутер грузится или модель резидентна (иначе
             // мусорный запрос получал 409 «занято» и зависел от состояния).
             bool known = false;
             for (auto& b : engine::list())
               if (b.id == build) known = true;
             if (!known) { err(res, 404, tr("в manifest.json нет сборки «") + build + "»"); return; }
             if (engine::busy()) { err(res, 409, tr("установка уже идёт")); return; }
             // Установка глушит роутер: пока модель в памяти — честный 409
             // сразу, а не молчаливый отказ потока после 202.
             if (sup::state() == sup::St::Loaded || sup::state() == sup::St::Loading) {
               err(res, 409, tr("сначала выгрузите модель — установке нужен свободный llama-server"));
               return;
             }
             std::thread([build] {
               std::string e;
               engine::install(build, e);
             }).detach();
             json(res, {{"state", "downloading"}, {"build", build}}, 202);
           }));

  // Image-движок (sd-server): статус доустановки и сама доустановка.
  // Клиенты опрашивают GET после 202; признак «движка нет» для баннера —
  // engine.found в GET /v0/image.
  svr.Get("/v0/engine/sd",
          auth_wrap([](const httplib::Request&, httplib::Response& res) {
            json(res, nlohmann::json::parse(sd_engine::status_json()));
          }));
  svr.Post("/v0/engine/sd",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "build", res)) return;
             // Сборки проверяем ДО занятости (как у llama): мусорное имя —
             // всегда 404, не 409 «занято». Одна сборка без имени — берём её.
             std::vector<std::string> builds = sd_engine::manifest_builds();
             // sfield, а не value(): тело-не-объект ([] / «x») иначе доезжает
             // до type_error и уезжает 500-м от auth_wrap (аудит 01.12, С1).
             std::string build = sfield(body, "build");
             if (build.empty() && builds.size() == 1) build = builds[0];
             bool known = false;
             for (auto& b : builds)
               if (b == build) known = true;
             if (builds.empty()) {
               err(res, 404, tr("в manifest-sd.json нет сборок — ассет "
                                "появится с релизом "
                                "(scripts/package_sd_asset.sh)"));
               return;
             }
             if (!known) {
               err(res, 404, tr("в manifest-sd.json нет сборки «") + build +
                                      "»");
               return;
             }
             // Бронь в HTTP-потоке, до проверок занятости: с момента
             // acquire новые загрузки (включая художника) отказываются на
             // acquire(Load), так что проверка слота ниже атомарна с
             // бронёй. Прежде окно между проверкой здесь и acquire в
             // рабочем потоке позволяло загрузке проскочить — 202 умирал
             // ошибкой гейта в GET; теперь это мгновенный sync-409 с
             // причиной. acquire никогда не блокирует.
             std::string gate_err;
             engine::GateTicket gate;
             if (!gate.acquire(engine::GateTicket::Kind::Install, gate_err)) {
               // В полёте либо другая установка, либо загрузка. Если это
               // художник — честнее 409 про него; иначе причина гейта.
               const nlohmann::json img = sup::image_status_json();
               const std::string st = img.value("state", "");
               if (st == "loaded" || st == "loading") {
                 err(res, 409, tr("сначала выгрузите художника — установке "
                                  "нужен свободный sd-server (lhctl image "
                                  "unload)"));
                 return;
               }
               err(res, 409, tr(gate_err.c_str()));
               return;
             }
             // Под бронёй: Loaded без загрузочного билета (загрузка давно
             // кончилась, ребёнок резидентен) — тот же честный 409.
             // Художник в памяти держит файлы движка под спавном. Литералы
             // — ровно те, что отдаёт image_status_json (строчные; «Loaded»
             // ловил ничего — аудит 01.12, Д1). llama-резиденты не
             // проверяются — их файлы установка не трогает.
             const nlohmann::json img = sup::image_status_json();
             const std::string st = img.value("state", "");
             if (st == "loaded" || st == "loading") {
               gate.release();
               err(res, 409, tr("сначала выгрузите художника — установке "
                                "нужен свободный sd-server (lhctl image "
                                "unload)"));
               return;
             }
             // Билет уезжает с работой: install держит его до конца
             // (включая скачку) — single-flight установки и «тихая
             // система» для спавнов обеспечены бронью, отдельный busy
             // не нужен.
             std::thread([build, t = std::move(gate)]() mutable {
               std::string e;
               sd_engine::install(build, e, std::move(t));
             }).detach();
             json(res, {{"state", "downloading"}, {"build", build}}, 202);
           }));

  // ---- descriptor-семьи: установка движка (basalt — первый клиент) ---------
  // Тот же контракт, что /v0/engine/sd: 404 сборки до занятости, бронь
  // GateTicket(Install) в HTTP-потоке, 409 своего резидента, 202 + worker.
  {
    const family::FamilyDesc fd = family::anorthite_desc();
    svr.Get("/v0/engine/anorthite",
            auth_wrap([fd](const httplib::Request&, httplib::Response& res) {
              json(res, nlohmann::json::parse(family_rt::status_json(fd)));
            }));
    svr.Get("/v0/engine/anorthite/latest",
            auth_wrap([fd](const httplib::Request&, httplib::Response& res) {
              std::string gerr;
              const std::string v = family_rt::latest_version(fd, gerr);
              if (v.empty()) {
                err(res, 502, tr("GitHub не отвечает: ") + gerr);
                return;
              }
              json(res, {{"release", v}});
            }));
    svr.Delete("/v0/engine/anorthite",
               auth_wrap([fd](const httplib::Request&, httplib::Response& res) {
                 std::string werr;
                 if (!family_rt::uninstall(fd, werr)) {
                   err(res, 409, werr);
                   return;
                 }
                 json(res, {{"deleted", true}});
               }));
    svr.Post("/v0/engine/anorthite",
             auth_wrap([fd](const httplib::Request& req,
                            httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (non_string(body, "build", res)) return;
               std::vector<std::string> builds = family_rt::manifest_builds(fd);
               std::string build = sfield(body, "build");
               if (build.empty() && builds.size() == 1) build = builds[0];
               bool known = false;
               for (auto& b : builds)
                 if (b == build) known = true;
               if (builds.empty()) {
                 err(res, 404,
                     tr("в manifest-anorthite.json нет сборок — ассет появится "
                        "с релизом"));
                 return;
               }
               if (!known) {
                 err(res, 404, tr("в manifest-anorthite.json нет сборки «") +
                                   build + "»");
                 return;
               }
               // Бронь в HTTP-потоке до проверок занятости: свой резидент
               // держит файлы движка — 409 атомарен с бронёй. llama-резиденты
               // не проверяются — их файлы установка не трогает.
               std::string gate_err;
               engine::GateTicket gate;
               if (!gate.acquire(engine::GateTicket::Kind::Install, gate_err)) {
                 const nlohmann::json rj = family_rt::resident_json(fd);
                 const std::string st = rj.value("state", "");
                 // Спящий (Asleep) и будящийся (Waking) — живые резиденты
                 // (Д4): их процесс держит файлы движка так же, как Loaded.
                 if (st == "Loaded" || st == "Loading" || st == "Asleep" ||
                     st == "Waking") {
                   err(res, 409, tr("сначала выгрузите модель «") +
                                       rj.value("model", "") +
                                       tr("» — установке нужен свободный движок"));
                   return;
                 }
                 err(res, 409, tr(gate_err.c_str()));
                 return;
               }
               {
                 const nlohmann::json rj = family_rt::resident_json(fd);
                 const std::string st = rj.value("state", "");
                 if (st == "Loaded" || st == "Loading" || st == "Asleep" ||
                     st == "Waking") {
                   gate.release();
                   err(res, 409, tr("сначала выгрузите модель «") +
                                       rj.value("model", "") +
                                       tr("» — установке нужен свободный движок"));
                   return;
                 }
               }
               std::thread([fd, build, t = std::move(gate)]() mutable {
                 std::string e;
                 family_rt::install(fd, build, e, std::move(t));
               }).detach();
               json(res, {{"state", "downloading"}, {"build", build}}, 202);
             }));
  }

  // Сухая проба descriptor-семьи: POST /v0/engine/<семья>/probe
  // {"name"|"path", "context"?: целое, "settings"?: {ключ: значение}} —
  // план движка (memory.verdict/why, largest_context) без загрузки. Проба
  // считает след своего резидента свободным: загрузка остановит его перед
  // спавном, проба судит тот же мир. Ответ — план движка как есть.
  for (const family::FamilyDesc& f : family::all()) {
    if (f.impl != family::Impl::Descriptor || f.probe_arg.empty()) continue;
    svr.Post("/v0/engine/" + f.id + "/probe",
             auth_wrap([f](const httplib::Request& req, httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (non_string(body, "name", res)) return;
               if (non_string(body, "path", res)) return;
               if (non_string(body, "repo", res)) return;
               std::string model = sfield(body, "name");
               const std::string pth = sfield(body, "path");
               const std::string repo = sfield(body, "repo");
               if (non_string(body, "file", res)) return;
               const std::string file_sel = sfield(body, "file");
               std::string path;        // локальный пак (если скачан)
               std::string remote_file; // файл в репозитории для удалённой пробы
               const std::string ext = f.container.trunk_ext;
               if (!ext.empty() && pth.size() > ext.size() &&
                   pth.compare(pth.size() - ext.size(), ext.size(), ext) == 0) {
                 path = pth; // явный путь пака
               } else {
                 if (model.empty()) model = pth;
                 if (!model.empty()) path = family_rt::resolve_model(f, model);
               }
               if (path.empty() && !repo.empty()) {
                 // Репозиторий каталога → вариант пака. Пробуется ВСЁ:
                 // скачанный — по локальному файлу, нескачанный — удалённо
                 // (движок планирует по заголовку и служебным секциям, весы
                 // не читает: «plan works on a pack that holds only those
                 // ranges»). Явный «file» выбирает вариант, иначе —
                 // скачанный из нескольких или единственный.
                 nlohmann::json tree;
                 std::string terr;
                 if (!lh::dl::hf_tree(repo, tree, terr)) {
                   err(res, 400, terr);
                   return;
                 }
                 std::vector<std::pair<std::string, std::string>> vars; // file, stem
                 for (auto& g : tree) {
                   if (!g.is_object() || g.value("type", "") != "file") continue;
                   std::string p = g.value("path", "");
                   if (p.size() <= ext.size() ||
                       p.compare(p.size() - ext.size(), ext.size(), ext) != 0)
                     continue;
                   size_t slash = p.find_last_of('/');
                   std::string st = slash == std::string::npos ? p
                                                               : p.substr(slash + 1);
                   size_t dot = st.find_last_of('.');
                   if (dot != std::string::npos) st = st.substr(0, dot);
                   if (st.size() > 3 && st.compare(st.size() - 3, 3, "-01") == 0)
                     st.erase(st.size() - 3);
                   vars.push_back({p, st});
                 }
                 if (vars.empty()) {
                   err(res, 400, tr("в репозитории нет ") + ext);
                   return;
                 }
                 if (!file_sel.empty()) {
                   for (auto& [vf, vs] : vars)
                     if (vf == file_sel) {
                       remote_file = vf;
                       model = vs;
                       break;
                     }
                   if (remote_file.empty()) {
                     err(res, 400, tr("в репозитории нет файла «") + file_sel +
                                       "»");
                     return;
                   }
                 } else {
                   std::string local_path, local_stem;
                   int local_n = 0;
                   for (auto& [vf, vs] : vars) {
                     std::string lp = family_rt::resolve_model(f, vs);
                     if (!lp.empty()) {
                       ++local_n;
                       local_path = lp;
                       local_stem = vs;
                     }
                   }
                   if (local_n == 1) {
                     path = local_path;
                     model = local_stem;
                   } else if (vars.size() == 1) {
                     remote_file = vars[0].first;
                     model = vars[0].second;
                   } else {
                     std::string list;
                     for (auto& [vf, vs] : vars) {
                       if (!list.empty()) list += ", ";
                       list += vs;
                     }
                     err(res, 400, tr("в репозитории несколько ") + ext +
                                       tr(" — уточните «file»: ") + list);
                     return;
                   }
                 }
                 if (path.empty() && remote_file.empty()) {
                   err(res, 404, tr("в каталоге нет «") + model + "»");
                   return;
                 }
               }
               if (path.empty() && remote_file.empty() && model.empty() &&
                   pth.empty() && repo.empty()) {
                 err(res, 400, tr("укажите «name», «path» или «repo»"));
                 return;
               }
               if (path.empty() && remote_file.empty()) {
                 err(res, 404, tr("в каталоге нет «") + model + "»");
                 return;
               }
               family_rt::ProbeOpts opts;
               if (body.contains("context")) {
                 if (!body["context"].is_number_integer()) {
                   err(res, 400, tr("«context» — целое число"));
                   return;
                 }
                 opts.context = body["context"].get<long long>();
               }
               if (body.contains("settings")) {
                 if (!body["settings"].is_object()) {
                   err(res, 400, tr("«settings» — объект"));
                   return;
                 }
                 for (auto it = body["settings"].begin();
                      it != body["settings"].end(); ++it) {
                   if (!f.settings.count(it.key())) {
                     err(res, 400, tr("неизвестная настройка семьи «") + it.key() +
                                       "»");
                     return;
                   }
                   if (!it.value().is_string()) {
                     err(res, 400, tr("значение настройки «") + it.key() +
                                       tr("» — строка"));
                     return;
                   }
                   opts.settings[it.key()] = it.value().get<std::string>();
                 }
               }
               nlohmann::json plan;
               std::string perr;
               if (!remote_file.empty()) {
                 // Нескачанный вариант: заголовок и служебные секции —
                 // диапазонами HF, план — на разреженном временно́м паке.
                 if (!family_rt::probe_remote(f, repo, remote_file, opts, plan,
                                              perr)) {
                   err(res, 400, perr);
                   return;
                 }
               } else if (!family_rt::probe(f, path, opts, plan, perr)) {
                 err(res, 400, perr);
                 return;
               }
               json(res, plan);
             }));
    // Каталог паков с вариантами: ?repo= — один репозиторий (для экрана
    // «варианты»), без — весь каталог семьи.
    svr.Get("/v0/engine/" + f.id + "/catalog",
            auth_wrap([f](const httplib::Request& req, httplib::Response& res) {
              nlohmann::json cat = nlohmann::json::array();
              std::string cerr;
              auto one = [&](const std::string& repo, const std::string& label) {
                nlohmann::json tree;
                if (!fam_repo_tree(f.id + ":" + repo, repo, tree, cerr)) {
                  cerr = tr("дерево ") + repo + ": " + cerr;
                  return false;
                }
                nlohmann::json vars = nlohmann::json::array();
                const std::string& ext = f.container.trunk_ext;
                for (auto& g : tree) {
                  if (!g.is_object() || g.value("type", "") != "file") continue;
                  std::string p = g.value("path", "");
                  if (p.size() <= ext.size() ||
                      p.compare(p.size() - ext.size(), ext.size(), ext) != 0)
                    continue;
                  std::string stem = p;
                  size_t slash = stem.find_last_of('/');
                  if (slash != std::string::npos) stem = stem.substr(slash + 1);
                  size_t dot = stem.find_last_of('.');
                  if (dot != std::string::npos) stem = stem.substr(0, dot);
                  if (stem.size() > 3 &&
                      stem.compare(stem.size() - 3, 3, "-01") == 0)
                    stem.erase(stem.size() - 3);
                  const std::string pack =
                      family_rt::resolve_model(f, stem);
                  nlohmann::json var = {{"file", p},
                                        {"stem", stem},
                                        {"size", lh::size_of(g)},
                                        {"downloaded", !pack.empty()}};
                  // Карточка семьи: факты заголовка скачанного пака (те же,
                  // что у gguf-моделей — слои, натуральный контекст, эксперты
                  // на токен). Нескачанный вариант остаётся без фактов:
                  // заголовок на диске не живёт.
                  if (!pack.empty()) {
                    modelfacts::Facts fcts;
                    std::string ferr;
                    if (modelfacts::facts_for(pack, fcts, ferr) && fcts.ok)
                      var["facts"] = {
                          {"layers", fcts.layers},
                          {"ctx_native", fcts.ctx_native},
                          {"experts", fcts.experts},
                          {"expert_used", fcts.expert_used},
                          {"arch", fcts.arch},
                          {"full_attn_interval", fcts.full_attn_interval}};
                  }
                  vars.push_back(std::move(var));
                }
                if (vars.empty()) return true; // стволов нет — репо без паков
                cat.push_back({{"repo", repo}, {"label", label},
                               {"variants", std::move(vars)}});
                return true;
              };
              const std::string want =
                  req.has_param("repo") ? req.get_param_value("repo") : "";
              for (auto& e : f.catalog) {
                if (!want.empty() && e.repo != want) continue;
                if (!one(e.repo, e.label)) {
                  err(res, 502, cerr);
                  return;
                }
                if (!want.empty()) break;
              }
              if (!want.empty() && cat.empty()) {
                err(res, 404, tr("в каталоге нет «") + want + "»");
                return;
              }
              json(res, {{"family", f.id}, {"catalog", std::move(cat)}});
            }));
  }

  // Lending VRAM descriptor-семьи: POST /v0/engine/<семья>/vram
  // {"reserve_mib": N|null} — резерв свободной VRAM, который движок держит,
  // жимя сегментированный кэш экспертов (нужен --vram-elastic, иначе
  // движок отказывает сам). null — вернуть стартовый резерв. Резидент спал
  // — движок применит резерв на будке. Ответ ребёнка — как есть
  // (200 / 202 pending / 400); мусор в теле и отсутствие резидента судим
  // до него.
  for (const family::FamilyDesc& f : family::all()) {
    if (f.impl != family::Impl::Descriptor) continue;
    svr.Post("/v0/engine/" + f.id + "/vram",
             auth_wrap([f](const httplib::Request& req, httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (!body.contains("reserve_mib")) {
                 err(res, 400, tr("в теле нет reserve_mib"));
                 return;
               }
               const auto& rv = body["reserve_mib"];
               long long val = 0;
               bool has_val = false;
               if (rv.is_null()) {
                 has_val = false;
               } else if (rv.is_number_integer()) {
                 val = rv.get<long long>();
                 if (val < 0 || val > (1ll << 30)) {
                   err(res, 400, tr("reserve_mib — целое 0…1073741824 или null"));
                   return;
                 }
                 has_val = true;
               } else {
                 err(res, 400, tr("reserve_mib — целое 0…1073741824 или null"));
                 return;
               }
               if (!family_rt::installed(f)) {
                 err(res, 400, tr("движок «") + f.id +
                         tr("» не установлен — установите: lhctl engine install ") +
                         f.id);
                 return;
               }
               std::string rerr, resp;
               const int code = family_rt::vram_reserve(
                   f, has_val ? &val : nullptr, 0, resp, rerr);
               if (code == 0) {
                 err(res, 502, rerr.empty()
                                   ? tr("ребёнок не отвечает")
                                   : rerr);
                 return;
               }
               if (code >= 400 && resp.empty()) {
                 err(res, code >= 500 ? 502 : 400, rerr);
                 return;
               }
               res.status = code;
               res.set_content(resp, "application/json");
             }));
  }

  // Будка descriptor-семьи: POST /v0/engine/<семья>/wake — поднять спящего
  // явно (обычно будка происходит сама по запросу к модели с префиксом).
  // Долгая операция (движок восстанавливает VRAM): клиенту — терпеливый
  // таймаут чтения.
  for (const family::FamilyDesc& f : family::all()) {
    if (f.impl != family::Impl::Descriptor) continue;
    svr.Post("/v0/engine/" + f.id + "/wake",
             auth_wrap([f](const httplib::Request&, httplib::Response& res) {
               std::string werr;
               if (!family_rt::wake(f, werr)) {
                 err(res, werr.find("не спит") != std::string::npos ? 400 : 503,
                     werr);
                 return;
               }
               json(res, {{"family", f.id}, {"state", "loaded"}});
             }));
  }

  // Настройка descriptor-семьи: POST /v0/models/family-setting
  // {"name"|"path", "key": "<настройка дескриптора>", "value": "..." } —
  // пустое value убирает ключ (умолчание дескриптора/пака). Примеры ключей
  // basalt: kv, kv-resident, spec, drafter, resident-budget-gib,
  // expert-cache, vram-reserve-mib, reasoning-effort (thinking — тот же
  // механизм по POST /v0/models/thinking).
  svr.Post("/v0/models/family-setting",
           auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "name", res)) return;
             if (non_string(body, "path", res)) return;
             if (non_string(body, "key", res)) return;
             const std::string key = sfield(body, "key");
             const std::string value = sfield(body, "value");
             std::string model = sfield(body, "name");
             const std::string pth = sfield(body, "path");
             if (model.empty()) model = pth;
             if (model.empty()) {
               err(res, 400, tr("укажите «name» или «path»"));
               return;
             }
             family::FamilyDesc fam;
             bool is_fam = false;
             std::string path;
             if (pth.size() > 7 && pth.compare(pth.size() - 7, 7, ".basalt") == 0) {
               fam = family::anorthite_desc();
               is_fam = true;
               path = pth;
             }
             if (!is_fam && !model.empty())
               for (auto& fd : family::all())
                 if (fd.impl == family::Impl::Descriptor &&
                     (fd.settings.count(key) || key == "extra-args")) {
                   if (!fd.id_prefix.empty() && model.rfind(fd.id_prefix, 0) == 0)
                     path = family_rt::resolve_model(fd, model);
                   else if (path.empty())
                     path = family_rt::resolve_model(fd, model);
                   if (!path.empty()) {
                     fam = fd;
                     is_fam = true;
                     break;
                   }
                 }
             if (!is_fam) {
               err(res, 404, tr("модель или настройка «") + key +
                                  tr("» не относятся к descriptor-семьям"));
               return;
             }
             // Vision — по фактам пака: заявлена семье, но живёт только у
             // паков с vision-частями (панель и V гейтятся тем же фактом);
             // невизионному паку движок и так отказал бы при загрузке.
             if (key == "vision" && !value.empty()) {
               modelfacts::Facts vf;
               std::string verr;
               if (modelfacts::facts_for(path, vf, verr) && !vf.vision) {
                 err(res, 400, tr("у пака нет vision-частей — флаг --vision "
                                  "не задаётся"));
                 return;
               }
             }
             auto it = fam.settings.find(key);
             if (it == fam.settings.end() && key != "extra-args") {
               err(res, 404, tr("у семьи «") + fam.id + tr("» нет настройки «") +
                                  key + "»");
               return;
             }
             if (!value.empty() && it != fam.settings.end()) {
               // Валидация по правилу дескриптора — та же, что на спавне;
               // extra-args — свободный текст, живёт вне таблицы настроек.
               const std::string& rule = it->second.rule;
               if (!family::setting_value_ok(rule, value)) {
                 err(res, 400, tr("значение «") + value + tr("» вне правила «") +
                                    rule + "»");
                 return;
               }
             }
             std::string werr;
             if (!sup::set_family_setting(path, key, value, werr)) {
               err(res, 500, werr);
               return;
             }
             json(res, {{"family", fam.id}, {"key", key},
                        {"value", value.empty() ? nlohmann::json(nullptr)
                                                : nlohmann::json(value)},
                        {"applied", "при следующей загрузке"}});
           }));

  // ---- скачивание моделей ---------------------------------------------------

  svr.Get("/v0/pull", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            json(res, nlohmann::json::parse(pull::status_json()));
          }));

  // Короткие имена для /v0/pull (qwen3, gemma-4…): репозиторий известен,
  // квант под карту выбирает каталог. Список курируемый — см. catalog_alias.h.
  svr.Get("/v0/aliases", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            nlohmann::json arr = nlohmann::json::array();
            for (const lh::alias::Entry& e : lh::alias::kAll)
              arr.push_back({{"name", e.name}, {"repo", e.repo}, {"note", e.note}});
            json(res, {{"aliases", arr}});
          }));

  svr.Post("/v0/pull", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "repo", res)) return;
             if (non_string(body, "file", res)) return;
             if (non_string(body, "kind", res)) return;
             std::string repo = sfield(body, "repo");
             std::string file = sfield(body, "file");
             const std::string kind = sfield(body, "kind").empty()
                                          ? "llm"
                                          : sfield(body, "kind");
             if (kind != "llm" && kind != "image" && kind != "anorthite") {
               err(res, 400, tr("kind — «llm» или «image», а не «") + kind + "»");
               return;
             }
             if (repo.empty()) { err(res, 400, tr("укажите \"repo\": \"org/repo\"")); return; }
             // Смета до старта (dry_run) и companions — опциональные поля;
             // мусорный тип поля — честный 400, а не молчаливое «как будто нет».
             if (body.contains("dry_run") && !body["dry_run"].is_boolean()) {
               err(res, 400, tr("dry_run — boolean"));
               return;
             }
             const bool dry = body.contains("dry_run") && body["dry_run"].get<bool>();
             std::string comp = "auto";
             if (body.contains("companions")) {
               if (!body["companions"].is_string()) {
                 err(res, 400, tr("companions — строка «auto» или «off»"));
                 return;
               }
               comp = body["companions"].get<std::string>();
               if (comp != "auto" && comp != "off") {
                 err(res, 400, tr("companions — «auto» или «off», а не «") + comp + "»");
                 return;
               }
             }
             if (kind == "image" && comp == "off") {
               err(res, 400,
                   tr("для kind=image слоты обязательны — companions не применяется"));
               return;
             }
             if (dry) {
               // Смета: синхронный ответ без 202 — single-flight не
               // занимается и состояние не пишется, работает и во время
               // идущего скачивания; ошибки плана — 400 с причиной.
               pull::PlanResult plan;
               std::string de;
               if (!pull::dry_run(repo, file, kind, comp == "auto", plan, de)) {
                 err(res, 400, de);
                 return;
               }
               res.set_content(pull::plan_json(plan), "application/json");
               return;
             }
             std::string e;
             if (kind == "image") {
               // Художник: имя каталога или репо-конвенция; раскладку задаёт
               // рецепт — файловый фильтр тут не имеет смысла.
               if (!file.empty()) {
                 err(res, 400, tr("для kind=image «file» не нужен — раскладку задаёт рецепт"));
                 return;
               }
               if (!pull::start_image(repo, e)) { err(res, pull::busy() ? 409 : 400, e); return; }
             } else if (kind == "anorthite") {
               // Пак descriptor-семьи: family_worker (план «контейнер+части»),
               // НЕ llama-ветка — kind=anorthite уходит в build_family_plan
               // и честно умирал «под фильтр файлов нет».
               if (!pull::start_family(repo, file, e)) { err(res, pull::busy() ? 409 : 400, e); return; }
             } else if (!pull::start(repo, file, e, pull::PullOpts{comp == "auto"})) {
               err(res, pull::busy() ? 409 : 400, e);
               return;
             }
             json(res, {{"state", "resolving"}, {"kind", kind}, {"repo", repo}}, 202);
           }));

  // Штатная остановка идущего скачивания: curl глушится, .part остаётся
  // для докачки (повторный pull продолжает с места останова).
  svr.Delete("/v0/pull", auth_wrap([](const httplib::Request&, httplib::Response& res) {
             std::string e;
             if (!pull::cancel(e)) { err(res, 400, tr(e.c_str())); return; }
             json(res, {{"state", "stopping"}}, 200);
           }));

  // ---- каталог HuggingFace ----------------------------------------------------

  svr.Get("/v0/catalog/search", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
            std::string e;
            int limit = 24;
            try {
              limit = std::stoi(req.get_param_value("limit"));
            } catch (...) {}
            std::string out = catalog::search_json(req.get_param_value("q"), limit, e);
            if (!e.empty()) { err(res, 502, e); return; }
            res.set_content(out, "application/json");
          }));

  svr.Get("/v0/catalog/model", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
            std::string e;
            std::string repo = req.get_param_value("repo");
            if (repo.empty()) { err(res, 400, tr("укажите \"repo\": org/repo")); return; }
            // Переопределения модели, если репо уже скачан: светофор судит ту
            // загрузку, которая поедет с секцией (ручной ctx/cache-type/ubatch).
            catalog::FitOv ov;
            {
              const std::string prefix =
                  config::models_dir_resolved(config::current()) + "/" + repo + "/";
              const sup::CatalogOv co = sup::catalog_overrides_for(prefix);
              ov.ctx = co.ctx;
              ov.ubatch = co.ubatch;
              ov.cache_type = co.cache_type;
            }
            std::string out = catalog::detail_json(repo, e, ov);
            if (!e.empty()) { err(res, e.find("401") != std::string::npos ? 404 : 502, e); return; }
            res.set_content(out, "application/json");
          }));

  // ---- именованные токены /v1 (SQLite-БД) -------------------------------------

  svr.Get("/v0/tokens", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            json(res, {{"tokens", lh::tokens::list()}});
          }));

  svr.Post("/v0/tokens", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
              auto body = body_json(req, res, true);
              if (body.is_null()) return;
              if (non_string(body, "name", res)) return;
              std::string name = sfield(body, "name");
              std::string token, e;
              if (!lh::tokens::add(name, token, e)) { err(res, 400, e); return; }
              json(res, {{"name", name}, {"token", token}});
            }));

  svr.Delete("/v0/tokens", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
               auto body = body_json(req, res, true);
               if (body.is_null()) return;
               if (non_string(body, "name", res)) return;
               std::string e;
               if (!lh::tokens::remove(sfield(body, "name"), e)) { err(res, 404, e); return; }
               json(res, {{"revoked", sfield(body, "name")}});
             }));

  // ---- замер движков ----------------------------------------------------------

  svr.Get("/v0/bench", auth_wrap([](const httplib::Request&, httplib::Response& res) {
           json(res, nlohmann::json::parse(bench::status_json()));
         }));

  svr.Post("/v0/bench", auth_wrap([](const httplib::Request& req, httplib::Response& res) {
             auto body = body_json(req, res, true);
             if (body.is_null()) return;
             if (non_string(body, "path", res)) return;
             std::string path = sfield(body, "path");
             std::string e;
             if (!bench::start(path, e)) { err(res, bench::busy() ? 409 : 400, e); return; }
             json(res, {{"state", "running"}}, 202);
           }));

  svr.Get("/v0/credentials", auth_wrap([](const httplib::Request&, httplib::Response& res) {
            config::Config cfg = config::current();
            json(res, {
              {"openai_base_url", "http://127.0.0.1:" + std::to_string(cfg.openai_port) + "/v1"},
              // Порт отдельно: дашборд строит базу от хоста адресной строки
              // (127.0.0.1 в base_url — взгляд сервера, чужому браузеру он
              // показывает его собственный localhost).
              {"openai_port", cfg.openai_port},
              {"api_key", config::client_token()},
              {"auth_required", cfg.openai_auth},
            });
          }));

  svr.Post("/v0/quit", auth_wrap([](const httplib::Request&, httplib::Response& res) {
             json(res, {{"bye", true}});
             lh::quit::request();
           }));
}

} // namespace

namespace {
std::shared_ptr<httplib::Server> g_svr;
std::thread g_thr;
} // namespace

bool start(int port) {
  g_svr = std::make_shared<httplib::Server>();
  auto svr = g_svr;
  // Пул воркеров по умолчанию = hardware_concurrency−1: одно длинное
  // (задержанное read-таймаутом) соединение снимает с обслуживания весь
  // control API локальным хулиганом. Явный пул шире дефолта.
  svr->new_task_queue = [] { return new httplib::ThreadPool(64); };
  svr->set_payload_max_length(1024 * 1024);
  // Контрольный API — короткие запросы/ответы, никакого стрима: лимиты
  // строгие, локальный хулиган не вешает потоки вечным чтением.
  svr->set_read_timeout(30, 0);
  svr->set_write_timeout(60, 0);
  setup_routes(*svr);

  // Результат bind — наружу, синхронно: занятый порт не должен оставлять
  // полуживой демон (процесс жив, control мёртв) — старт обязан отказать.
  std::promise<bool> bound;
  g_thr = std::thread([svr, port, &bound]() {
    if (!svr->bind_to_port("127.0.0.1", port)) {
      logf("control: порт %d занят — control API не поднят", port);
      bound.set_value(false);
      return;
    }
    logf("control: слушаю 127.0.0.1:%d", port);
    bound.set_value(true);
    svr->listen_after_bind();
  });
  return bound.get_future().get();
}

void stop() {
  if (g_svr) g_svr->stop();
  if (g_thr.joinable()) g_thr.join();
  g_svr.reset();
}

} // namespace lh::control
