// Контур «planner: auto» без демона: датасет пар (потолки размера,
// fail-closed), ridge-обучатель (критерии выпуска, экспорт в planner.model
// и обратная загрузка planner_ml), живое окно MAE, состояние цикла.
// LH_DATA_DIR ставит себе сам (mkdtemp) — прямой запуск бинарника не трогает
// рабочий каталог демона.
#include "planner_auto.h"
#include "planner_ml.h"
#include "planner_train.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace lh;

static void write_raw(const std::string& path, const std::string& s) {
  std::ofstream f(path);
  f << s;
}

static planner_pairs::Pair make_pair(const std::string& id,
                                     const std::string& form, int ctx,
                                     bool kv_q8, long long analytic_mib,
                                     long long ml_mib) {
  planner_pairs::Pair p;
  p.id = id;
  p.eng = "b13411";
  p.form = form;
  p.ctx = ctx;
  gguf::Meta meta;
  meta.n_layers = 32;
  meta.n_embd = 2048;
  meta.n_head = 16;
  meta.n_head_kv = 8;
  meta.n_experts = 64;
  p.x = planner_train::corrector_features(
      meta, (uint64_t)(analytic_mib * 4) << 20, (uint64_t)(analytic_mib) << 20,
      0, kv_q8 ? 2048 : 0, (int64_t)analytic_mib << 20, (uint32_t)ctx,
      1.05, kv_q8, false, 0);
  p.analytic_mib = analytic_mib;
  p.ml_mib = ml_mib;
  // Честно обучаемая связь: ln(факт) = 0.25·ln1p(аналитика) + 5 + 0.3·q8.
  const double f = std::exp(0.25 * std::log1p(double(analytic_mib)) + 5.0 +
                            (kv_q8 ? 0.3 : 0.0));
  p.fact_mib = (long long)std::lround(f);
  return p;
}

int main() {
  char tmpl[] = "/tmp/lh-planner-train-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  setenv("LH_DATA_DIR", dir, 1);

  // ---- единая точка признаков ------------------------------------------------
  assert(planner_train::feature_names().size() == 16);
  {
    gguf::Meta meta;
    meta.n_layers = 32;
    meta.n_embd = 2048;
    meta.n_head = 16;
    meta.n_head_kv = 8;
    meta.n_embd_head_k = 0; // запас: head_dim = n_embd/n_head = 128 → признак 1.0
    meta.n_experts = 64;
    const auto x = planner_train::corrector_features(
        meta, 2ull << 30, 1ull << 30, 0, 512, 3584ll << 20, 65536,
        1.05, true, true, 8);
    assert(x.size() == 16);
    assert(std::fabs(x[0] - std::log1p(2048.0)) < 1e-9);  // веса в МиБ
    assert(std::fabs(x[1] - std::log1p(1024.0)) < 1e-9);  // KV
    assert(std::fabs(x[3] - std::log1p(512.0)) < 1e-9);   // арена = грант
    assert(std::fabs(x[4] - std::log1p(3584.0)) < 1e-9);  // аналитика в МиБ
    assert(std::fabs(x[5] - std::log(65536.0)) < 1e-9);
    assert(x[7] == 1.0 && x[8] == 1.0);
    assert(std::fabs(x[9] - 8.0 / 32.0) < 1e-9);
    assert(std::fabs(x[10] - std::log1p(512.0)) < 1e-9);  // кэш = тот же грант
    assert(x[11] == 32.0);
    assert(std::fabs(x[12] - 2.0) < 1e-9);                // emb/1024
    assert(std::fabs(x[13] - 1.0) < 1e-9);                // kv-головы/8
    assert(std::fabs(x[14] - 1.0) < 1e-9);                // head_dim/128 (запас)
    assert(std::fabs(x[15] - 64.0 / 256.0) < 1e-9);
    // Явный head_dim сильнее запаса.
    meta.n_embd_head_k = 256;
    const auto x2 = planner_train::corrector_features(
        meta, 0, 0, 0, 0, 0, 4096, 0.0, false, false, 0);
    assert(std::fabs(x2[14] - 2.0) < 1e-9);
  }

  // ---- датасет: roundtrip, потолки, fail-closed ------------------------------
  {
    std::string err;
    auto empty = planner_pairs::load(err);
    assert(err.empty() && empty.empty());
  }
  planner_pairs::Pair a = make_pair("m1", "moe_gpu+q8", 8192, true, 500, 0);
  a.date = 100;
  std::string err;
  assert(planner_pairs::append(a, err));
  auto one = planner_pairs::load(err);
  assert(err.empty() && one.size() == 1 && one[0].id == "m1");
  assert(one[0].fact_mib > 0 && one[0].x.size() == 16);
  assert(of_engine(one, "b13411").size() == 1);
  assert(of_engine(one, "b99999").empty()); // чужой релиз не применяется

  // Повторы одной формы: свежие вытесняют старейших своих, потолок 4.
  for (int i = 0; i < 6; ++i) {
    planner_pairs::Pair r = make_pair("m1", "moe_gpu+q8", 8192, true, 500 + i, 0);
    r.date = 200 + i;
    assert(planner_pairs::append(r, err));
  }
  {
    auto v = planner_pairs::load(err);
    assert(err.empty() && v.size() == 4);
    assert(v.front().date == 202 && v.back().date == 205); // старейший вытеснен
  }

  // Глобальный потолок: 520 разных форм — осталось ровно kMaxPairs, старейшие
  // вытеснены.
  for (int i = 0; i < 520; ++i) {
    planner_pairs::Pair r =
        make_pair("m" + std::to_string(i), "form" + std::to_string(i),
                  4096 + i, i % 2 == 0, 300 + (i % 40) * 100, 0);
    r.date = 1000 + i;
    assert(planner_pairs::append(r, err));
  }
  {
    auto v = planner_pairs::load(err);
    assert(err.empty());
    assert(v.size() == planner_pairs::kMaxPairs);
    assert(v.front().date > 1000); // вытеснение с головы
  }

  // Битый файл: чтение честно отказывает, запись его не затирает.
  write_raw(planner_pairs::path(), "{ не json ");
  {
    std::string e2;
    auto v = planner_pairs::load(e2);
    assert(!e2.empty() && v.empty());
    planner_pairs::Pair r = make_pair("mx", "f", 4096, false, 400, 0);
    assert(!planner_pairs::append(r, e2)); // fail-closed: битое не перезаписываем
  }
  {
    const std::string raw_before = lh::read_small_file(planner_pairs::path());
    assert(raw_before == "{ не json"); // read_small_file снимает хвостовые пробелы
  }
  // Чужая версия — тоже отказ.
  write_raw(planner_pairs::path(), R"({"v": 99, "pairs": []})");
  {
    std::string e2;
    assert(planner_pairs::load(e2).empty() && !e2.empty());
  }
  // Без поля v — тоже отказ (fail-closed).
  write_raw(planner_pairs::path(), R"({"pairs": []})");
  {
    std::string e2;
    assert(planner_pairs::load(e2).empty() && !e2.empty());
  }
  // Несовпадение типов (не объект в pairs / строка вместо числа) — отказ без
  // исключения наружу (поток-обучатель не падает).
  write_raw(planner_pairs::path(), R"({"v": 1, "pairs": [42]})");
  {
    std::string e2;
    auto v = planner_pairs::load(e2);
    assert(v.empty() && e2.empty()); // не-объект — запись пропускается
  }
  write_raw(planner_pairs::path(), R"({"v": 1, "pairs": [{"date": "x"}]})");
  {
    std::string e2;
    auto v = planner_pairs::load(e2);
    assert(v.empty() && !e2.empty()); // битая запись — ошибка загрузки
  }

  // ---- обучатель: критерии выпуска -------------------------------------------
  auto dataset = [](int n_pairs, int forms, bool learnable) {
    std::vector<planner_pairs::Pair> v;
    for (int i = 0; i < n_pairs; ++i) {
      const std::string form = "f" + std::to_string(i % forms);
      const bool kv_q8 = (i / forms) % 2 == 0;
      planner_pairs::Pair p =
          make_pair("m" + std::to_string(i % 5), form, 8192 + (i % 7) * 8192,
                    kv_q8, 300 + (i % 20) * 150, 0);
      if (!learnable) p.fact_mib = p.analytic_mib; // сигнала нет
      p.date = 100 + i;
      v.push_back(p);
    }
    return v;
  };

  { // мало пар
    auto r = planner_train::train(dataset(20, 8, true));
    assert(!r.ok && r.err.find("пар") != std::string::npos);
  }
  { // мало форм
    auto r = planner_train::train(dataset(40, 3, true));
    assert(!r.ok && r.err.find("форм") != std::string::npos);
  }
  { // сигнала нет: корректор не лучше аналитики — выпуск закрыт
    auto r = planner_train::train(dataset(48, 8, false));
    assert(!r.ok && r.err.find("holdout") != std::string::npos);
  }
  { // честные данные: выпуск, модель читается и предсказывает
    auto data = dataset(48, 8, true);
    auto r = planner_train::train(data);
    assert(r.ok);
    assert(r.hold_n >= planner_train::kMinHoldout);
    assert(r.forms >= planner_train::kMinForms);
    assert(r.holdout_mae < 0.5 * r.base_mae); // критерий ROADMAP
    assert(r.model["version"] == 1);
    assert(r.model["kind"] == "overhead-residual");
    assert(r.model["features"].size() == 16);
    assert(r.model["weights"].size() == 16);
    // Экспорт + загрузка инференсом: прогноз близок к факту обученных точек.
    const std::string model_path = std::string(dir) + "/planner.model";
    assert(planner_train::write_model(model_path, r.model, "b13411", err));
    planner_ml::Model m;
    assert(m.load(model_path, "b13411"));
    assert(m.ready());
    for (int i = 0; i < 6; ++i) {
      const double pred = m.predict(data[i].x);
      assert(std::fabs(std::log(pred) - std::log(double(data[i].fact_mib))) <
             0.35); // ln-ошибка прогноза
    }
    // Чужой релиз модель не применяется (поле engine вписано).
    planner_ml::Model m2;
    assert(!m2.load(model_path, "b99999"));
  }

  // ---- живое окно MAE --------------------------------------------------------
  {
    std::vector<planner_pairs::Pair> v;
    for (int i = 0; i < 4; ++i) { // слишком мало исправленных — не судим
      planner_pairs::Pair p = make_pair("m", "f", 4096 + i, true, 600, 700);
      v.push_back(p);
    }
    auto lm = planner_train::live_mae(v);
    assert(!lm.judge);
    for (int i = 0; i < 6; ++i) { // корректор хорош, аналитика мимо
      planner_pairs::Pair p = make_pair("m", "f", 8192 + i, true, 2000, 500);
      p.fact_mib = 480;
      v.push_back(p);
    }
    lm = planner_train::live_mae(v);
    assert(lm.judge && lm.n == planner_train::kMaeWindow);
    assert(lm.ml < lm.base); // не откатываем
    for (int i = 0; i < 6; ++i) { // корректор разошёлся, аналитика точна
      planner_pairs::Pair p = make_pair("m", "g", 12288 + i, false, 500, 2400);
      p.fact_mib = 520;
      p.analytic_mib = 510;
      v.push_back(p);
    }
    lm = planner_train::live_mae(v);
    assert(lm.judge && lm.ml > lm.base); // приговор откату
  }

  // ---- состояние цикла -------------------------------------------------------
  {
    std::string e2;
    planner_auto::State st = planner_auto::load(e2);
    assert(e2.empty() && st.phase == "collecting" && st.eng.empty());
    assert(!planner_auto::corrector_active(st, "b13411"));
    st.phase = "active";
    st.eng = "b13411";
    st.pairs = 42;
    st.forms = 9;
    st.holdout_mae = 300;
    st.base_mae = 900;
    st.reason = "holdout MAE 300 против аналитики 900";
    assert(planner_auto::save(st, e2));
    planner_auto::State back = planner_auto::load(e2);
    assert(e2.empty());
    assert(back.phase == "active" && back.eng == "b13411");
    assert(back.pairs == 42 && back.forms == 9);
    assert(std::fabs(back.holdout_mae - 300.0) < 1e-9);
    assert(back.reason == st.reason);
    assert(planner_auto::corrector_active(back, "b13411"));
    assert(!planner_auto::corrector_active(back, "b99999")); // чужой пин
    back.phase = "rollback";
    assert(!planner_auto::corrector_active(back, "b13411")); // откат — фаза
  }
  // Битое состояние — отказ без перезаписи (план считает корректор выключенным).
  write_raw(planner_auto::path(), "мусор");
  {
    std::string e2;
    assert(planner_auto::load(e2).phase == "collecting");
    assert(!e2.empty());
  }
  // Несовпадение типов в поле состояния — отказ, не исключение.
  write_raw(planner_auto::path(), R"({"v": 1, "phase": 1})");
  {
    std::string e2;
    assert(planner_auto::load(e2).phase == "collecting");
    assert(!e2.empty());
  }

  // Каталог — целиком: std::remove не снимал непустой, и каждый прогон
  // оставлял в /tmp свой lh-planner-train-test-*.
  std::filesystem::remove_all(dir);
  return 0;
}
