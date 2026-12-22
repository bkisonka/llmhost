// Обучатель корректора остатка — ridge в закрытой форме поверх пар
// planner_pairs.json. Контур «planner: auto» (ROADMAP): демон сам обучает
// в простое, сам решает выпуск по критериям и сам откатывается при
// деградации живого MAE. Без python и cron: 16×16 нормальные уравнения
// решаются Гауссом, обучение на сотнях пар — миллисекунды.
//
// Конвенции совпадают с офлайн-фиттером bench/fit_residual.py (экспортёр
// planner.model до контура auto): цель — ln(надбавка МиБ), стандартизация —
// сырые mean/std полного набора, λ = 0.5 на диагонали, инференс planner_ml
// возвращает exp(прогноза). Экспортируемая модель — дообученная на ВСЕХ
// парах; holdout-метрики решения считаются на отложенной четверти.
#pragma once
#include "gguf.h"
#include "planner_ml.h"
#include "planner_pairs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

namespace lh::planner_train {

// Порядок признаков — единый контракт инференса (sup_plan), датасета
// (planner_pairs) и офлайн-экспортёра; менять хвостом вместе со всеми.
inline const std::vector<std::string>& feature_names() {
  static const std::vector<std::string> kNames = {
      "ln_weights",           "ln_kv_analytic", "ln_state",
      "ln_arena",             "ln_overhead_analytic", "ln_ctx",
      "ngl_frac",             "kv_q8",          "exps_cpu",
      "ncmoe_frac",           "ln_cache",       "layers",
      "emb_k",                "kv_heads_e",     "head_dim",
      "experts_k"};
  return kNames;
}

// Признак-вектор корректора — ЕДИНАЯ точка: план строит им прогноз
// (sup_plan, plan_for), датасет — пары (sup_plan, record_profile). Схождение
// обеих сторон здесь, а не в двух рукописных векторах, — иначе обучение
// судит другой вектор, чем инференс. Размеры — в байтах, как их отдаёт
// fit::estimate; арена кэша MoE и грант кэша — одно число (два признака
// повторяют его, как офлайн-фиттер).
inline std::vector<double> corrector_features(
    const gguf::Meta& meta, uint64_t gpu_weights, uint64_t kv_bytes,
    uint64_t state_bytes, int moe_cache_mib, int64_t analytic_bytes,
    uint32_t ctx, double ngl_frac, bool kv_q8, bool exps_cpu, int ncmoe) {
  // Делитель на голых «|| 1»: в C++ это bool (16 || 1 → 1) — прежняя
  // проводка инференса делила ncmoe и запас head_dim на единицу, а не на
  // число слоёв/голов, и вектор уходил от обучающего распределения
  // (ncmoe_frac — сырой счёт вместо доли). Делитель — ternary.
  const double layers = meta.n_layers ? double(meta.n_layers) : 1.0;
  const uint64_t w_mib = gpu_weights >> 20;
  return {
      std::log1p(double(w_mib)),
      std::log1p(double(kv_bytes >> 20)),
      std::log1p(double(state_bytes >> 20)),
      std::log1p(double(moe_cache_mib)),
      std::log1p(double(analytic_bytes >> 20)),
      std::log(double(ctx ? ctx : 1)),
      ngl_frac,
      kv_q8 ? 1.0 : 0.0,
      exps_cpu ? 1.0 : 0.0,
      double(ncmoe) / layers,
      std::log1p(double(moe_cache_mib)),
      double(meta.n_layers),
      double(meta.n_embd) / 1024.0,
      double(meta.n_head_kv) / 8.0,
      double(meta.n_embd_head_k ? meta.n_embd_head_k
                                : meta.n_embd /
                                      (meta.n_head ? double(meta.n_head) : 1.0)) /
          128.0,
      double(meta.n_experts) / 256.0,
  };
}

// ---- критерии и окно --------------------------------------------------------
constexpr size_t kMinPairs = 30;    // пар текущего релиза
constexpr size_t kMinForms = 8;     // разных форм (подпись без контекста)
constexpr size_t kMinHoldout = 6;   // отложенных пар — иначе метрика шума
constexpr double kGradRatio = 0.5;  // holdout MAE ≤ половины ошибки аналитики
constexpr double kRidgeLam = 0.5;   // как офлайн-фиттер
constexpr size_t kMaeWindow = 10;   // «последние ~10 загрузок» ROADMAP
constexpr size_t kMaeJudge = 5;     // меньше исправленных загрузок — не судим

// Итог живого окна: исправленные загрузки (ml_mib > 0) из последних
// kMaeWindow; MAE корректора против MAE аналитики на том же окне.
struct LiveMae {
  bool judge = false;  // пар достаточно для приговора
  double ml = 0, base = 0;
  size_t n = 0;
};
inline LiveMae live_mae(const std::vector<planner_pairs::Pair>& pairs,
                        long long since = 0) {
  LiveMae out;
  std::vector<const planner_pairs::Pair*> win;
  for (auto it = pairs.rbegin();
       it != pairs.rend() && win.size() < kMaeWindow; ++it)
    if (it->ml_mib > 0 && it->date >= since) win.push_back(&*it);
  if (win.size() < kMaeJudge) return out;
  double ml_sum = 0, base_sum = 0;
  for (auto* p : win) {
    ml_sum += std::llabs(p->ml_mib - p->fact_mib);
    base_sum += std::llabs(p->analytic_mib - p->fact_mib);
  }
  out.n = win.size();
  out.ml = ml_sum / win.size();
  out.base = base_sum / win.size();
  out.judge = true;
  return out;
}

// ---- ridge ------------------------------------------------------------------
// (XᵀX + λI)w = Xᵀy методом Гаусса с выбором главного элемента — те же
// конвенции, что solve()+ridge_fit() в bench/fit_perf.py.
inline std::vector<double> ridge_fit(const std::vector<std::vector<double>>& xs,
                                     const std::vector<double>& ys, double lam) {
  const size_t d = xs.front().size();
  std::vector<std::vector<double>> A(d, std::vector<double>(d + 1, 0.0));
  for (size_t r = 0; r < xs.size(); ++r)
    for (size_t i = 0; i < d; ++i) {
      A[i][d] += xs[r][i] * ys[r];
      for (size_t j = 0; j < d; ++j) A[i][j] += xs[r][i] * xs[r][j];
    }
  for (size_t i = 0; i < d; ++i) A[i][i] += lam;
  for (size_t col = 0; col < d; ++col) {
    size_t piv = col;
    for (size_t r = col + 1; r < d; ++r)
      if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
    std::swap(A[col], A[piv]);
    const double pv = A[col][col];
    if (std::fabs(pv) < 1e-12) continue;
    for (size_t j = col; j <= d; ++j) A[col][j] /= pv;
    for (size_t r = 0; r < d; ++r) {
      if (r == col) continue;
      const double f = A[r][col];
      if (!f) continue;
      for (size_t j = col; j <= d; ++j) A[r][j] -= f * A[col][j];
    }
  }
  std::vector<double> w(d);
  for (size_t i = 0; i < d; ++i) w[i] = A[i][d];
  return w;
}

// Итог обучения: ok — критериям выпуска соответствует, model готов к записи
// (planner.model); err — какой именно критерий не сошёлся.
struct TrainOut {
  bool ok = false;
  std::string err;
  nlohmann::json model;
  double holdout_mae = 0, base_mae = 0;
  size_t train_n = 0, hold_n = 0, forms = 0;
};

inline TrainOut train(const std::vector<planner_pairs::Pair>& pairs) {
  TrainOut out;
  if (pairs.size() < kMinPairs) {
    out.err = "пар " + std::to_string(pairs.size()) + " из " +
              std::to_string(kMinPairs);
    return out;
  }
  out.forms = 0;
  {
    std::vector<std::string> forms;
    for (auto& p : pairs) forms.push_back(p.form);
    std::sort(forms.begin(), forms.end());
    forms.erase(std::unique(forms.begin(), forms.end()), forms.end());
    out.forms = forms.size();
  }
  if (out.forms < kMinForms) {
    out.err = "форм " + std::to_string(out.forms) + " из " +
              std::to_string(kMinForms);
    return out;
  }
  // Порядок детерминирован (дата, затем id): сплит «каждая четвёртая» —
  // один и тот же на каждом проходе, решение обучателя воспроизводимо.
  std::vector<const planner_pairs::Pair*> sorted;
  for (auto& p : pairs) sorted.push_back(&p);
  std::sort(sorted.begin(), sorted.end(), [](auto* a, auto* b) {
    if (a->date != b->date) return a->date < b->date;
    return a->id < b->id;
  });
  std::vector<std::vector<double>> xs;
  std::vector<double> ys_raw, ys;
  std::vector<const planner_pairs::Pair*> rows;
  for (auto* p : sorted) {
    if (p->x.size() != feature_names().size()) continue;
    xs.push_back(p->x);
    ys_raw.push_back(double(p->fact_mib));
    ys.push_back(std::log(std::max(64.0, double(p->fact_mib))));
    rows.push_back(p);
  }
  if (xs.size() < kMinPairs) {
    out.err = "годных пар (с длиной признаков " +
              std::to_string(feature_names().size()) + "): " +
              std::to_string(xs.size());
    return out;
  }
  // Стандартизация по полному набору — сырые mean/std в файл модели
  // (инференс стандартизует сырой вектор сам; фикс 18.12). stdv стартует с
  // нуля: единица в сумме с дисперсией давала √(1+var) вместо std.
  const size_t d = xs.front().size(), n = xs.size();
  std::vector<double> mean(d, 0.0), stdv(d, 0.0);
  for (auto& x : xs)
    for (size_t i = 0; i < d; ++i) mean[i] += x[i] / n;
  for (auto& x : xs)
    for (size_t i = 0; i < d; ++i) stdv[i] += (x[i] - mean[i]) * (x[i] - mean[i]) / n;
  for (size_t i = 0; i < d; ++i) stdv[i] = std::sqrt(stdv[i]);
  for (size_t i = 0; i < d; ++i)
    if (stdv[i] == 0.0) stdv[i] = 1.0;
  auto z = [&](const std::vector<double>& x) {
    std::vector<double> r(d);
    for (size_t i = 0; i < d; ++i) r[i] = (x[i] - mean[i]) / stdv[i];
    return r;
  };
  // Отложенная четверть — групповой сплит по ключу формы (id|форма|ctx):
  // повторы одной формы несут один вектор признаков, и построчный сплит
  // клал бы близнецов и в train, и в holdout — holdout судил бы
  // запоминание. Ключи сортируются, каждая четвёртая группа уходит в
  // holdout целиком; порядок детерминирован.
  std::vector<std::string> keys;
  keys.reserve(n);
  for (auto* p : rows) keys.push_back(planner_pairs::key_of(*p));
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  std::vector<std::string> hold_keys;
  for (size_t i = 0; i < keys.size(); ++i)
    if (i % 4 == 3) hold_keys.push_back(keys[i]);
  auto is_hold = [&](const planner_pairs::Pair& p) {
    const std::string k = planner_pairs::key_of(p);
    return std::binary_search(hold_keys.begin(), hold_keys.end(), k);
  };
  std::vector<std::vector<double>> trx, tex;
  std::vector<double> try_, teraw;
  std::vector<const planner_pairs::Pair*> hold_rows;
  for (size_t i = 0; i < n; ++i) {
    if (is_hold(*rows[i])) {
      tex.push_back(z(xs[i]));
      teraw.push_back(ys_raw[i]);
      hold_rows.push_back(rows[i]);
    } else {
      trx.push_back(z(xs[i]));
      try_.push_back(ys[i]);
    }
  }
  if (tex.size() < kMinHoldout) {
    out.err = "holdout " + std::to_string(tex.size()) + " из " +
              std::to_string(kMinHoldout);
    return out;
  }
  double ym = 0;
  for (double y : try_) ym += y / trx.size();
  const std::vector<double> w = ridge_fit(trx, [&] {
    std::vector<double> r;
    r.reserve(try_.size());
    for (double y : try_) r.push_back(y - ym);
    return r;
  }(), kRidgeLam);
  auto predict_mib = [&](const std::vector<double>& xz) {
    double acc = ym;
    for (size_t i = 0; i < d; ++i) acc += w[i] * xz[i];
    return std::exp(acc);
  };
  double mae = 0, base = 0;
  for (size_t i = 0; i < tex.size(); ++i) {
    mae += std::fabs(predict_mib(tex[i]) - teraw[i]);
    base += std::llabs(hold_rows[i]->analytic_mib - hold_rows[i]->fact_mib);
  }
  out.holdout_mae = mae / tex.size();
  out.base_mae = base / tex.size();
  out.train_n = trx.size();
  out.hold_n = tex.size();
  if (out.holdout_mae > kGradRatio * out.base_mae) {
    char b[160];
    std::snprintf(b, sizeof(b),
                  "holdout MAE корректора %.0f МиБ против аналитики %.0f — "
                  "не лучше %.2f×",
                  out.holdout_mae, out.base_mae, kGradRatio);
    out.err = b;
    return out;
  }
  // Экспорт — дообучение на ВСЕХ парах (как офлайн-фиттер): holdout свою
  // службу сослужил, веса модели должны видеть весь датасет.
  double ym_all = 0;
  for (double y : ys) ym_all += y / n;
  std::vector<std::vector<double>> zx;
  zx.reserve(n);
  for (auto& x : xs) zx.push_back(z(x));
  std::vector<double> yc;
  yc.reserve(n);
  for (double y : ys) yc.push_back(y - ym_all);
  const std::vector<double> wall = ridge_fit(zx, yc, kRidgeLam);
  nlohmann::json feats = nlohmann::json::array();
  for (auto& f : feature_names()) feats.push_back(f);
  out.model = {{"version", 1},
               {"kind", "overhead-residual"},
               {"features", feats},
               {"y_mean", ym_all},
               {"mean", mean},
               {"std", stdv},
               {"weights", wall}};
  out.ok = true;
  return out;
}

// Записывает модель по пути planner.model (атомарно; вызывающий вписывает
// применимый релиз в поле engine). false — err.
inline bool write_model(const std::string& file, const nlohmann::json& model,
                        const std::string& engine, std::string& err) {
  nlohmann::json m = model;
  m["engine"] = engine;
  const std::string tmp = file + ".tmp";
  if (!lh::write_small_file(tmp, m.dump(1) + "\n")) {
    err = "не удалось записать " + tmp;
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, file, ec);
  if (ec) {
    err = std::string("замена planner.model: ") + ec.message();
    return false;
  }
  return true;
}

} // namespace lh::planner_train
