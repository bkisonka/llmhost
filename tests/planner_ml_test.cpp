// planner_ml_test: загрузка planner.model (валидация версии/релиза/
// размеров), инференс — сверка с ручным расчётом, fail-open на мусоре.
#include "planner_ml.h"

#include <cstdio>
#include <fstream>

using namespace lh;

static void write_file(const std::string& path, const std::string& s) {
  std::ofstream f(path);
  f << s;
}

int main() {
  const std::string path = "planner_ml_test.model";
  // Валидная модель: 2 признака, известные веса — прогноз считается руками.
  write_file(path, R"({
    "version": 1, "engine": "b13411", "kind": "overhead-residual",
    "features": ["ln_ctx", "ngl_frac"],
    "y_mean": 7.0,
    "mean": [10.0, 1.0], "std": [2.0, 0.5],
    "weights": [0.1, -2.0]
  })");
  planner_ml::Model m;
  assert(m.load(path, "b13411"));
  assert(m.ready());
  // x = [12, 1.5]: стандартизация → [1.0, 1.0]; ln-прогноз 7 + 0.1 − 2.0.
  const double p = m.predict({12.0, 1.5});
  assert(std::abs(p - std::exp(5.1)) < 1e-9);

  // Чужой релиз — отказ (fail-open), пустая модель не готова.
  planner_ml::Model m2;
  assert(!m2.load(path, "b99999"));
  assert(!m2.ready() && !m2.error.empty());

  // Мусор — отказ без падения.
  write_file(path, "{ не json ");
  planner_ml::Model m3;
  assert(!m3.load(path, "b13411"));

  // Чужая версия и не сходящиеся размеры — отказ.
  write_file(path, R"({"version": 9, "features": ["a"], "weights": [1]})");
  assert(!m3.load(path, "b13411"));
  write_file(path, R"({"version": 1, "features": ["a", "b"],
                       "weights": [1], "mean": [0, 0], "std": [1, 1]})");
  assert(!m3.load(path, "b13411"));

  // Файла нет — отказ.
  planner_ml::Model m4;
  assert(!m4.load("planner_ml_test_absent.model", "b13411"));
  std::remove(path.c_str());
  return 0;
}
