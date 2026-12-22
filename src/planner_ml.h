// planner_ml.h — инференс ridge-модели корректора из planner.model.
// Контур «planner: hybrid» (ROADMAP): ML — совещательный голос, физика
// и валидатор-конверт остаются детерминированными. Формат файла — JSON
// данных (версия, применимый релиз движка, имена признаков для
// дрейф-гварда, стандартизация, веса ridge, центр цели). Fail-open:
// любая ошибка загрузки или несовместимость — load() false, вызывающий
// живёт эвристикой. Инференс — стандартизация + скалярное
// произведение + exp: линейно от числа признаков, без аллокаций.
#pragma once
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace lh::planner_ml {

struct Model {
  int version = 0;
  std::string engine;              // применимый релиз ("" — любой)
  std::string kind;                // "overhead-residual" | "speed"
  std::vector<std::string> features;
  double y_mean = 0.0;
  std::vector<double> mean, std_dev, weights;
  std::string error;               // причина отказа загрузки (журналу)

  bool load(const std::string& path, const std::string& expect_engine);
  // x — сырые значения признаков в порядке features. Размер обязан
  // совпадать — иначе NaN (вызывающий обязан проверять ready()).
  double predict(const std::vector<double>& x) const;
  bool ready() const { return !weights.empty(); }
};

inline bool Model::load(const std::string& path,
                        const std::string& expect_engine) {
  error.clear();
  weights.clear();
  features.clear();
  try {
    auto j = nlohmann::json::parse([&] {
      std::ifstream f(path);
      if (!f) throw std::runtime_error("файл не читается");
      return std::string((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    }());
    version = j.value("version", 0);
    if (version != 1) throw std::runtime_error("чужая версия модели");
    engine = j.value("engine", std::string());
    if (!expect_engine.empty() && !engine.empty() && engine != expect_engine)
      throw std::runtime_error("модель другого релиза движка: " + engine);
    kind = j.value("kind", std::string());
    if (kind != "overhead-residual" && kind != "speed")
      throw std::runtime_error("чужой kind: " + kind);
    features = j.value("features", std::vector<std::string>());
    y_mean = j.value("y_mean", 0.0);
    mean = j.value("mean", std::vector<double>());
    std_dev = j.value("std", std::vector<double>());
    weights = j.value("weights", std::vector<double>());
    if (features.empty() || weights.size() != features.size() ||
        mean.size() != features.size() || std_dev.size() != features.size())
      throw std::runtime_error("размеры признаков/весов не сходятся");
  } catch (const std::exception& e) {
    error = e.what();
    weights.clear();
    features.clear();
    return false;
  }
  return true;
}

inline double Model::predict(const std::vector<double>& x) const {
  if (!ready() || x.size() != features.size())
    return std::numeric_limits<double>::quiet_NaN();
  double acc = y_mean;
  for (size_t i = 0; i < x.size(); ++i) {
    const double v = (x[i] - mean[i]) / (std_dev[i] ? std_dev[i] : 1.0);
    acc += weights[i] * v;
  }
  return std::exp(acc);
}

} // namespace lh::planner_ml
