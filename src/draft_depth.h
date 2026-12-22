// Правило выбора глубины черновика (автоподбор --spec-draft-n-max).
// Header-only, без включения sup_internal.h — как overrides_kv.h: юнит-тест
// (tests/draft_depth_test.cpp) гоняет правило в отрыве от демона.
//
// Целевая функция — токенов на миллисекунду шага: глубина растит и число
// черновиков за шаг (выигрыш), и цену шага (потеря). Приём на глубине 3
// самый высокий из всех — по коэффициенту принятия выбирать нельзя
// (замер 05.12: у 12B приём 0,937 на глубине 3 против 0,607 на выигрышной
// 24). Точка — разности счётчиков /metrics движка за окно: токенов на шаг
// и микросекунд на шаг.
#pragma once

#include <algorithm>
#include <optional>
#include <vector>

namespace lh::sup::detail {

// Лестница перебора, в порядке проб: все глубины от 2 до 32 с шагом 1
// (решение владельца 06.12 — «идти до конца»: любой пропуск — выброшенное
// значение; прежние лестницы начинались с 6 и теряли плато unsloth-MTP
// линеек на глубинах 2–3, замер 06.12 — глубина 2 в полтора раза быстрее
// отсутствия черновика). Глубина 1 не пробуется: черновик из одного токена
// — не спекуляция.
constexpr int kDraftLadder[] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                                24, 25, 26, 27, 28, 29, 30, 31, 32};
constexpr int kDraftLadderN = 31;

// Окно живого трафика, считающееся заполненным (токенов генерации).
constexpr int kDraftWindowTokens = 2048;

// Допуск «в пределах 8%»: равенство скоростей и порог «лучше базовой».
constexpr double kDraftTol = 0.08;

// Здравый потолок значения ключа draft-n-max (config и секция модели).
constexpr int kDraftNMaxLimit = 64;

// Точка кривой: глубина → токенов на шаг декодирования и микросекунд на шаг.
struct DraftPoint {
  int n = 0;
  double tok_per_step = 0;
  double us_per_step = 0;
};

// Вердикт правила: found — найденная глубина лучше базовой (n — она);
// found=false — flat, ни одна измеренная глубина не лучше базовой на 8%,
// остаёмся на базовой (n — базовая).
struct DraftVerdict {
  bool found = false;
  int n = 0;
};

// Целевая функция: токенов на миллисекунду шага.
inline double draft_tok_ms(const DraftPoint& p) {
  return p.us_per_step > 0.0 ? p.tok_per_step / (p.us_per_step / 1000.0) : 0.0;
}

// Вершина кривой по измеренным точкам: максимум tok/ms; равенство в пределах
// допуска — меньшая глубина (шаг короче, отклик живее).
inline const DraftPoint* draft_depth_winner(const std::vector<DraftPoint>& pts) {
  double top = 0.0;
  for (const auto& p : pts) top = std::max(top, draft_tok_ms(p));
  const DraftPoint* win = nullptr;
  for (const auto& p : pts) {
    if (p.us_per_step <= 0.0 || p.tok_per_step <= 0.0) continue;
    if (draft_tok_ms(p) < top * (1.0 - kDraftTol)) continue;
    if (!win || p.n < win->n) win = &p;
  }
  return win;
}

// Правило выбора. pts — измеренные точки (минимум две И базовая глубина
// среди них: одна точка ни с чем не сравнивается, вердикта нет); base_n —
// глубина, на которой модель работает сейчас.
// Вердикт выносится только на стоп-условии (до него лестницу продолжают
// мерять — плато и провалы не судят по первой точке): лестница исчерпана
// (у каждой глубины есть точка) либо две точки подряд в порядке лестницы
// ВЫШЕ базовой глубины хуже текущего лучшего более чем на 8%. Серия
// считается только выше базы: форма кривой у малых глубин бывает любой —
// провал (12B: на 3–4 шаг стоит как 12–14) или плато (unsloth-MTP), и
// «идти до конца» означает, что ниже базы меряется вся, а не обрывается
// на двух первых пробах. found — победитель правила лучше базовой больше
// чем на 8%; иначе flat — остаёмся на базовой.
inline std::optional<DraftVerdict> draft_depth_decide(
    const std::vector<DraftPoint>& pts, int base_n) {
  if (pts.size() < 2 || base_n <= 0) return std::nullopt;
  const DraftPoint* base = nullptr;
  for (const auto& p : pts)
    if (p.n == base_n && p.us_per_step > 0.0 && p.tok_per_step > 0.0) base = &p;
  if (!base) return std::nullopt; // база не померена — сравнивать не с чем

  // Измеренные точки в порядке лестницы (база первой, если её в лестнице нет).
  std::vector<const DraftPoint*> order;
  for (const auto& p : pts)
    if (p.n == base_n && p.us_per_step > 0.0 && p.tok_per_step > 0.0)
      order.push_back(&p);
  for (int d : kDraftLadder) {
    if (d == base_n) continue;
    for (const auto& p : pts)
      if (p.n == d && p.us_per_step > 0.0 && p.tok_per_step > 0.0)
        order.push_back(&p);
  }

  bool stopped = true; // лестница исчерпана?
  for (int d : kDraftLadder) {
    bool have = false;
    for (const auto& p : pts)
      if (p.n == d) {
        have = true;
        break;
      }
    if (!have) {
      stopped = false;
      break;
    }
  }
  // Обход: лучший заменяется только выигрышем больше допуска; две точки
  // ПОДРЯД выше базовой глубины, худшие лучшего более чем на 8%, — пик
  // позади, дальше не меряем. Точки ниже базы в серию не входят: у малых
  // глубин кривая бывает любой, и обрывать её — выбрасывать значения.
  int worse = 0;
  for (size_t i = 1; i < order.size() && !stopped; ++i) {
    const DraftPoint* cur_best = order[0];
    for (size_t j = 1; j < i; ++j)
      if (draft_tok_ms(*order[j]) > draft_tok_ms(*cur_best)) cur_best = order[j];
    const double t = draft_tok_ms(*order[i]);
    const double cb = draft_tok_ms(*cur_best);
    if (t > cb * (1.0 + kDraftTol)) {
      worse = 0; // новый лучший — серия прервана
    } else if (t < cb * (1.0 - kDraftTol)) {
      if (order[i]->n > base_n) stopped = ++worse >= 2; // две подряд — стоп
    } else {
      worse = 0; // в пределах допуска — не хуже
    }
  }
  if (!stopped) return std::nullopt; // стоп-условия нет — меряем дальше

  const DraftPoint* win = draft_depth_winner(pts);
  if (!win) return std::nullopt;
  if (win->n != base_n && draft_tok_ms(*win) > draft_tok_ms(*base) * (1.0 + kDraftTol))
    return DraftVerdict{true, win->n};
  return DraftVerdict{false, base_n}; // flat: остаёмся на базовой
}

// Первая глубина лестницы без точки; -1 — все измерены.
inline int draft_depth_next(const std::vector<DraftPoint>& pts) {
  for (int d : kDraftLadder) {
    bool have = false;
    for (const auto& p : pts)
      if (p.n == d) {
        have = true;
        break;
      }
    if (!have) return d;
  }
  return -1;
}

} // namespace lh::sup::detail
