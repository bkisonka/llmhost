// История пинов движка (engine_history.h, header-only): писатель/читатель,
// атомарная запись без затирания чужого/битого, справка etalon_json.
// Живёт в отрыве от демона; LH_DATA_DIR ставит себе сам (mkdtemp) — прямой
// запуск бинарника без переменной не должен трогать реальный каталог данных
// (найдено живьём 06.12: прогон без CMake-обвязки оставил тестовую фикстуру
// «чужой версии» в рабочем каталоге демона).
#include "engine_history.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace lh::engine_history;

int main() {
  // Свой каталог данных: переменная ДО любого обращения к path().
  char tmpl[] = "/tmp/lh-engine-history-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  setenv("LH_DATA_DIR", dir, 1);

  // Чистый лист: файла нет — история пуста, ошибки нет, итога проверки нет.
  std::error_code ec;
  std::filesystem::remove(path(), ec);
  {
    std::string err;
    History h = load(err);
    assert(err.empty());
    assert(h.pins.empty() && h.etalons.empty());
    assert(etalon_json("b12974").is_null());
  }

  // Гигиена source/reason: мусор source падает в [alnum._-] и не бывает
  // пустым; reason теряет управляющие символы и хвостовую резку не по
  // границе символа.
  assert(clean_source("") == "api");
  assert(clean_source("lhctl") == "lhctl");
  assert(clean_source("TUI; drop table") == "TUIdroptable");
  assert(clean_source(std::string(40, 'x')).size() == 24);
  assert(clean_reason("a\nb\tc") == "a b c");
  assert(clean_reason("хвост   ") == "хвост");
  {
    std::string long_utf = std::string(295, 'a') + " ббб"; // резка не посреди «б»
    std::string cut = clean_reason(long_utf);
    assert(cut.size() <= 300);
    // Граница символа: последний старт-байт строки влез целиком вместе со
    // своими продолжениями (последний байт — законное продолжение символа).
    size_t st = cut.size() - 1;
    while (st > 0 && (cut[st] & 0xC0) == 0x80) --st;
    unsigned char lead = (unsigned char)cut[st];
    size_t need = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    assert(cut.size() - st >= need);
  }

  // Roundtrip: пин и проверка доезжают дословно (дата проставляется).
  {
    std::string err;
    assert(record_pin({0, "b12246", "b12974", "lhctl", "#33626: словарь qwen4"},
                      err) && err.empty());
    Etalon e;
    e.pin = "b12974";
    e.models = {{"qwen4exp", true, 352.1, ""},
                {"flash-next", false, 0.0, "unknown model architecture: 'qwen4exp'"}};
    assert(record_etalon(e, err) && err.empty());
    History h = load(err);
    assert(err.empty());
    assert(h.pins.size() == 1);
    assert(h.pins[0].old_pin == "b12246" && h.pins[0].new_pin == "b12974");
    assert(h.pins[0].source == "lhctl");
    assert(h.pins[0].reason == "#33626: словарь qwen4");
    assert(h.pins[0].date > 0);
    assert(h.etalons.size() == 1 && h.etalons[0].pin == "b12974");
    assert(h.etalons[0].models.size() == 2);
    assert(h.etalons[0].models[0].ok && h.etalons[0].models[0].tps > 352.0);
    assert(!h.etalons[0].models[1].ok &&
           h.etalons[0].models[1].error.find("unknown model") != std::string::npos);

    // Итог проверки — один сборщик: для своего пина объект с счётами, для
    // чужого — null.
    nlohmann::json j = etalon_json("b12974");
    assert(j.is_object());
    assert(j.value("ok", 0) == 1 && j.value("failed", 0) == 1);
    assert(j["models"].is_array() && j["models"].size() == 2);
    // У отказа tps в файл не пишется (справка — только у работающих).
    assert(!j["models"][1].contains("tps"));
    assert(etalon_json("b12246").is_null());

    // Повторный прогон того же пина — замена, не вторая запись.
    Etalon e2;
    e2.pin = "b12974";
    e2.models = {{"qwen4exp", true, 355.0, ""}};
    assert(record_etalon(e2, err) && err.empty());
    h = load(err);
    assert(err.empty() && h.etalons.size() == 1);
    assert(h.etalons[0].models.size() == 1 && h.etalons[0].models[0].tps > 354.0);
  }

  // Потолки: 70 пинов → 64 последних; 9 проверок → 8 последних (старейшая
  // справка уходит первой).
  {
    std::string err;
    for (int i = 0; i < 70; ++i)
      assert(record_pin({0, "b" + std::to_string(1000 + i),
                         "b" + std::to_string(1001 + i), "api", ""},
                        err));
    History h = load(err);
    assert(err.empty() && h.pins.size() == kPinsCap);
    assert(h.pins.back().new_pin == "b1070"); // свежий в хвосте
    assert(h.pins.front().new_pin == "b1007"); // старейшие вытолкнуты
    for (int i = 0; i < 9; ++i) {
      Etalon e;
      e.pin = "b" + std::to_string(2000 + i);
      e.models = {{"m", true, 1.0 * i, ""}};
      assert(record_etalon(e, err) && err.empty());
    }
    h = load(err);
    assert(h.etalons.size() == kEtalonsCap);
    assert(h.etalons.front().pin == "b2001"); // b2000 вытолкнута
    assert(h.etalons.back().pin == "b2008");

    // Проверка без пина не записывается.
    Etalon no_pin;
    assert(!record_etalon(no_pin, err) && !err.empty());
  }

  // Битый файл: читатель честно отказывает, писатель НЕ затирает — после
  // неудачной записи содержимое байт в байт прежнее.
  {
    const std::string broken = "{\"v\": 1, \"pins\": [ ОЙ";
    assert(lh::write_small_file(path(), broken));
    std::string err;
    History h = load(err);
    assert(!err.empty() && h.pins.empty());
    err.clear();
    assert(!record_pin({0, "b1", "b2", "api", ""}, err) && !err.empty());
    assert(lh::read_small_file(path()) == broken);
  }

  // Чужая версия: тот же fail-closed, файл не трогается.
  {
    const std::string foreign = "{\"v\": 99, \"pins\": [], \"etalons\": []}";
    assert(lh::write_small_file(path(), foreign));
    std::string err;
    load(err);
    assert(!err.empty() && err.find("99") != std::string::npos);
    err.clear();
    assert(!record_pin({0, "b1", "b2", "api", ""}, err) && !err.empty());
    assert(lh::read_small_file(path()) == foreign);
  }

  std::puts("engine_history_test: ok");
  std::filesystem::remove_all(dir, ec);
  return 0;
}
