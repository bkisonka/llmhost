// План llama-пулла без сети (pull_plan.h): резолв алиаса, спутники из
// карточки с разметкой kind, companions off, LFS-размеры вместо размеров
// указателей, fail-closed случаи (небезопасное имя, пусто под фильтром,
// несколько .gguf без фильтра). Сеть — снаружи: карточка и дерево параметрами.
#include "pull_plan.h"

#include <cassert>
#include <string>
#include <vector>

using namespace lh;

namespace {

// SHA256-подобный хеш (64 hex) для LFS-элементов дерева.
const char* kHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

nlohmann::json file_entry(const std::string& path, uint64_t size, uint64_t lfs_size = 0,
                          const std::string& oid = "") {
  nlohmann::json f = {{"type", "file"}, {"path", path}, {"size", size}};
  if (lfs_size) f["lfs"] = {{"oid", oid}, {"size", lfs_size}};
  return f;
}

// Карточка каталога: recommended (фильтр рекомендованного кванта — путь
// файла или wildcard шардов, как строит detail_json) + два кванта +
// спутники (MTP в подпапке репо — как у настоящих карточек — и проекция
// в корне).
std::string card() {
  return R"({
    "recommended": "Model-Q4_K_M.gguf",
    "files": [
      {"kind": "quant", "path": "Model-Q4_K_M.gguf", "filter": "Model-Q4_K_M.gguf", "size": 100},
      {"kind": "quant", "path": "Model-Q8_0.gguf", "filter": "Model-Q8_0.gguf", "size": 200},
      {"kind": "mtp", "path": "MTP/Model-MTP-f16.gguf",
       "filter": "MTP/Model-MTP-f16.gguf", "size": 11},
      {"kind": "mmproj", "path": "mmproj-f16.gguf", "filter": "mmproj-f16.gguf", "size": 22}
    ]
  })";
}

nlohmann::json tree() {
  nlohmann::json t = nlohmann::json::array();
  t.push_back(file_entry("Model-Q4_K_M.gguf", 130, 1073741824ull, kHex)); // LFS: тело 1 ГиБ
  t.push_back(file_entry("Model-Q8_0.gguf", 200, 2147483648ull, kHex));
  t.push_back(file_entry("MTP/Model-MTP-f16.gguf", 15, 11, kHex));
  t.push_back(file_entry("mmproj-f16.gguf", 15, 22, kHex));
  t.push_back(file_entry("README.md", 5)); // не .gguf — мимо
  return t;
}

} // namespace

int main() {
  // --- resolve_llm_repo ------------------------------------------------------
  std::string repo;
  bool aliased = false;
  std::string err;
  assert(resolve_llm_repo("Org/Model-GGUF", repo, aliased, err));
  assert(repo == "Org/Model-GGUF" && !aliased); // org/repo — как есть

  const char* alias_name = alias::kAll[0].name;
  const char* alias_repo = alias::kAll[0].repo;
  assert(resolve_llm_repo(alias_name, repo, aliased, err));
  assert(aliased && repo == alias_repo); // короткое имя → таблица алиасов

  err.clear();
  assert(!resolve_llm_repo("не репо", repo, aliased, err));
  assert(!err.empty()); // мусор — отказ с причиной

  // --- алиас → recommended, спутники доклеены и размечены kind ----------------
  std::vector<PlanItem> items;
  std::string filter, comp, perr;
  assert(build_llm_plan("unsloth/Qwen3-8B-GGUF", /*aliased=*/true, card(), tree(), "",
                        /*companions_on=*/true, items, filter, comp, perr));
  assert(filter == "Model-Q4_K_M.gguf|MTP/Model-MTP-f16.gguf|mmproj-f16.gguf");
  assert(comp == "MTP/Model-MTP-f16.gguf|mmproj-f16.gguf");
  assert(items.size() == 3); // README и второй квант под фильтр не попали
  assert(items[0].path == "Model-Q4_K_M.gguf" && items[0].kind == "trunk");
  // Размер — из lfs.size (тело), не размер указателя (130).
  assert(items[0].size == 1073741824ull);
  assert(items[0].sha == kHex);
  assert(items[1].path == "MTP/Model-MTP-f16.gguf" && items[1].kind == "mtp");
  assert(items[1].size == 11);
  assert(items[2].path == "mmproj-f16.gguf" && items[2].kind == "mmproj");
  assert(items[2].size == 22);
  uint64_t total = 0;
  for (auto& it : items) total += it.size; // «итого» сметы — сумма items
  assert(total == 1073741824ull + 11 + 22);

  // --- companions off → один ствол, квант recommended остаётся ----------------
  assert(build_llm_plan("unsloth/Qwen3-8B-GGUF", true, card(), tree(), "", false, items,
                        filter, comp, perr));
  assert(items.size() == 1 && items[0].kind == "trunk");
  assert(filter == "Model-Q4_K_M.gguf"); // алиас без файла выбирает recommended
  assert(comp.empty());

  // --- названный квант: спутники прицепляются, лишний квант отфильтрован ------
  assert(build_llm_plan("unsloth/Qwen3-8B-GGUF", false, card(), tree(),
                        "Model-Q4_K_M.gguf", true, items, filter, comp, perr));
  assert(filter == "Model-Q4_K_M.gguf|MTP/Model-MTP-f16.gguf|mmproj-f16.gguf");
  assert(items.size() == 3 && items[0].kind == "trunk");

  // --- карточка пуста (голый org/repo): спутников нет, фильтр как назван ------
  assert(build_llm_plan("Org/Model-GGUF", false, "", tree(), "Model-Q8_0.gguf", true,
                        items, filter, comp, perr));
  assert(filter == "Model-Q8_0.gguf" && comp.empty());
  assert(items.size() == 1 && items[0].path == "Model-Q8_0.gguf" &&
         items[0].kind == "trunk");

  // --- названный модуль качается как есть, kind размечен ----------------------
  assert(build_llm_plan("Org/Model-GGUF", false, card(), tree(), "mmproj-f16.gguf", true,
                        items, filter, comp, perr));
  assert(filter == "mmproj-f16.gguf" && comp.empty());
  assert(items.size() == 1 && items[0].kind == "mmproj");

  // --- org/repo без файла и без фильтра: несколько .gguf — честный отказ ------
  perr.clear();
  assert(!build_llm_plan("Org/Model-GGUF", false, "", tree(), "", true, items, filter,
                         comp, perr));
  assert(perr.find("несколько .gguf") != std::string::npos);

  // --- под фильтр файлов нет --------------------------------------------------
  // (companions off: со спутниками сработали бы их альтернативы — поведение
  // прежнего with_companions сохранено, отказ тут про пустоту ПОД ВЕСЬ фильтр)
  perr.clear();
  assert(!build_llm_plan("Org/Model-GGUF", false, card(), tree(), "Q3_K_S", false, items,
                         filter, comp, perr));
  assert(perr.find("под фильтр") != std::string::npos);

  // --- небезопасное имя в дереве — отказ (fail-closed) ------------------------
  nlohmann::json evil = nlohmann::json::array();
  evil.push_back(file_entry("../evil.gguf", 10));
  perr.clear();
  assert(!build_llm_plan("Org/Model-GGUF", false, "", evil, "", true, items, filter, comp,
                         perr));
  assert(perr.find("небезопасное имя") != std::string::npos);

  // --- разметка kind фильтра: черновик DFlash2 --------------------------------
  // «DFlash» в любом месте имени фильтра (регистр гуляет) или путь в
  // подпапке dflash2/ — не ствол и не mtp, своя метка сметы.
  assert(std::string(module_kind_of("*DFlash2-Q4_K_M.gguf")) == "dflash");
  assert(std::string(module_kind_of("Dflash2/*")) == "dflash");
  assert(std::string(module_kind_of("*dflash*")) == "dflash");
  assert(module_kind_of("Model-Q4_K_M.gguf") == nullptr);
  assert(std::string(kind_for_path("*DFlash2*",
                                   "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf")) == "dflash");

  return 0;
}
