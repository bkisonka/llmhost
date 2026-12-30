// Факты модели (modelfacts.h): парсер .basalt-заголовка по раскладке,
// снятой с реального пака (docs/plan-family-v1.md), части пака, отказы на
// чужом магии/версии, диспетчер по расширению, gguf-адаптер на минимальном
// заголовке. LH_DATA_DIR — себе (mkdtemp), журнал не пачкаем.
#include "modelfacts.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace lh::modelfacts;

static std::string tmp_dir() {
  char tmpl[] = "/tmp/lh-modelfacts-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir);
  setenv("LH_DATA_DIR", dir, 1);
  return dir;
}

// Синтетический .basalt-заголовок: 64-байтный префикс + count слотов по 128.
// Слот: имя в первых 64 байтах (null-оканчиванное), u64 offset @64, u64 size
// @72, sha @80 (нули).
static void put32(unsigned char* p, uint32_t v) {
  for (int k = 0; k < 4; ++k) p[k] = (unsigned char)(v >> (8 * k));
}
static void put64(unsigned char* p, uint64_t v) {
  for (int k = 0; k < 8; ++k) p[k] = (unsigned char)(v >> (8 * k));
}
static std::string make_basalt(const std::string& path,
                               const std::vector<std::pair<std::string, uint64_t>>& secs,
                               uint32_t version = 2,
                               const std::string& meta_json = "") {
  unsigned char head[64 + 511 * 128];
  memset(head, 0, sizeof(head));
  memcpy(head, "BASALTMF", 8);
  put32(head + 8, version);
  put32(head + 12, (uint32_t)secs.size());
  uint64_t off = 2 * 1024 * 1024; // секции выровнены по 2 МиБ
  uint64_t meta_off = 0;
  for (size_t i = 0; i < secs.size(); ++i) {
    unsigned char* slot = head + 64 + i * 128;
    size_t n = secs[i].first.size();
    assert(n < 64);
    memcpy(slot, secs[i].first.c_str(), n);
    put64(slot + 64, off);
    put64(slot + 72, secs[i].second);
    if (secs[i].first == "meta") meta_off = off;
    off += secs[i].second;
  }
  FILE* f = fopen(path.c_str(), "wb");
  assert(f);
  size_t put = fwrite(head, 1, 64 + secs.size() * 128, f);
  assert(put == 64 + secs.size() * 128);
  if (!meta_json.empty() && meta_off > 0) {
    assert(fseeko(f, (off_t)meta_off, SEEK_SET) == 0);
    put = fwrite(meta_json.data(), 1, meta_json.size(), f);
    assert(put == meta_json.size());
  }
  fclose(f);
  return path;
}

int main() {
  std::string dir = tmp_dir();

  // Полный MoE-пак с черновиком и vision: факты по секциям.
  std::string pack = make_basalt(dir + "/Qwen4-35B-NVFP4-01.basalt", {
      {"tokenizer/vocab.json", 1000},
      {"dense", 130175488},
      {"experts", 18119557120},
      {"gguf", 12060602368},
      {"mtp/dense", 1200000},
      {"vision/mmproj", 900000000},
  });
  {
    Facts f;
    std::string err;
    assert(from_basalt(pack, f, err));
    assert(f.ok && f.container == "basalt");
    assert(f.moe && f.expert_bytes == 18119557120ull);
    assert(f.drafter && f.vision);
    // bytes — размер ФАЙЛА части 1 (синтетический пак: только заголовок,
    // 64 + 6*128 = 832), не сумма секций: секции пакета — данные на диске.
    assert(f.bytes == 832);
    assert(f.id == "Qwen4-35B-NVFP4");
    assert(f.note.find("эксперты") != std::string::npos);
    // Диспетчер тоже ведёт сюда.
    Facts g;
    assert(facts_for(pack, g, err) && g.moe);
  }

  // Части пака: NAME-01 + NAME-02 — байты по всем частям, стем общий.
  {
    {
      std::ofstream part2(dir + "/Qwen4-35B-NVFP4-02.basalt", std::ios::binary);
      part2 << std::string(777, 'x');
    } // flush+close до разбора: file_size честен только по закрытому файлу
    Facts f;
    std::string err;
    assert(from_basalt(pack, f, err));
    assert(f.bytes == 832 + 777);
    assert(f.id == "Qwen4-35B-NVFP4");
    std::filesystem::remove(std::filesystem::path(dir) / "Qwen4-35B-NVFP4-02.basalt");
  }

  // Плотный пак без экспертов: moe=false, drafter отсутствует.
  {
    std::string dense_pack = make_basalt(dir + "/gemma-dense.basalt", {
        {"dense", 5000},
        {"head_i8", 700},
    });
    Facts f;
    std::string err;
    assert(from_basalt(dense_pack, f, err));
    assert(!f.moe && !f.drafter && !f.vision);
    assert(f.expert_bytes == 0);
    assert(f.note.find("весы GPU") != std::string::npos);
  }

  // Чужая магия и чужая версия — отказ с причиной.
  {
    std::string bad = dir + "/not-a-pack.basalt";
    FILE* f = fopen(bad.c_str(), "wb");
    fputs("GGUF-version-3-not-basalt-just-filler-pad!", f);
    fclose(f);
    Facts out;
    std::string err;
    assert(!from_basalt(bad, out, err));
    assert(err.find("BASALTMF") != std::string::npos);
    std::string v4 = make_basalt(dir + "/future.basalt", {{"dense", 1}}, 4);
    assert(!from_basalt(v4, out, err));
    assert(err.find("2..3") != std::string::npos);
  }

  // Meta-секция: gguf_kv — зеркало ключей gguf; суффиксный матч даёт слои,
  // натуральный контекст, экспертов, активных на токен, интервал полного
  // внимания и архитектуру. Тяжёлый «tensors» после «gguf_kv» в окно не едет.
  {
    const std::string meta =
        R"({"gguf_kv":{"general.architecture":"qwen4exp",)"
        R"("qwen4exp.block_count":48,)"
        R"("qwen4exp.context_length":262144,)"
        R"("qwen4exp.expert_count":512,)"
        R"("qwen4exp.expert_used_count":10,)"
        R"("qwen4exp.full_attention_interval":4},)"
        R"("tensors":[{"name":"blk.0.attn_q.weight","bytes":123}]})";
    std::string mp = make_basalt(dir + "/FN-meta.basalt",
                                 {{"dense", 5000},
                                  {"experts", 18119557120},
                                  {"meta", meta.size()}},
                                 2, meta);
    Facts f;
    std::string err;
    assert(from_basalt(mp, f, err));
    assert(f.ok && f.moe);
    assert(f.layers == 48);
    assert(f.ctx_native == 262144);
    assert(f.experts == 512);
    assert(f.expert_used == 10);
    assert(f.full_attn_interval == 4);
    assert(f.arch == "qwen4exp");
    assert(f.expert_bytes == 18119557120ull);   // секции не подменились
    // Пак без meta-секции: новые поля остаются нулями, прежние факты на месте.
    Facts g;
    assert(from_basalt(pack, g, err));
    assert(g.layers == 0 && g.ctx_native == 0 && g.expert_used == 0);
    assert(g.arch.empty() && g.moe);
    // «gguf_kv» тяжелее первого окна (256 КиБ): объект дорастает окном
    // (PLE-массивы реального пака — сотни КиБ до закрывающей скобки).
    {
      std::string big = R"({"gguf_kv":{"general.architecture":"qwen4exp",)";
      big += "\"qwen4exp.ple.head_offsets\":[";
      for (int i = 0; i < 60000; ++i) big += (i ? "," : "") + std::to_string(i);
      big += R"(],"qwen4exp.block_count":48,)"
             R"("qwen4exp.context_length":262144})";
      std::string bp = make_basalt(dir + "/FN-bigmeta.basalt",
                                   {{"dense", 5000}, {"meta", big.size()}},
                                   2, big);
      Facts b;
      assert(from_basalt(bp, b, err));
      assert(b.layers == 48 && b.ctx_native == 262144 && b.arch == "qwen4exp");
    }
    // Битый JSON в meta — не отказ пакa: секционные факты живы.
    const std::string junk =
        "{\"gguf_kv\":{\"qwen4exp.block_coun";   // оборван посередине
    std::string jp = make_basalt(dir + "/bad-meta.basalt",
                                 {{"dense", 5000}, {"meta", junk.size()}},
                                 2, junk);
    Facts h;
    assert(from_basalt(jp, h, err));
    assert(h.ok && h.layers == 0 && !h.moe);
  }

  // Диспетчер: неизвестное расширение — честный отказ.
  {
    Facts out;
    std::string err;
    assert(!facts_for(dir + "/model.unknown", out, err));
    assert(err.find("не знает фактов") != std::string::npos);
  }

  // gguf-адаптер: минимальный заголовок (магия, v3, 0 тензоров, 2 kv) →
  // слои/архитектура в фактах.
  {
    std::string gg = dir + "/mini.gguf";
    std::string b;
    b += "GGUF";
    b += std::string(1, '\3'); b += std::string(3, '\0');  // version 3
    { long long n = 0; b.append((char*)&n, 8); }           // 0 тензоров
    { long long n = 2; b.append((char*)&n, 8); }           // 2 kv
    auto put_str = [&b](const std::string& s) {
      long long n = (long long)s.size();
      b.append((char*)&n, 8);
      b += s;
    };
    auto put_u32 = [&b](uint32_t v) {
      b.append((char*)&v, 4);
    };
    put_str("general.architecture");
    put_u32(8); // тип string
    put_str("llama");
    put_str("llama.block_count");
    put_u32(4); // тип u32
    put_u32(7);
    FILE* f = fopen(gg.c_str(), "wb");
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
    Facts out;
    std::string err;
    assert(facts_for(gg, out, err));
    assert(out.ok && out.container == "gguf");
    assert(out.layers == 7);
    assert(out.id == "mini");
    assert(!out.moe);
  }

  std::filesystem::remove_all(dir);
  return 0;
}
