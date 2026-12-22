#include "hw.h"

#include "util.h"

#ifdef _WIN32
#include <windows.h>
#endif

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <chrono>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

namespace lh::hw {

namespace fs = std::filesystem;

namespace {

typedef int nvmlReturn_t;
typedef void* nvmlDevice_t;
struct nvmlMemory_st { unsigned long long total, free, used; };

typedef nvmlReturn_t (*FnInit)();
typedef nvmlReturn_t (*FnShutdown)();
typedef nvmlReturn_t (*FnCount)(unsigned*);
typedef nvmlReturn_t (*FnHandle)(unsigned, nvmlDevice_t*);
typedef nvmlReturn_t (*FnName)(nvmlDevice_t, char*, unsigned);
typedef nvmlReturn_t (*FnCc)(nvmlDevice_t, int*, int*);
typedef nvmlReturn_t (*FnMem)(nvmlDevice_t, nvmlMemory_st*);
typedef nvmlReturn_t (*FnUuid)(nvmlDevice_t, char*, unsigned);
// Раскладка nvmlProcessInfo_t (интерфейс _v2, драйверы 440+): pid, байты,
// два неиспользуемых здесь индекса. Старый _v1-интерфейс с другой раскладкой
// не тянем — его нет, значит и следа процесса нет (честный 0).
struct nvmlProcessInfo_st {
  unsigned int pid;
  unsigned long long used;
  unsigned int gi, ci;
};
typedef nvmlReturn_t (*FnProcs)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_st*);

struct Nvml {
#ifdef _WIN32
  HMODULE dll = nullptr;
#else
  void* dll = nullptr;
#endif
  FnInit init = nullptr;
  FnShutdown shutdown = nullptr;
  FnCount count = nullptr;
  FnHandle handle = nullptr;
  FnName name = nullptr;
  FnCc cc = nullptr;
  FnMem mem = nullptr;
  FnUuid uuid = nullptr;
  FnProcs procs = nullptr; // необязательный: нет — process_vram отвечает 0
  bool ok = false;
};

Nvml load_nvml() {
  Nvml n;
#ifdef _WIN32
  // Только системные каталоги: nvml.dll рядом с exe (флэшка!) исполнился бы
  // внутри llmhost — классическая DLL-подмена.
  n.dll = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!n.dll) {
    // Старые драйверы держали nvml.dll не в System32 (абсолютный путь).
    wchar_t buf[MAX_PATH + 1] = {};
    UINT k = GetEnvironmentVariableW(L"ProgramFiles", buf, MAX_PATH);
    if (k && k <= MAX_PATH) {
      std::wstring pf =
          std::wstring(buf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      n.dll = LoadLibraryExW(pf.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
  }
  if (!n.dll) return n;
  auto req = [&](const char* a, const char* b) -> void* {
    FARPROC p = GetProcAddress(n.dll, a);
    return (void*)(p ? p : GetProcAddress(n.dll, b));
  };
#else
  // Драйвер кладёт библиотеку в системные каталоги ldconfig'а; она же
  // тянется по кэшу линкера — подмена чужим файлом отсечена rpath/путями.
  n.dll = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!n.dll) n.dll = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL); // dev- symlink
  if (!n.dll) return n;
  auto req = [&](const char* a, const char* b) -> void* {
    void* p = dlsym(n.dll, a);
    return p ? p : dlsym(n.dll, b);
  };
#endif
  n.init = (FnInit)req("nvmlInit_v2", "nvmlInit");
  n.shutdown = (FnShutdown)req("nvmlShutdown", "nvmlShutdown");
  n.count = (FnCount)req("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
  n.handle = (FnHandle)req("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
  n.name = (FnName)req("nvmlDeviceGetName", "nvmlDeviceGetName");
  n.cc = (FnCc)req("nvmlDeviceGetCudaComputeCapability", "nvmlDeviceGetCudaComputeCapability");
  n.mem = (FnMem)req("nvmlDeviceGetMemoryInfo", "nvmlDeviceGetMemoryInfo");
  n.uuid = (FnUuid)req("nvmlDeviceGetUUID", "nvmlDeviceGetUUID");
  // След процесса — необязательный символ (драйверы до 440 его не знают);
  // в ok не входит: телеметрия карт от него не зависит.
  n.procs = (FnProcs)req("nvmlDeviceGetComputeRunningProcesses_v2",
                         "nvmlDeviceGetComputeRunningProcesses_v2");
  n.ok = n.init && n.shutdown && n.count && n.handle && n.name && n.cc && n.mem && n.uuid;
  return n;
}

bool cc_at_least(const Gpu& g, int major, int minor) {
  return g.cc_major > major || (g.cc_major == major && g.cc_minor >= minor);
}

// Системная память: MemTotal/MemAvailable из /proc/meminfo, значения в кБ.
bool read_meminfo(unsigned long long& total, unsigned long long& avail) {
  std::ifstream f("/proc/meminfo");
  if (!f) return false;
  bool got_t = false, got_a = false;
  std::string key;
  unsigned long long val = 0;
  std::string unit;
  while (f >> key >> val >> unit) {
    if (key == "MemTotal:") { total = val * 1024ULL; got_t = true; }
    else if (key == "MemAvailable:") { avail = val * 1024ULL; got_a = true; }
    if (got_t && got_a) return true;
  }
  return got_t; // MemAvailable нет на древних ядрах — тогда avail остаётся 0
}

// Дерево процесса: pid + все потомки (Linux — /proc/<pid>/stat, поле PPID
// после закрывающей скобки comm; Windows — только сам pid: спавнеры без
// /proc, след потомка честно теряется). Порядок обхода не важен — сумма.
void collect_tree(int root, std::set<int>& out) {
  out.insert(root);
#ifndef _WIN32
  std::map<int, int> ppid_of;
  std::error_code ec;
  for (fs::directory_iterator it("/proc", ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string name = it->path().filename().string();
    bool digits = !name.empty();
    for (char c : name) digits = digits && c >= '0' && c <= '9';
    if (!digits) continue;
    std::ifstream f("/proc/" + name + "/stat");
    if (!f) continue;
    std::string line;
    std::getline(f, line);
    size_t close = line.rfind(')'); // comm может нести пробелы и скобки
    if (close == std::string::npos) continue;
    // Поля после «): » — состояние (2-е поле), затем PPID (3-е).
    std::istringstream ls(line.substr(close + 1));
    std::string state;
    int ppid = 0;
    if (!(ls >> state >> ppid)) continue;
    ppid_of[atoi(name.c_str())] = ppid;
  }
  // Потомки: распространяем множество от родителей к детям, пока растёт
  // (в родстве циклов не бывает — родитель всегда старше).
  bool grew = true;
  while (grew) {
    grew = false;
    for (auto& [pid, ppid] : ppid_of)
      if (!out.count(pid) && out.count(ppid)) {
        out.insert(pid);
        grew = true;
      }
  }
#endif
}

} // namespace

const char* build_name(Build b) {
  switch (b) {
    case Build::Vulkan: return "vulkan";
    case Build::Cuda12: return "cuda12";
    case Build::Cuda13: return "cuda13";
    case Build::None: return "none";
  }
  return "none";
}

// Кэш на секунду: query зовёт каждый /v0/status и супервизор (vram_settle),
// а NVML init/shutdown на каждый чих — всё под общим мьютексом.
namespace {
struct HwCache {
  bool has = false;
  std::chrono::steady_clock::time_point at;
  Gpu card0;
  std::vector<Gpu> all;
};
HwCache g_cache;
std::mutex g_cache_mtx;

// Загрузчик один на файл: refresh_cache и process_vram делят одну сессию
// NVML (init/shutdown сериализованы мьютексом кэша).
Nvml real_nvml = load_nvml();
Nvml fake_nvml; // ok=false — все ветки NVML мимо

void refresh_cache() {
  // LH_NO_NVML=1 — притвориться машиной без NVML: проверка фолбэк-пути
  // телеметрии на NVIDIA-машине (на AMD/Intel он и так основной).
  const bool no_nvml = ::getenv("LH_NO_NVML") != nullptr;
  Nvml& n = no_nvml ? fake_nvml : real_nvml;
  g_cache.all.clear();

#ifdef _WIN32
  // vulkan-1.dll — загрузчик Vulkan из System32; грузим только для проверки.
  HMODULE vulkan = LoadLibraryExW(L"vulkan-1.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_SYSTEM32);
  const bool vk = vulkan != nullptr;
  if (vulkan) FreeLibrary(vulkan);

  unsigned long long ram_total = 0, ram_avail = 0;
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    ram_total = ms.ullTotalPhys;
    ram_avail = ms.ullAvailPhys;
  }
#else
  void* vulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  const bool vk = vulkan != nullptr;
  if (vulkan) dlclose(vulkan);

  unsigned long long ram_total = 0, ram_avail = 0;
  read_meminfo(ram_total, ram_avail);
#endif

  // NVML не любит параллельные init/shutdown из разных потоков — мы под
  // мьютексом кэша, так что серии вызовов сериализованы.
  if (n.ok && n.init() == 0) {
    unsigned cnt = 0;
    if (n.count(&cnt) == 0) {
      for (unsigned i = 0; i < cnt; ++i) {
        nvmlDevice_t d = nullptr;
        if (n.handle(i, &d) != 0) continue;
        Gpu g;
        g.index = (int)i;
        g.nvidia = true;
        char nm[96] = {};
        if (n.name(d, nm, sizeof(nm)) == 0) g.name = nm;
        char uu[128] = {};
        if (n.uuid(d, uu, sizeof(uu)) == 0) g.uuid = uu;
        n.cc(d, &g.cc_major, &g.cc_minor);
        nvmlMemory_st mem{};
        if (n.mem(d, &mem) == 0) { g.vram_total = mem.total; g.vram_free = mem.free; }
        g.vulkan = vk;
        g.ram_total = ram_total;
        g.ram_avail = ram_avail;
        // CUDA 13 не запускается на картах старше Turing (CC < 7.5) — им CUDA 12.
        g.build = vk ? Build::Vulkan
                     : (g.nvidia ? (cc_at_least(g, 7, 5) ? Build::Cuda13 : Build::Cuda12)
                                 : Build::None);
        g_cache.all.push_back(g);
      }
    }
    n.shutdown();
  }
  if (g_cache.all.empty()) {
    // Без NVML (AMD/Intel, либо NVIDIA с испорченным NVML) телеметрии нет:
    // одна запись с тем, что знаем, vram = 0 — вслепую честнее выдуманных
    // цифр. Планировщик на такой карте считает по файлу модели и RAM-гейтам.
    Gpu g;
    g.vulkan = vk;
    g.ram_total = ram_total;
    g.ram_avail = ram_avail;
    g.build = vk ? Build::Vulkan : Build::None;
    g_cache.all.push_back(g);
  }
  // Отладочный крюк: проверить раскладку мульти-GPU без второго железа —
  // клонируем реальную карту. Только для ручных тестов (LH_FORCE_GPU_COUNT=2..8).
  {
    const char* buf = ::getenv("LH_FORCE_GPU_COUNT");
    if (buf && g_cache.all.size() == 1) {
      const int want = atoi(buf);
      if (want > 1 && want <= 8) {
        const Gpu real = g_cache.all[0];
        for (int i = 1; i < want; ++i) {
          Gpu clone = real;
          clone.index = i;
          clone.uuid += "-clone";
          g_cache.all.push_back(clone);
        }
      }
    }
  }
  g_cache.card0 = g_cache.all[0];
  g_cache.has = true;
  g_cache.at = std::chrono::steady_clock::now();
}

HwCache snapshot() {
  std::lock_guard l(g_cache_mtx);
  auto now = std::chrono::steady_clock::now();
  if (!g_cache.has || now - g_cache.at >= std::chrono::seconds(1)) refresh_cache();
  return g_cache;
}
} // namespace

Gpu query() {
  return snapshot().card0;
}

std::vector<Gpu> query_all() {
  return snapshot().all;
}

void flush_telemetry_cache() {
  std::lock_guard l(g_cache_mtx);
  g_cache.has = false;
}

namespace {
// След дерева процесса по картам (индексы NVML = номера nvidia-smi): общая
// механика process_vram/process_vram_by_gpu — одна сессия NVML под мьютексом
// кэша, init с повторами (см. комментарий в первом вызове).
std::vector<uint64_t> vram_by_gpu(int pid) {
  std::vector<uint64_t> out;
  if (pid <= 0) return out;
  const bool no_nvml = ::getenv("LH_NO_NVML") != nullptr;
  Nvml& n = no_nvml ? fake_nvml : real_nvml;
  if (!n.ok || !n.procs) return out;
  std::set<int> tree;
  collect_tree(pid, tree);
  // init сразу после чужого shutdown драйвер иногда отвергает: наблюдатель
  // телеметрии гоняет init/shutdown каждые секунды — даём несколько попыток.
  bool inited = false;
  for (int i = 0; i < 10 && !inited; ++i) {
    inited = n.init() == 0;
    if (!inited) std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (!inited) return out;
  unsigned cnt = 0;
  if (n.count(&cnt) == 0) {
    out.assign(cnt, 0);
    for (unsigned i = 0; i < cnt; ++i) {
      nvmlDevice_t d = nullptr;
      if (n.handle(i, &d) != 0) continue;
      unsigned have = 0;
      // Первый вызов с пустым буфером: драйвер отвечает INSUFFICIENT_SIZE
      // (код 7) и кладёт нужное число записей в счётчик.
      n.procs(d, &have, nullptr);
      if (have == 0) continue;
      std::vector<nvmlProcessInfo_st> infos(have);
      unsigned got = have;
      if (n.procs(d, &got, infos.data()) != 0) continue;
      for (unsigned k = 0; k < got && k < have; ++k)
        if (tree.count((int)infos[k].pid)) out[i] += infos[k].used;
    }
  }
  n.shutdown();
  return out;
}
} // namespace

uint64_t process_vram(int pid) {
  std::lock_guard l(g_cache_mtx); // NVML не любит параллельные сессии —
  // refresh_cache ходит под тем же мьютексом, init/shutdown не пересекутся.
  uint64_t total = 0;
  for (uint64_t b : vram_by_gpu(pid)) total += b;
  return total;
}

std::vector<uint64_t> process_vram_by_gpu(int pid) {
  std::lock_guard l(g_cache_mtx);
  return vram_by_gpu(pid);
}

uint64_t process_ram(int pid) {
  if (pid <= 0) return 0;
  std::set<int> tree;
  collect_tree(pid, tree);
  uint64_t total = 0;
  for (int p : tree) {
    std::ifstream f("/proc/" + std::to_string(p) + "/status");
    if (!f) continue;
    std::string line;
    while (std::getline(f, line))
      if (line.rfind("VmRSS:", 0) == 0) {
        // "VmRSS:    1234 kB" — резидентные страницы дерева: и закреплённые
        // буферы, и отображённые файлы (при останове резидента уходит и то и
        // другое); страницы без процесса считаются недоступными и не идут.
        size_t b = line.find_first_not_of(" \t", 6);
        if (b == std::string::npos) break;
        uint64_t v = std::strtoull(line.c_str() + b, nullptr, 10);
        total += v * 1024;
        break;
      }
  }
  return total;
}

} // namespace lh::hw
