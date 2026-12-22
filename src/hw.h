// Железо: видеокарты через NVML (без SDK — dlopen "libnvidia-ml.so.1");
// не-NVIDIA и системы без NVML — без телеметрии (vram = 0, планировка вслепую,
// но честно). Vulkan в системе. Выбор сборки движка: CUDA по умолчанию,
// Vulkan — запасной путь.
#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace lh::hw {

enum class Build { Vulkan, Cuda12, Cuda13, None };

struct Gpu {
  int index = 0;                      // индекс карты; для CUDA совпадает с ним
  std::string name;                   // только при CUDA_DEVICE_ORDER=PCI_BUS_ID
  std::string uuid;                   // "GPU-..." (NVML); пусто — не NVIDIA
  int cc_major = -1, cc_minor = -1;   // compute capability
  uint64_t vram_total = 0, vram_free = 0; // байты; 0 — телеметрии нет
  bool nvidia = false;
  bool vulkan = false;                // libvulkan.so.1 загружается
  Build build = Build::None;          // сборка движка для этого ПК
  uint64_t ram_total = 0, ram_avail = 0;  // системная память; 0 — не узнали
};

// Карта 0 (совместимость: существующие вызовы смотрят только на неё).
Gpu query();
// Все карты; без NVML (AMD/Intel на Linux) — одна запись с тем, что удалось
// узнать (vram = 0): планировщик живёт вслепую, честнее выдумывать цифры.
std::vector<Gpu> query_all();
// Телеметрия кэшируется на секунду (каждый /v0/status её дёргает). Точечные
// замеры «прямо сейчас» (след ребёнка в профиле) обязаны начаться с чистого
// запроса — иначе снимок наследует чужую секунду.
void flush_telemetry_cache();
// Фактический след процесса в VRAM, байты: сумма занятой памяти вычислительных
// процессов всего ДЕРЕВА (pid и потомки — у spawner'ов вида «basalt serve»
// видеопамять держит дочерний движок). 0 — не узнали (нет NVML, драйвер без
// v2-интерфейса процессов, процесс не найден или след пуст); 0 не отличим от
// «следа нет» — вызывающий решает сам, что с этим делать.
uint64_t process_vram(int pid);
// Тот же след по картам: вектор длиной по числу карт NVML, индекс = номер
// nvidia-smi (для реклайма пробы семей, адресованного по картам). Пустой —
// не узнали (те же причины, что и 0 у process_vram).
std::vector<uint64_t> process_vram_by_gpu(int pid);
// Резидентные страницы дерева процесса (VmRSS из /proc), байты: и
// закреплённые буферы, и отображённые файлы — всё, что уходит при останове
// дерева (для реклайма RAM-тира пробы семей). 0 — дерево не найдено.
uint64_t process_ram(int pid);

const char* build_name(Build b);

} // namespace lh::hw
