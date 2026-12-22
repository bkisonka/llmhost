// Диапазоны портов детей и служб — единая точка. Четыре семейства/службы
// на одной машине не должны встречаться портами: раньше диапазоны жили
// литералами в трёх файлах (sup_spawn, sup_image, bench), четвёртая семья
// кололась бы с ними молча.
#pragma once

namespace lh::ports {

// llama-server (лестница загрузки): 8100-8199.
inline constexpr int kLlamaLo = 8100, kLlamaHi = 8199;
// sd-server (image-ребёнок): 8200-8249.
inline constexpr int kImageLo = 8200, kImageHi = 8249;
// Descriptor-семьи (family_runtime): 8250-8299 — basalt и следующие.
inline constexpr int kDescriptorLo = 8250, kDescriptorHi = 8299;
// bench-замер (llama-server под бенчем): 8300-8399.
inline constexpr int kBenchLo = 8300, kBenchHi = 8399;

} // namespace lh::ports
