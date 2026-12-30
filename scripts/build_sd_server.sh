#!/usr/bin/env bash
# Сборка и установка sd-server (stable-diffusion.cpp) — второго движка llmhost.
#
# ОБЯЗАТЕЛЬНАЯ ЧАСТЬ — патчи из vendor/sd-cpp-patches/: применяются до сборки,
# build fail-closed (не собирать непропатченный движок — без патча edits на
# моделях без ref_images валили весь сервер GGML_ASSERT'ом).
# Апстрим: https://github.com/leejet/stable-diffusion.cpp — патчи держим до
# починки там; Linux-CUDA релизов у апстрима нет вообще, сборка своя всегда.
#
# Использование:
#   scripts/build_sd_server.sh [SRC] [INSTALL_DIR]
#     SRC         исходники stable-diffusion.cpp (git checkout; default /data/sd-cpp)
#     INSTALL_DIR куда положить бинарник (default: <data-dir>/engine/sd)
#
# Флаги сборки повторяют рабочую конфигурацию хоста (см. build/CMakeCache от
# 08.11): Release, SD_CUDA=ON, CUDA arch 86 (PTX покрывает более новые карты
# через JIT), компилятор nvcc из PATH или /usr/local/cuda-12.8.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PATCH_DIR="$REPO_ROOT/vendor/sd-cpp-patches"
SRC="${1:-/data/sd-cpp}"
DATA_DIR="${LH_DATA_DIR:-$HOME/.local/share/llmhost}"
INSTALL_DIR="${2:-$DATA_DIR/engine/sd}"

[ -d "$SRC" ] || { echo "нет исходников: $SRC"; exit 1; }
[ -f "$SRC/CMakeLists.txt" ] || { echo "это не checkout stable-diffusion.cpp: $SRC"; exit 1; }
ls "$PATCH_DIR"/*.patch >/dev/null 2>&1 || { echo "нет патчей в $PATCH_DIR"; exit 1; }

# --- 1. Патчи — обязательны (fail-closed) -----------------------------------
cd "$SRC"
for patch in "$PATCH_DIR"/*.patch; do
    marker=$(grep -m1 '^+.*llmhost-local patch' "$patch" | sed 's/^+//; s/^[[:space:]]*//' | cut -c1-60)
    marker_key="${marker:-$(basename "$patch")}"
    # Маркер «llmhost-local patch» живёт в пропатченных строках: есть в файлах —
    # патч уже применён; нет — применяем. git apply идемпотентностью не обладает,
    # поэтому честная проверка — по маркеру в исходнике.
    if grep -rq "llmhost-local patch" $(grep -oE '(examples|src)/[a-zA-Z_/.-]+\.(cpp|hpp|h)' "$patch" | sort -u) 2>/dev/null; then
        echo "патч уже применён: $(basename "$patch")"
    else
        echo "применяю патч: $(basename "$patch")"
        git -C "$SRC" apply --check "$patch" || {
            echo "FAIL: патч не накладывается на $SRC — апстрим ушёл вперёд," \
                 "пересоберите патч (обязательный, сборка без него запрещена)"
            exit 1
        }
        git -C "$SRC" apply "$patch"
    fi
done

# --- 2. Сборка (флаги рабочей конфигурации хоста) ---------------------------
# nvcc: toolkit 12.8 обязателен — системный (/usr/bin/nvcc, CUDA 12.0) собирает
# бинарник с неработающим CUDA-бэкендом («backend cuda0 was not found»).
# Явный NVCC=… переопределяет.
NVCC="${NVCC:-}"
if [ -z "$NVCC" ]; then
    for cand in /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc || true)"; do
        [ -n "$cand" ] && [ -x "$cand" ] && NVCC="$cand" && break
    done
fi
[ -n "$NVCC" ] && [ -x "$NVCC" ] || { echo "FAIL: nvcc не найден (нужен CUDA toolkit 12.8: /usr/local/cuda-12.8/bin/nvcc)"; exit 1; }
echo "nvcc: $NVCC ($("$NVCC" --version | tail -1))"
cmake -B build -S . \
    -DCMAKE_BUILD_TYPE=Release \
    -DSD_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER="$NVCC"
cmake --build build --target sd-server -j"$(nproc)"

# --- 3. Установка ------------------------------------------------------------
[ -x build/bin/sd-server ] || { echo "FAIL: бинарник не собрался"; exit 1; }
[ -d "$SRC/examples/server/recipes" ] || {
    echo "FAIL: в исходниках нет examples/server/recipes/ — харвест рецептов не существует"; exit 1; }
mkdir -p "$INSTALL_DIR"
cp build/bin/sd-server "$INSTALL_DIR/sd-server.new"
mv "$INSTALL_DIR/sd-server.new" "$INSTALL_DIR/sd-server"   # атомарная подмена
chmod +x "$INSTALL_DIR/sd-server"

# --- 4. Харвест рецептов ------------------------------------------------------
# Рецепты апстрима — единый источник правды о слотах/дефолтах для image-pull
# (pull берёт рецепт отсюда, тела в image_catalog.h больше нет). Копия
# той же ревизии, что бинарник; подмена каталога атомарная.
rm -rf "$INSTALL_DIR/recipes.new"
cp -r "$SRC/examples/server/recipes" "$INSTALL_DIR/recipes.new"
N=$(ls -1 "$INSTALL_DIR/recipes.new"/*.json 2>/dev/null | wc -l)
[ "$N" -gt 0 ] || { echo "FAIL: харвест не принёс ни одного рецепта"; exit 1; }
rm -rf "$INSTALL_DIR/recipes"
mv "$INSTALL_DIR/recipes.new" "$INSTALL_DIR/recipes"
echo "установлено: $INSTALL_DIR/sd-server"
echo "рецепты харвестом: $INSTALL_DIR/recipes/ ($N шт., ревизия бинарника)"
echo "ребёнок подхватит новый бинарник при следующем спавне: lhctl image unload"
