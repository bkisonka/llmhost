#!/usr/bin/env bash
# Пакет image-движка (sd-server) для доустановки «lhctl engine install sd»:
# бинарник + recipes/ + LICENSE апстрима + VERSION с пином →
# dist/sd-server-<pin>-linux-x64.tar.gz (+ .sha256) и manifest-sd.json
# в корне репо (единственный источник url/sha256 для демона).
#
# Использование:
#   scripts/package_sd_asset.sh [SRC] [VER]
#     SRC — исходники stable-diffusion.cpp (git checkout; default /data/sd-cpp)
#     VER — релиз llmhost для url в манифесте (default: LH_VERSION из
#           src/version.h)
#
# Бинарник обязан быть собран заранее (SRC/build/bin/sd-server) — сборка
# scripts/build_sd_server.sh: nvcc строго 12.8, патчи из vendor/sd-cpp-patches
# обязательны, arch 86 (PTX покрывает более новые карты через JIT).
# Пин — short-sha SRC; ассет прикладывается к странице релиза v<VER> руками
# (dist/gh-release-<VER>/, если каталог уже собран package_release.sh —
# копируется туда сам).
#
# manifest-sd.json переписывается этим скриптом при каждом запуске: сид
# рядом с бинарником — канал доустановки демона (cmake/manifest_seed.cmake
# копирует его только при отсутствии, живой файл установщика не трогает).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-/data/sd-cpp}"
VER="${2:-$(sed -n 's/^#define LH_VERSION "\(.*\)"\r\?$/\1/p' "$ROOT/src/version.h")}"

[ -n "$VER" ] || { echo "FAIL: не вытащил LH_VERSION из src/version.h"; exit 1; }
[ -x "$SRC/build/bin/sd-server" ] || {
  echo "FAIL: нет бинарника $SRC/build/bin/sd-server — соберите scripts/build_sd_server.sh"; exit 1; }
[ -d "$SRC/examples/server/recipes" ] || {
  echo "FAIL: в исходниках нет examples/server/recipes/ — харвест рецептов не существует"; exit 1; }
PIN="$(git -C "$SRC" rev-parse --short HEAD)"
[ -n "$PIN" ] || { echo "FAIL: пин SRC не читается (git в $SRC)"; exit 1; }

NAME="sd-server-$PIN-linux-x64"
DIST="$ROOT/dist"
STAGE="$(mktemp -d /tmp/sd-asset.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/$NAME"
install -m755 "$SRC/build/bin/sd-server" "$STAGE/$NAME/sd-server"
cp -r "$SRC/examples/server/recipes" "$STAGE/$NAME/recipes"
N=$(ls -1 "$STAGE/$NAME/recipes"/*.json 2>/dev/null | wc -l)
[ "$N" -gt 0 ] || { echo "FAIL: в ассете нет ни одного рецепта"; exit 1; }
install -m644 "$SRC/LICENSE" "$STAGE/$NAME/LICENSE"
printf '%s\n' "$PIN" > "$STAGE/$NAME/VERSION"

mkdir -p "$DIST"
TARBALL="$DIST/$NAME.tar.gz"
tar -czf "$TARBALL" -C "$STAGE" "$NAME"
(cd "$DIST" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
SHA=$(cut -d' ' -f1 "$DIST/$NAME.tar.gz.sha256")
SIZE=$(stat -c%s "$TARBALL")

URL="https://github.com/bkisonka/llmhost/releases/download/v$VER/$NAME.tar.gz"
cat > "$ROOT/manifest-sd.json" <<EOF
{
  "schema": 1,
  "engine": "sd-server",
  "release": "$PIN",
  "note": "Движок изображений (sd-server) устанавливается по требованию командой lhctl engine install sd. Манифест — единственный источник адреса готового архива и его контрольной суммы SHA256; адрес всегда начинается с адреса релизов проекта на GitHub. Сборка собрана из исходного проекта stable-diffusion.cpp (CUDA 12.8, архитектура 86 + PTX) и содержит исполняемый файл, набор рецептов движка, лицензию исходного проекта и файл VERSION с ревизией исходного проекта, из которой собран исполняемый файл.",
  "builds": [
    {
      "id": "cuda12",
      "files": [
        {"url": "$URL", "sha256": "$SHA", "size": $SIZE}
      ]
    }
  ]
}
EOF

echo "готово: $TARBALL"
echo "        sha256: $SHA"
echo "        пин:    $PIN (ревизия stable-diffusion.cpp)"
echo "        манифест: manifest-sd.json (url указывает на релиз v$VER)"
echo "ассет приложить к релизу: $DIST/gh-release-$VER/"
if [ -d "$DIST/gh-release-$VER" ]; then
  cp -f "$TARBALL" "$DIST/$NAME.tar.gz.sha256" "$DIST/gh-release-$VER/"
  echo "скопировано в $DIST/gh-release-$VER/"
fi
