#!/usr/bin/env bash
# Сборка Linux-релиза: статический билд + тесты -> dist/llmhost-<ver>-linux-x64.tar.gz
# (+ .sha256); ассеты для GitHub Releases копируются в dist/gh-release-<ver>/
# (аналог scripts/package_release.bat, который пакует Windows-zip).
#
#   scripts/package_release.sh [ВЕРСИЯ]        # по умолчанию — текущая (LH_VERSION)
#
# На GitHub Releases загрузить из dist/gh-release-<ver>/ четыре ассета:
# install.sh, llmhost-<ver>-linux-x64.tar.gz, llmhost-<ver>-linux-x64.tar.gz.sha256
# и манифест; заметки — в тело релиза (полный текст в RELEASE_NOTES.txt
# внутри тарболла).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER="${1:-$(tr -d '\r' < "$ROOT/src/version.h" | sed -n 's/^#define LH_VERSION "\(.*\)"$/\1/p')}"
[ -n "$VER" ] || { echo "ОШИБКА: не извлёк LH_VERSION из src/version.h" >&2; exit 1; }
NAME="llmhost-$VER-linux-x64"
DIST="$ROOT/dist"
BUILD="$ROOT/build-linux-pkg"

# 1. Статический билд в отдельном каталоге (рабочий build-linux не трогаем).
echo "== Сборка (Release, LLMHOST_STATIC=ON): $BUILD"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLLMHOST_STATIC=ON
cmake --build "$BUILD" -j"$(nproc)"

# 2. Юнит-тесты (тестовые таргеты не линкуются статически — им статика не нужна).
echo "== Тесты"
ctest --test-dir "$BUILD" --output-on-failure

# 3. Стейджинг: только нужное пользователю (как в Windows-zip).
#    Манифест — с публичной note (scripts/showcase_texts.py, общий с
#    экспортёром витрины источник переписываний): репозиторная note несёт
#    историю пинов и нарратив рабочего окружения — в релиз она не едет.
STAGE="$DIST/$NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE"
PUBTMP="$(mktemp -d /tmp/showcase-texts.XXXXXX)"
trap 'rm -rf "$PUBTMP"' EXIT
python3 "$ROOT/scripts/showcase_texts.py" "$PUBTMP"
install -m755 "$BUILD/llmhostd" "$STAGE/llmhostd"
install -m755 "$BUILD/lhctl" "$STAGE/lhctl"
install -m644 "$PUBTMP/manifest.json" "$STAGE/manifest.json"
# Манифест доустановки image-движка: демон читает его рядом с бинарником —
# без него «lhctl engine install sd» отказывает «нет сборок». Note в репо
# публично-чистая, переписывание не нужно.
install -m644 "$ROOT/manifest-sd.json" "$STAGE/manifest-sd.json"
install -m644 "$ROOT/README.md" "$STAGE/README.md"
# Языковые варианты README: ссылки-переключатель в README.md работают
# и в тарболле (docs/ рядом с корнем архива).
mkdir -p "$STAGE/docs"
for f in README.en.md README.zh.md README.pt-br.md; do
  install -m644 "$ROOT/docs/$f" "$STAGE/docs/$f"
done
# Скриншоты (главный экран и художники) с версионированными именами:
# в архиве ссылка обязана работать так же, как на GitHub.
install -m644 "$ROOT/docs/tui-main-0.7.0.png" "$STAGE/docs/tui-main-0.7.0.png"
install -m644 "$ROOT/docs/tui-images-0.7.0.png" "$STAGE/docs/tui-images-0.7.0.png"
install -m644 "$ROOT/RELEASE_NOTES.txt" "$STAGE/RELEASE_NOTES.txt"
install -m644 "$ROOT/LICENSE" "$STAGE/LICENSE"
install -m644 "$ROOT/scripts/install.sh" "$STAGE/install.sh"

# Проверка, что бинари действительно статические (ldd на статику отвечает
# «not a dynamic executable» и ненулевой код).
for bin in llmhostd lhctl; do
  if ldd "$STAGE/$bin" >/dev/null 2>&1; then
    echo "ОШИБКА: $STAGE/$bin не статический" >&2
    exit 1
  fi
done

# 4. Тарболл + sha256 (внутри тарболла — папка с именем релиза).
mkdir -p "$DIST"
TARBALL="$DIST/$NAME.tar.gz"
tar -czf "$TARBALL" -C "$DIST" "$NAME"
(cd "$DIST" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")

# 5. Ассеты для GitHub Releases (4: тарболл, .sha256, install.sh, манифест;
#    + sd-ассет доустановки image-движка, если тот собран —
#    scripts/package_sd_asset.sh, и его .sha256).
GH="$DIST/gh-release-$VER"
mkdir -p "$GH"
cp -f "$TARBALL" "$DIST/$NAME.tar.gz.sha256" "$ROOT/scripts/install.sh" "$GH/"
install -m644 "$PUBTMP/manifest.json" "$GH/manifest.json"
SD_ASSET=""
shopt -s nullglob
SD_GLOB=("$DIST"/sd-server-*-linux-x64.tar.gz)
shopt -u nullglob
if [ ${#SD_GLOB[@]} -gt 1 ]; then
  # Релизный пакер обязан быть тупым и громким: выбор «первого попавшегося»
  # прилипал бы произвольный пин (аудит 01.12, М1).
  echo "ОШИБКА: в dist/ несколько sd-ассетов — оставьте один, соответствующий manifest-sd.json:" >&2
  printf '  %s\n' "${SD_GLOB[@]}" >&2
  exit 1
fi
[ ${#SD_GLOB[@]} -eq 1 ] && SD_ASSET="${SD_GLOB[0]}"
if [ -n "$SD_ASSET" ]; then
  cp -f "$SD_ASSET" "$SD_ASSET.sha256" "$GH/"
fi

echo
echo "Готово: $TARBALL"
cat "$DIST/$NAME.tar.gz.sha256"
if [ -n "$SD_ASSET" ]; then
  echo "sd-ассет: $SD_ASSET (манифест manifest-sd.json ссылается на него)"
fi
echo "Ассеты для релиза: $GH (install.sh, тарболл, sha256, манифест[+sd-ассет])"
