#!/bin/sh
# Подпись релиза llmhost (minisign): подписывает файл SHA256SUMS в каталоге
# релиза. SHA256SUMS генерирует package_release.sh — в нём контрольные суммы
# всех ассетов релиза (тарболл, install.sh, манифесты, движковые ассеты,
# .deb). Подпись — единственное место, где нужен секретный ключ; хранить его
# следует вне машины сборки.
#
#   scripts/sign_release.sh <каталог релиза> [путь к секретному ключу]
#
# Ключ: разово генерируется владельцем (minisign -G -p llmhost.pub -s
# llmhost.key); открытый ключ llmhost.pub публикуется в README и на витрине —
# по нему пользователи проверяют релиз. Другой путь к ключу — переменная
# LLMHOST_SIGN_KEY.
#
# Проверка пользователем (оба файла — ассеты релиза):
#   minisign -Vm SHA256SUMS -p llmhost.pub
#   sha256sum -c SHA256SUMS
set -eu

[ $# -ge 1 ] || { echo "использование: sign_release.sh <каталог релиза> [секретный ключ]" >&2; exit 1; }
DIR="$1"
KEY="${2:-${LLMHOST_SIGN_KEY:-$HOME/.minisign/minisign.key}}"
command -v minisign >/dev/null 2>&1 || { echo "нужен minisign (пакет minisign)" >&2; exit 1; }
[ -f "$DIR/SHA256SUMS" ] || { echo "в $DIR нет SHA256SUMS — сначала scripts/package_release.sh" >&2; exit 1; }
[ -f "$KEY" ] || { echo "нет секретного ключа $KEY — сгенерируйте: minisign -G -p llmhost.pub -s $KEY" >&2; exit 1; }

minisign -Sm "$DIR/SHA256SUMS" -s "$KEY"
echo "Подпись: $DIR/SHA256SUMS.minisig"
echo "Ассеты релиза: SHA256SUMS и SHA256SUMS.minisig — рядом с прочими файлами;"
echo "открытый ключ llmhost.pub должен быть опубликован (README, витрина)."
