#!/usr/bin/env bash
# Сборка .deb пакета llmhost из staged-каталога релиза (результат
# package_release.sh: llmhostd, lhctl, manifest.json, manifest-sd.json,
# manifest-anorthite.json, RELEASE_NOTES.txt, LICENSE, README.md).
#
#   scripts/build_deb.sh <staged-каталог> <версия> [выходной-каталог]
#
# Раскладка пакета повторяет пользовательскую установку в масштабе системы:
#   /usr/lib/llmhost/  — llmhostd, lhctl, манифесты движков (демон ищет
#                        манифесты рядом с исполняемым файлом);
#   /usr/bin/lhctl     — символическая ссылка на ../lib/llmhost/lhctl
#                        (сам llmhostd в PATH не выносится — демон запускается
#                        службой по абсолютному пути);
#   /usr/share/llmhost/install-systemd.sh — регистрация службы пользователя
#                        (юнит ссылается на /usr/lib/llmhost/llmhostd);
#   /usr/share/doc/llmhost/ — RELEASE_NOTES.txt, LICENSE, README.md.
# Служба при установке пакета НЕ регистрируется: llmhost — приложение
# пользователя (данные в ~/.local/share/llmhost), регистрацию выполняет
# владелец сессии командой из подсказки postinst.
#
# Результат: llmhost_<версия>_amd64.deb в выходном каталоге (по умолчанию
# dist/). Пакет собирается из статических бинарей релиза — без зависимостей.
set -euo pipefail

[ $# -ge 2 ] || { echo "использование: build_deb.sh <staged-каталог> <версия> [выходной-каталог]" >&2; exit 1; }
STAGE="$1"; VER="$2"; OUT="${3:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/dist}"
command -v dpkg-deb >/dev/null 2>&1 || { echo "нужен dpkg-deb (пакет dpkg-dev)" >&2; exit 1; }
[ -x "$STAGE/llmhostd" ] && [ -x "$STAGE/lhctl" ] && [ -f "$STAGE/manifest.json" ] ||
  { echo "в $STAGE нет llmhostd/lhctl/manifest.json — ожидается staged-каталог package_release.sh" >&2; exit 1; }

# Maintainer: LLMHOST_DEB_MAINTAINER — целиком (имя и адрес в угловых скобках);
# без него — личность из git-конфигурации репозитория.
if [ -n "${LLMHOST_DEB_MAINTAINER:-}" ]; then
  MAINTAINER="$LLMHOST_DEB_MAINTAINER"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  NAME="$(git -C "$ROOT" config user.name 2>/dev/null || echo llmhost)"
  EMAIL="$(git -C "$ROOT" config user.email 2>/dev/null || echo noreply@example.com)"
  MAINTAINER="$NAME <$EMAIL>"
fi

PKG="$(mktemp -d /tmp/llmhost-deb.XXXXXX)"
trap 'rm -rf "$PKG"' EXIT

mkdir -p "$PKG/usr/lib/llmhost" "$PKG/usr/bin" \
         "$PKG/usr/share/llmhost" "$PKG/usr/share/doc/llmhost" "$PKG/DEBIAN"
install -m755 "$STAGE/llmhostd" "$STAGE/lhctl" "$PKG/usr/lib/llmhost/"
install -m644 "$STAGE/manifest.json" "$STAGE/manifest-sd.json" \
              "$STAGE/manifest-anorthite.json" "$PKG/usr/lib/llmhost/"
ln -s ../lib/llmhost/lhctl "$PKG/usr/bin/lhctl"
install -m644 "$STAGE/RELEASE_NOTES.txt" "$STAGE/LICENSE" "$STAGE/README.md" \
              "$PKG/usr/share/doc/llmhost/"

# Регистрация службы пользователя: юнит ссылается на бинарь из пакета.
# Служба при установке пакета не регистрируется — это делает владелец сессии.
cat > "$PKG/usr/share/llmhost/install-systemd.sh" <<'UNIT'
#!/bin/sh
# Регистрация llmhostd как systemd user-службы для пакетной установки
# (бинарь — /usr/lib/llmhost/llmhostd). Запуск от пользователя, который будет
# работать с приложением: служба и данные живут в его домашнем каталоге.
#   /usr/share/llmhost/install-systemd.sh [--no-start]
# Данные: ~/.local/share/llmhost (LH_DATA_DIR задаёт другое место и
# прописывается в юнит). Конфиг: <данные>/llmhost.conf.
set -eu
NO_START=0
[ "${1:-}" = "--no-start" ] && { NO_START=1; shift; }
EXE=/usr/lib/llmhost/llmhostd
[ -x "$EXE" ] || { echo "нет исполняемого $EXE (пакет llmhost установлен?)" >&2; exit 1; }
if [ -n "${LH_DATA_DIR:-}" ]; then
  case "$LH_DATA_DIR" in *[[:cntrl:]]*|*'"'*) echo "LH_DATA_DIR: недопустимые символы" >&2; exit 1 ;; esac
fi
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
ENV_LINE=""
[ -n "${LH_DATA_DIR:-}" ] && ENV_LINE="Environment=LH_DATA_DIR=$LH_DATA_DIR"
cat > "$UNIT_DIR/llmhostd.service" <<EOF
# llmhostd — демон llmhost (OpenAI :7330 + control :7331); пакетная установка.
[Unit]
Description=llmhostd — локальный LLM-супервизор
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=30
StartLimitBurst=5

[Service]
ExecStart=$EXE
${ENV_LINE}
Environment=LH_LOG_STDERR=1
Restart=always
RestartSec=2
KillMode=control-group
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
echo "юнит записан: $UNIT_DIR/llmhostd.service ($EXE)"
if [ "$NO_START" = 1 ]; then
  echo "запуск не выполнен (--no-start): systemctl --user enable --now llmhostd"
else
  systemctl --user enable --now llmhostd
fi
echo "чтобы служба поднималась при старте машины: loginctl enable-linger"
UNIT
chmod 755 "$PKG/usr/share/llmhost/install-systemd.sh"

cat > "$PKG/DEBIAN/control" <<EOF
Package: llmhost
Version: $VER
Section: net
Priority: optional
Architecture: amd64
Maintainer: $MAINTAINER
Description: локальный запуск больших языковых моделей и генерации изображений
 llmhost — служба и консольный клиент для локального выполнения LLM
 на видеокартах NVIDIA: автоматический подбор параметров загрузки,
 несколько моделей одновременно, OpenAI-совместимый API с токеном доступа.
 Движки (llama.cpp, basalt, sd-server) устанавливаются приложением
 самостоятельно по манифестам с проверкой контрольных сумм.
EOF

cat > "$PKG/DEBIAN/postinst" <<'POST'
#!/bin/sh
set -e
echo "llmhost установлен. Дальше (от имени пользователя):"
echo "  /usr/share/llmhost/install-systemd.sh   # регистрация и запуск службы"
echo "  lhctl                                    # интерфейс управления;"
echo "                                           # первый запуск предложит движки"
echo "  lhctl pull <модель>                      # скачивание модели"
POST
chmod 755 "$PKG/DEBIAN/postinst"

mkdir -p "$OUT"
DEB="$OUT/llmhost_${VER}_amd64.deb"
dpkg-deb --build --root-owner-group "$PKG" "$DEB"
# --info без pipe: SIGPIPE от head при pipefail убивал dpkg-deb после сборки
# и ронял весь пакер (выход 141 на шаге 6).
dpkg-deb --info "$DEB"
echo "Готово: $DEB"
