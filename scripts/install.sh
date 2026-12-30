#!/bin/sh
# Установщик llmhost (Linux): ставит llmhostd/lhctl и манифесты движков (llama,
# sd, anorthite — два последних для доустановки по потребности) в
# ~/.local/lib/llmhost, симлинк lhctl в ~/.local/bin с записью в PATH и
# systemd user unit. Движки при установке НЕ ставятся: первичный запуск
# lhctl (TUI) предлагает выбрать llama.cpp / anorthite / оба — этот же экран
# работает для пакетных установок (ALT Linux и прочие). Каталог моделей
# спрашивает (умолчание показано) и пишет его в [general] llmhost.conf —
# единый конфиг приложения.
#
# Два способа запуска.
#
# Прозрачный (рекомендуемый): скачать архив релиза и install.sh, проверить
# контрольную сумму, прочитать этот скрипт, запустить его из каталога
# с файлами — всё ставится локально, сеть не нужна:
#
#   curl -LO <адрес релиза>/llmhost-<версия>-linux-x64.tar.gz
#   curl -LO <адрес релиза>/llmhost-<версия>-linux-x64.tar.gz.sha256
#   curl -LO <адрес релиза>/install.sh
#   sha256sum -c llmhost-<версия>-linux-x64.tar.gz.sha256
#   sh install.sh                    # установщик сам найдёт архив рядом
#
# Быстрый (для доверивших): одна команда скачивает и запускает сразу:
#
#   curl -fsSL https://github.com/bkisonka/llmhost/releases/latest/download/install.sh | sh
#
# Локальный режим включается сам, если рядом со скриптом лежит архив релиза
# (llmhost-*-linux-x64.tar.gz с .sha256) или уже распакованные файлы
# (llmhostd, lhctl, manifest.json): скачивание не выполняется.
#
# Флаги:
#   --version ВЕРСИЯ     конкретный релиз (тег) вместо последнего
#   --engine СБОРКА      какую сборку движка ставить: auto (умолчание: первый
#                        cuda-билд из манифеста при живой NVIDIA, иначе vulkan),
#                        идентификатор из манифеста (cuda12, cuda13, vulkan) или
#                        none
#   --no-engine          не ставить движок (синоним --engine none)
#   --no-start           не трогать systemd (запуск вручную: ~/.local/lib/llmhost/llmhostd)
#   --models-dir ПУТЬ    каталог моделей без вопроса (иначе спросит, если есть
#                        терминал; в безлюдной среде — умолчание)
#   --help               эта справка
#
# Обновление = повторный запуск той же команды: демон останавливается, бинари
# заменяются, служба поднимается. Данные и модели не трогаются — они живут в
# ~/.local/share/llmhost (или $LH_DATA_DIR).
#
# Целостность проверяется по SHA256 из ассета <тарболл>.sha256, и проверка
# fail-closed: нет файла или он не похож на хэш — установка отменяется. Осознанно
# поставить без проверки (старый релиз без ассета, зеркало): LLMHOST_ALLOW_NO_SHA256=1.
#
# Переменные окружения (нестандартные случаи, зеркала, испытания):
#   LLMHOST_REPO=owner/name    репозиторий публикации (по умолчанию зашит ниже)
#   LLMHOST_BASE_URL=URL       базовый URL вместо GitHub Releases; тарболл ищется
#                              как <URL>/llmhost-<версия>-linux-x64.tar.gz
#   LLMHOST_DIR=ПУТЬ           куда ставить бинари (по умолчанию ~/.local/lib/llmhost)
#   LLMHOST_BIN_DIR=ПУТЬ       симлинк lhctl + запись в PATH (по умолчанию ~/.local/bin)
#   LLMHOST_MODELS_DIR=ПУТЬ    каталог моделей — то же, что --models-dir
#   LLMHOST_ALLOW_NO_SHA256=1  ставить без контрольной суммы (умолчание — отказ)
#   LLMHOST_FORCE_DOWNLOAD=1   не использовать локальные файлы, скачивать
#
# Скрипт POSIX sh. stdin НЕ читает при запуске через пайп: флаги и переменные
# окружения. Единственный вопрос — каталог моделей: при живом терминале читаем
# /dev/tty (в интерактивном запуске — stdin), иначе тихо берём умолчание.
set -eu

REPO="${LLMHOST_REPO:-bkisonka/llmhost}"
VER=""          # пусто = последний релиз (через GitHub API)
ENGINE="none"   # none (умолчание: выбор движков — первичный запуск lhctl) | auto | <id сборки>
NO_START=0
MODELS_DIR="${LLMHOST_MODELS_DIR:-}"

# Каталог данных — тот же порядок выбора, что у демона (util.cpp app_dir):
# $LH_DATA_DIR → $XDG_DATA_HOME/llmhost → ~/.local/share/llmhost. Считается до
# справки: умолчание каталога моделей печатается в --help вычисленным, а не
# строкой «${LH_DATA_DIR…}» (прежде heredoc был в кавычках и переменная
# оставалась литералом).
if [ -n "${LH_DATA_DIR:-}" ]; then
  DATA_DIR="$LH_DATA_DIR"
elif [ -n "${XDG_DATA_HOME:-}" ] && [ "${XDG_DATA_HOME#/}" != "$XDG_DATA_HOME" ]; then
  DATA_DIR="$XDG_DATA_HOME/llmhost"
else
  DATA_DIR="$HOME/.local/share/llmhost"
fi
CONF="$DATA_DIR/llmhost.conf"
DEFAULT_MODELS_DIR="$DATA_DIR/models"

say() { printf '%s\n' "$*"; }
warn() { printf 'ПРЕДУПРЕЖДЕНИЕ: %s\n' "$*" >&2; }
die() { printf 'ОШИБКА: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
install.sh — установщик llmhost (Linux)

  curl -fsSL https://github.com/bkisonka/llmhost/releases/latest/download/install.sh | sh

Флаги:
  --version ВЕРСИЯ     конкретный релиз (тег) вместо последнего
  --engine СБОРКА      поставить движок llama.cpp без онбординга: auto (первый
                       cuda-билд из манифеста при живой NVIDIA, иначе vulkan),
                       идентификатор сборки (cuda12, cuda13, vulkan)
                       (по умолчанию движки не ставятся — их выбор делает
                       первичный запуск lhctl)
  --no-engine          не ставить движок (совпадает с умолчанием)
  --no-start           не трогать systemd (ручной запуск: ~/.local/lib/llmhost/llmhostd)
  --models-dir ПУТЬ    каталог моделей без вопроса (умолчание:
                       $DEFAULT_MODELS_DIR)

Обновление = повторный запуск той же команды. Данные и модели не трогаются.

Переменные: LLMHOST_REPO=owner/name, LLMHOST_BASE_URL=URL (зеркало),
LLMHOST_DIR=ПУТЬ (по умолчанию ~/.local/lib/llmhost),
LLMHOST_BIN_DIR=ПУТЬ (симлинк lhctl и запись в PATH, по умолчанию ~/.local/bin),
LLMHOST_MODELS_DIR=ПУТЬ (каталог моделей; путь пишется в [general]
llmhost.conf и меняется правкой этого файла),
LLMHOST_ALLOW_NO_SHA256=1 (ставить без контрольной суммы; умолчание — отказ).
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version) [ $# -ge 2 ] || die "--version: укажите версию"; VER="$2"; shift 2 ;;
    --version=*) VER="${1#*=}"; shift ;;
    --engine) [ $# -ge 2 ] || die "--engine: укажите auto, идентификатор сборки (cuda12, cuda13, vulkan) или none"; ENGINE="$2"; shift 2 ;;
    --engine=*) ENGINE="${1#*=}"; shift ;;
    --no-engine) ENGINE="none"; shift ;;
    --no-start) NO_START=1; shift ;;
    --models-dir) [ $# -ge 2 ] || die "--models-dir: укажите путь"; MODELS_DIR="$2"; shift 2 ;;
    --models-dir=*) MODELS_DIR="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "неизвестный аргумент: $1 (справка: install.sh --help)" ;;
  esac
done

# Идентификатор сборки не перечисляем списком: сборки живут в манифесте демона
# (cuda12, cuda13, vulkan и будущие), и lhctl сам сверяет цель со списком до
# установки. Здесь — только форма токена, чтобы не тащить в аргументы мусор.
case "$ENGINE" in
  auto|none) ;;
  *[!a-z0-9._-]*) die "--engine=$ENGINE: ожидалось auto, none или идентификатор сборки (cuda12, cuda13, vulkan)" ;;
esac

command -v curl >/dev/null 2>&1 || die "нужен curl (установите пакет curl)"
command -v sha256sum >/dev/null 2>&1 || die "нужен sha256sum (coreutils)"
command -v tar >/dev/null 2>&1 || die "нужен tar (пакет tar)"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ;;
  aarch64|arm64) die "сборки для arm64 пока нет — пребилды llama.cpp тоже только x64" ;;
  *) die "неизвестная архитектура: $ARCH" ;;
esac

if [ -z "${LLMHOST_BASE_URL:-}" ]; then
  case "$REPO" in */*) ;; *) die "LLMHOST_REPO=$REPO: ожидалось owner/name" ;; esac
fi

# --- Каталог моделей (вопрос + запись в llmhost.conf) -----------------------
# DATA_DIR/CONF/DEFAULT_MODELS_DIR посчитаны выше (до справки).
if [ -z "$MODELS_DIR" ]; then
  answer=""
  if [ -t 0 ]; then
    # Интерактивный запуск (sh install.sh): вопрос читается из stdin.
    printf 'Каталог для скачанных с HuggingFace моделей [%s]: ' \
      "$DEFAULT_MODELS_DIR" >&2
    IFS= read -r answer || answer=""
  elif [ -t 2 ]; then
    # Пайп curl|sh при живом терминале: stdin занят скриптом — читаем /dev/tty.
    printf 'Каталог для скачанных с HuggingFace моделей [%s]: ' \
      "$DEFAULT_MODELS_DIR" >&2
    { IFS= read -r answer < /dev/tty || answer=""; }
  fi
  MODELS_DIR="${answer:-$DEFAULT_MODELS_DIR}"
  if [ -t 0 ] || [ -t 2 ]; then
    say "Каталог моделей: $MODELS_DIR"
  fi
fi
# ~ и относительные пути — в абсолютные: конфиг парсит демон из любого cwd.
case "$MODELS_DIR" in
  "~"*) MODELS_DIR="$HOME${MODELS_DIR#\~}" ;;
  /*) ;;
  *) MODELS_DIR="$PWD/$MODELS_DIR" ;;
esac
# Управляющие символы в путях не пропускаем: значение едет в INI-конфиг
# (строка = значение) и в systemd-юнит.
case "$MODELS_DIR" in *[[:cntrl:]]*) die "путь моделей содержит управляющие символы" ;; esac
case "$DATA_DIR" in
  *[[:cntrl:]]*|*[[:space:]]*|*'"'*|*"'"*|*\\*)
    die "каталог данных ($DATA_DIR) не годится: управляющие символы, пробелы или кавычки недопустимы для строки Environment в systemd-юните" ;;
esac
# Каталог моделей создаётся сразу: конфиг обещает путь, по которому демон будет
# писать, и опечатка (или каталог без прав) должна всплыть здесь, а не на первом
# скачивании модели. Заодно проверяем запись — mkdir мог сработать на готовом,
# но чужом каталоге.
mkdir -p "$MODELS_DIR" || die "не удалось создать каталог моделей: $MODELS_DIR"
[ -w "$MODELS_DIR" ] || die "каталог моделей недоступен для записи: $MODELS_DIR"

# Вписать models-dir в [general] llmhost.conf: заменить существующую строку,
# дописать после заголовка секции или создать блок в начале файла. Существующие
# комментарии и per-model секции не трогаются; прочие ключи демон допишет сам.
# Значение через ENVIRON, не через -v: awk в -v обрабатывает бэкслеши,
# путь с «\» исказился бы (или стал бы инъекцией строки).
write_models_dir() { # $1 = путь conf, $2 = каталог
  if [ ! -f "$1" ] || [ ! -s "$1" ]; then
    {
      printf '# Настройки llmhost. Правится вручную или через lhctl set;\n'
      printf '# [general] применяется демоном на лету (порты — после рестарта).\n'
      printf '[general]\nmodels-dir = %s\n' "$2"
    } > "$1"
    return 0
  fi
  if grep -qE '^[[:space:]]*models-dir[[:space:]]*=' "$1"; then
    VAL="$2" awk '
      BEGIN { v = ENVIRON["VAL"] }
      !done && /^[[:space:]]*models-dir[[:space:]]*=/ { print "models-dir = " v; done = 1; next }
      { print }
    ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
  elif VAL="$2" awk '
      BEGIN { v = ENVIRON["VAL"] }
      !ins && /^[[:space:]]*\[general\][[:space:]]*$/ { print; print "models-dir = " v; ins = 1; next }
      { print }
      END { exit ins ? 0 : 42 }
    ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"; then
    :
  else
    # Секции [general] нет — блок в начало (перед комментариями и секциями).
    { printf '[general]\nmodels-dir = %s\n\n' "$2"; cat "$1"; } > "$1.tmp" \
      && mv "$1.tmp" "$1"
  fi
}


TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
trap 'exit 1' INT TERM

# Значения строкового ключа JSON — по одному на строку, без опоры на формат
# ответа: каждое вхождение ключа достаётся отдельно (grep -o), и компактный
# ответ одной строкой разбирается так же, как ответ с отступами. Разбор
# «последним совпадением на строке» (sed с .* перед ключом) на компактном
# ответе доставлял бы адрес последнего ассета релиза — файла .sha256,
# и поиск заканчивался бы пустотой.
json_string_values() { # $1 = имя ключа; JSON — на stdin, значения — на stdout
  grep -o "\"$1\"[[:space:]]*:[[:space:]]*\"[^\"]*\"" |
    sed 's/^"[^"]*"[[:space:]]*:[[:space:]]*"//; s/"$//'
}

# --- Локальный режим: файлы релиза рядом со скриптом ------------------------
# Прозрачная установка: пользователь скачал архив (с .sha256) или уже
# распаковал его — сеть не нужна, и видно ровно то, что ставится. Включается
# сам, если рядом со скриптом есть файлы релиза; принудительное скачивание —
# LLMHOST_FORCE_DOWNLOAD=1.
SCRIPT_DIR=""
if [ -f "$0" ] && [ "${LLMHOST_FORCE_DOWNLOAD:-}" != 1 ]; then
  SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd)" || SCRIPT_DIR=""
fi
LOCAL_SRC=""
LOCAL_TARBALL=""
if [ -n "$SCRIPT_DIR" ]; then
  if [ -f "$SCRIPT_DIR/llmhostd" ] && [ -f "$SCRIPT_DIR/lhctl" ] \
     && [ -f "$SCRIPT_DIR/manifest.json" ]; then
    LOCAL_SRC="$SCRIPT_DIR"
    say "Локальный режим: файлы релиза лежат рядом со скриптом — скачивание не требуется"
    say "  (целостность проверялась по контрольной сумме архива до распаковки)"
  else
    cand=""
    if [ -n "$VER" ]; then
      [ -f "$SCRIPT_DIR/llmhost-$VER-linux-x64.tar.gz" ] && \
        cand="$SCRIPT_DIR/llmhost-$VER-linux-x64.tar.gz"
      [ -n "$cand" ] || warn "архива llmhost-$VER-linux-x64.tar.gz рядом со скриптом нет — скачаю из сети"
    else
      n=0
      for f in "$SCRIPT_DIR"/llmhost-*-linux-x64.tar.gz; do
        [ -f "$f" ] || continue
        n=$((n + 1))
        cand="$f"
      done
      if [ "$n" -gt 1 ]; then
        die "в $SCRIPT_DIR несколько архивов llmhost — укажите --version ВЕРСИЯ или оставьте один"
      fi
    fi
    if [ -n "$cand" ]; then
      [ -f "$cand.sha256" ] || [ "${LLMHOST_ALLOW_NO_SHA256:-}" = 1 ] ||
        die "рядом с $(basename "$cand") нет файла .sha256 — проверять целостность нечем; скачайте <архив>.sha256 из того же релиза или запустите с LLMHOST_ALLOW_NO_SHA256=1"
      EXPECTED="$(cut -d' ' -f1 "$cand.sha256" | tr -d '\r')"
      ACTUAL="$(sha256sum "$cand" | cut -d' ' -f1)"
      if ! printf '%s' "$EXPECTED" | grep -qE '^[0-9a-fA-F]{64}$'; then
        [ "${LLMHOST_ALLOW_NO_SHA256:-}" = 1 ] ||
          die "файл .sha256 не похож на хэш — установка отменена (осознанно без проверки: LLMHOST_ALLOW_NO_SHA256=1)"
        warn "файл .sha256 не похож на хэш — ставлю без проверки (LLMHOST_ALLOW_NO_SHA256=1)"
      elif [ "$ACTUAL" != "$EXPECTED" ]; then
        die "SHA256 не сошёлся: ожидалось $EXPECTED, получено $ACTUAL — файл НЕ устанавливается"
      else
        say "SHA256 ok: $ACTUAL"
      fi
      LOCAL_TARBALL="$cand"
      say "Локальный режим: ставлю из $(basename "$cand") — скачивание не требуется"
    fi
  fi
fi

# --- Сеть: URL тарболла (только если локальных файлов нет) ------------------
# Через GitHub API — чтобы не зависеть от конвенции имён тегов: берём адрес
# ассета по имени. Без API (BASE_URL) — имя из версии. Имя ищется целиком
# (llmhost-…), а не по суффиксу linux-x64.tar.gz: в релизе рядом лежит и
# архив image-движка sd-server-*-linux-x64.tar.gz с тем же суффиксом, а
# порядок ассетов в ответе не гарантирован — фильтр по суффиксу брал бы
# первый попавшийся.

SRC=""
if [ -n "$LOCAL_SRC" ]; then
  SRC="$LOCAL_SRC"
elif [ -n "$LOCAL_TARBALL" ]; then
  # --no-same-owner: под sudo tar иначе пытается вернуть владельцев из архива.
  mkdir -p "$TMP/unpack"
  tar -xzf "$LOCAL_TARBALL" -C "$TMP/unpack" --no-same-owner
  SRC="$TMP/unpack/$(basename "${LOCAL_TARBALL%.tar.gz}")"
  [ -f "$SRC/llmhostd" ] || SRC="$TMP/unpack"
else
TARBALL=""
URL_TGZ=""
if [ -n "${LLMHOST_BASE_URL:-}" ]; then
  # Зеркало/испытания: тарболл с версией в имени; без --version — алиас без версии.
  if [ -n "$VER" ]; then
    TARBALL="llmhost-$VER-linux-x64.tar.gz"
  else
    TARBALL="llmhost-linux-x64.tar.gz"
  fi
  URL_TGZ="$LLMHOST_BASE_URL/$TARBALL"
else
  API="https://api.github.com/repos/$REPO/releases/latest"
  if [ -n "$VER" ]; then
    API="https://api.github.com/repos/$REPO/releases/tags/$VER"
  fi
  say "Ищу релиз: $API"
  URL_TGZ="$(curl -fsSL --connect-timeout 15 "$API" \
    | json_string_values browser_download_url \
    | grep '/llmhost-[^/]*linux-x64\.tar\.gz$' | head -n 1)" || true
  if [ -z "$URL_TGZ" ]; then
    die "релиз не найден (нет ассета *linux-x64.tar.gz). Проверьте LLMHOST_REPO=$REPO${VER:+ и тег $VER}"
  fi
  TARBALL="$(basename "$URL_TGZ")"
fi

# --- Скачивание и проверка хэша (fail-closed, как при скачивании моделей) ---
# Хэш — обязателен: без него целостность нечем проверить, а подмена тарболла
# означает чужой демон с доступом к моделям. Прежде отсутствие .sha256
# превращалось в «предупреждение и продолжаем» — обещание шапки скрипта
# («скачивает и проверяет SHA256») не выполнялось. Осознанный обход —
# LLMHOST_ALLOW_NO_SHA256=1.
say "Скачиваю $URL_TGZ"
curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 15 -o "$TMP/$TARBALL" "$URL_TGZ"
say "Скачиваю контрольную сумму"
if curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 15 -o "$TMP/$TARBALL.sha256" "$URL_TGZ.sha256"; then
  EXPECTED="$(cut -d' ' -f1 "$TMP/$TARBALL.sha256" | tr -d '\r')"
  ACTUAL="$(sha256sum "$TMP/$TARBALL" | cut -d' ' -f1)"
  if ! printf '%s' "$EXPECTED" | grep -qE '^[0-9a-fA-F]{64}$'; then
    [ "${LLMHOST_ALLOW_NO_SHA256:-}" = 1 ] ||
      die "файл .sha256 не похож на хэш — проверить целостность нечем; установка отменена (осознанно без проверки: LLMHOST_ALLOW_NO_SHA256=1)"
    warn "файл .sha256 не похож на хэш — ставлю без проверки (LLMHOST_ALLOW_NO_SHA256=1)"
  else
    if [ "$ACTUAL" != "$EXPECTED" ]; then
      die "SHA256 не сошёлся: ожидалось $EXPECTED, получено $ACTUAL — файл НЕ устанавливается"
    fi
    say "SHA256 ok: $ACTUAL"
  fi
else
  [ "${LLMHOST_ALLOW_NO_SHA256:-}" = 1 ] ||
    die "нет $URL_TGZ.sha256 — проверить целостность нечем; установка отменена (осознанно без проверки: LLMHOST_ALLOW_NO_SHA256=1)"
  warn "sha256-файл недоступен — ставлю без проверки (LLMHOST_ALLOW_NO_SHA256=1)"
fi

# --- Распаковка -------------------------------------------------------------
# --no-same-owner: под sudo tar иначе пытается вернуть владельцев из архива.
mkdir -p "$TMP/unpack"
tar -xzf "$TMP/$TARBALL" -C "$TMP/unpack" --no-same-owner
SRC="$TMP/unpack/${TARBALL%.tar.gz}"
[ -f "$SRC/llmhostd" ] || SRC="$TMP/unpack"
fi

[ -f "$SRC/llmhostd" ] || die "в релизе нет llmhostd"
[ -f "$SRC/lhctl" ] || die "в релизе нет lhctl"
[ -f "$SRC/manifest.json" ] || die "в релизе нет manifest.json"

# --- Остановка старой версии (если была) ------------------------------------
# cp поверх запущенного бинаря = Text file busy, поэтому сначала стоп.
LLMHOST_DIR="${LLMHOST_DIR:-$HOME/.local/lib/llmhost}"
LLMHOST_BIN_DIR="${LLMHOST_BIN_DIR:-$HOME/.local/bin}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/llmhostd.service"

# Путь установки едет в ExecStart systemd-юнита без кавычек — пробел или кавычка
# там делают юнит нерабочим, а установка при этом «успешна». Лучше отказать
# сразу (каталог данных проверен выше тем же правилом).
case "$LLMHOST_DIR" in
  *[[:cntrl:]]*|*[[:space:]]*|*'"'*|*"'"*)
    die "каталог установки ($LLMHOST_DIR) не годится: пробелы, кавычки и управляющие символы недопустимы для ExecStart systemd-юнита (LLMHOST_DIR)" ;;
esac

if [ "$NO_START" = 0 ]; then
  if [ -f "$UNIT" ] && systemctl --user stop llmhostd.service >/dev/null 2>&1; then
    say "Остановлена служба llmhostd.service"
  elif [ -x "$LLMHOST_DIR/lhctl" ]; then
    "$LLMHOST_DIR/lhctl" quit >/dev/null 2>&1 || true
    say "Демон остановлен через lhctl quit (если был запущен)"
  fi
fi

# --- Установка файлов -------------------------------------------------------
mkdir -p "$LLMHOST_DIR" "$LLMHOST_BIN_DIR"
cp -f "$SRC/llmhostd" "$SRC/lhctl" "$SRC/manifest.json" "$LLMHOST_DIR/"
# Манифест доустановки image-движка (lhctl engine install sd): необязателен —
# тарболлы прежних версий его не несут, без него доустановка честно отказывает.
if [ -f "$SRC/manifest-sd.json" ]; then
  cp -f "$SRC/manifest-sd.json" "$LLMHOST_DIR/"
fi
# Манифест доустановки anorthite (lhctl engine install anorthite) — та же
# схема. Паки моделей остаются .basalt — формат контейнера исходного проекта.
if [ -f "$SRC/manifest-anorthite.json" ]; then
  cp -f "$SRC/manifest-anorthite.json" "$LLMHOST_DIR/"
fi
chmod 755 "$LLMHOST_DIR/llmhostd" "$LLMHOST_DIR/lhctl"
for f in README.md RELEASE_NOTES.txt LICENSE; do
  if [ -f "$SRC/$f" ]; then
    cp -f "$SRC/$f" "$LLMHOST_DIR/"
  fi
done
ln -sf "$LLMHOST_DIR/lhctl" "$LLMHOST_BIN_DIR/lhctl"
say "Установлено: $LLMHOST_DIR (lhctl: $LLMHOST_BIN_DIR/lhctl)"

# --- Конфиг: каталог моделей в llmhost.conf ---------------------------------
mkdir -p "$DATA_DIR"
write_models_dir "$CONF" "$MODELS_DIR"
say "Конфиг: $CONF (models-dir = $MODELS_DIR)"
say "Поменять потом можно правкой этого файла — ключ models-dir в [general]"

# --- PATH: чтобы lhctl работал из любой оболочки ----------------------------
# Симлинк — только lhctl: демон юнит запускает по абсолютному пути из юнита,
# а llmhostd в PATH провоцирует ручные запуски мимо systemd.
ensure_path() { # $1 = файл; идемпотентно по литералу пути
  if grep -qF -- "$LLMHOST_BIN_DIR" "$1" 2>/dev/null; then
    return 0
  fi
  # Недоступный на запись rc-файл (симлинк в чужой каталог, ro-home) не повод
  # валить установку: бинари уже на месте, PATH — удобство.
  if printf '\n# llmhost (install.sh): CLI-клиент lhctl\nexport PATH="%s:$PATH"\n' \
      "$LLMHOST_BIN_DIR" >> "$1" 2>/dev/null; then
    say "PATH: $LLMHOST_BIN_DIR дописан в $1 (вступит в силу в новой сессии)"
  else
    warn "не удалось дописать PATH в $1 — добавьте вручную: export PATH=\"$LLMHOST_BIN_DIR:\$PATH\""
  fi
}

case ":$PATH:" in
  *":$LLMHOST_BIN_DIR:"*)
    say "PATH уже содержит $LLMHOST_BIN_DIR"
    ;;
  *)
    export PATH="$LLMHOST_BIN_DIR:$PATH"
    ensure_path "$HOME/.profile"               # login-шеллы (SSH), создаст при отсутствии
    if [ -f "$HOME/.bash_profile" ]; then      # если есть, он затеняет .profile у bash
      ensure_path "$HOME/.bash_profile"
    fi
    case "${SHELL:-}" in
      *zsh) ensure_path "${ZDOTDIR:-$HOME}/.zprofile" ;;
    esac
    ;;
esac

# --- systemd user unit (та же схема, что scripts/install-systemd.sh) --------
if [ "$NO_START" = 0 ] && command -v systemctl >/dev/null 2>&1; then
  # Данные демона должны лечь туда же, куда установщик писал llmhost.conf:
  # user-менеджер systemd не наследует шелловый LH_DATA_DIR.
  LH_DATA_DIR_ENV=""
  if [ -n "${LH_DATA_DIR:-}" ]; then
    LH_DATA_DIR_ENV="Environment=LH_DATA_DIR=$LH_DATA_DIR"
  fi
  # daemon-reload работает только при живом user-менеджере — он же и проверка.
  if mkdir -p "$UNIT_DIR" && systemctl --user daemon-reload >/dev/null 2>&1; then
    cat > "$UNIT" <<EOF
# llmhostd — headless-демон llmhost (OpenAI + control API).
# Сгенерировано install.sh; правки сюда — и systemctl --user daemon-reload.
[Unit]
Description=llmhostd — локальный LLM-супервизор
After=network-online.target
Wants=network-online.target
# Защита от рестарт-лупа (например, чужой процесс держит pid-файл):
# 5 неудачных стартов за 30 с — юнит в failed, и это видно.
StartLimitIntervalSec=30
StartLimitBurst=5

[Service]
ExecStart=$LLMHOST_DIR/llmhostd
${LH_DATA_DIR_ENV:-}
# Лог и в файл (ротация 1 МиБ), и в stderr → journalctl --user -u llmhostd.
Environment=LH_LOG_STDERR=1
# ВСЕГДА поднимать: чистый выход (lhctl quit, SIGTERM) — тоже авария для
# серверного демона. Единственный штатный способ остановить — systemctl --user stop.
Restart=always
RestartSec=2
# Дети не переживают родителя (замена Windows Job Object): стоп/рестарт юнита
# убивает всё дерево — llama-server, роутер и его детей-моделей.
KillMode=control-group
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now llmhostd.service
    say "Служба установлена и запущена: systemctl --user status llmhostd"
    say "Чтобы служба поднималась без входа в сессию (headless): loginctl enable-linger"
  else
    warn "systemd user-сессия недоступна — запустите вручную: $LLMHOST_DIR/llmhostd"
  fi
fi

# --- Движок llama.cpp (демон сам качает его по manifest.json) ----------------
# Адрес демона ЭТОЙ установки: порт — из [general] control-port конфига, токен —
# из $DATA_DIR/token.txt. Прежде lhctl звали как есть: он искал токен в
# XDG/~/local/share и стучался на 7331, поэтому при LH_DATA_DIR (документированная
# переменная) или нестандартном порте проверка всегда проваливалась — установщик
# сообщал «демон не отвечает» при живом демоне и тихо не ставил движок.
ctl_port_of() { # $1 = conf; пусто — ключа нет
  awk -F= '
    /^[[:space:]]*\[/ { s = $1; gsub(/[][[:space:]]/, "", s); next }
    s == "general" && $1 ~ /^[[:space:]]*control-port[[:space:]]*$/ {
      v = $2; gsub(/[[:space:]]/, "", v); print v; exit
    }
  ' "$1" 2>/dev/null || true
}
CTL_PORT="$(ctl_port_of "$CONF")"
case "$CTL_PORT" in ''|*[!0-9]*) CTL_PORT=7331 ;; esac
CTL_TOKEN=""
if [ -f "$DATA_DIR/token.txt" ]; then
  CTL_TOKEN="$(cat "$DATA_DIR/token.txt" 2>/dev/null || true)"
fi
lhctl_own() { # вызов lhctl своей установки в свой демон
  LHCTL_PORT="$CTL_PORT" LHCTL_TOKEN="$CTL_TOKEN" "$LLMHOST_DIR/lhctl" "$@"
}
daemon_up() { lhctl_own status >/dev/null 2>&1; }

# Идентификаторы сборок — из манифеста ДЕМОНА (GET /v0/engine), а не из головы
# установщика: в манифесте живут cuda12, cuda13 и vulkan, и «первый cuda-билд» —
# то же правило, что у демона (engine.cpp default_build). Захардкоженный cuda12
# расходился с манифестом, а `--engine cuda13` отвергался вовсе. Источник —
# API, не вывод lhctl: человекочитаемый текст формата не обещает. Разбор —
# тот же json_string_values: сейчас ответ печатается с отступами, но список
# сборок не обязан зависеть от формата ответа.
engine_ids() {
  curl -fsS --connect-timeout 5 --max-time 10 \
    -H "Authorization: Bearer $CTL_TOKEN" \
    "http://127.0.0.1:$CTL_PORT/v0/engine" 2>/dev/null |
    json_string_values id
}
resolve_engine() { # auto → конкретный идентификатор (или cuda12/vulkan, если демон молчит)
  [ "$ENGINE" = "auto" ] || return 0
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    cand="$(engine_ids | grep '^cuda' | head -n 1)"
    ENGINE="${cand:-cuda12}"
  else
    ENGINE="vulkan"
  fi
}

if [ "$ENGINE" = "none" ]; then
  say "Движки не ставились — выбор сделает первичный запуск:"
  say "  $LLMHOST_BIN_DIR/lhctl  (TUI предложит llama.cpp / anorthite / оба)"
elif [ "$NO_START" = 1 ] && ! daemon_up; then
  # --no-start значит «не трогать systemd», а не «не ставить движок»: если демон
  # уже поднят вручную, движок ставим; если нет — честно говорим, что делать.
  resolve_engine
  say "Движок не ставился: демон ещё не запущен (--no-start)."
  say "  После запуска: $LLMHOST_BIN_DIR/lhctl engine install $ENGINE"
elif daemon_up; then
  resolve_engine
  say "Устанавливаю движок ($ENGINE) — крупная загрузка, это займёт время"
  if lhctl_own engine install "$ENGINE"; then
    say "Движок $ENGINE установлен"
  else
    warn "движок не поставился — позже вручную: LHCTL_PORT=$CTL_PORT $LLMHOST_BIN_DIR/lhctl engine install $ENGINE"
  fi
else
  warn "демон не отвечает на 127.0.0.1:$CTL_PORT — движок не ставился. Порт и токен своей установки: LHCTL_PORT=$CTL_PORT, $DATA_DIR/token.txt"
fi

# Демон, переживший замену файлов, работает на старом образе: смена вступит в
# силу только после перезапуска — молчать об этом значит обещать новую версию.
if daemon_up; then
  if [ "$NO_START" = 0 ] && [ -f "$UNIT" ] && command -v systemctl >/dev/null 2>&1; then
    : # служба перезапущена выше (enable --now)
  else
    warn "демон работает на прежних бинарях — новая версия вступит в силу после перезапуска (systemctl --user restart llmhostd или lhctl quit)"
  fi
fi

# --- Итог -------------------------------------------------------------------
say
say "Готово. Дальше:"
say "  $LLMHOST_BIN_DIR/lhctl               — интерфейс управления; на первом"
say "                                       запуске предложит выбрать движки"
say "                                       (llama.cpp / anorthite / оба)"
say "  $LLMHOST_BIN_DIR/lhctl status        — состояние демона"
say "  $LLMHOST_BIN_DIR/lhctl pull <модель> — скачать модель (в $MODELS_DIR)"
say "  $LLMHOST_BIN_DIR/lhctl chat <модель> — диалог в терминале"
say "Данные: $DATA_DIR (движок, модели, лог); конфиг — $CONF"
say "Настройки: lhctl set — таблица и запись; правка $CONF применяется на лету"
say "Справка: $LLMHOST_DIR/README.md (раздел Linux; LAN-доступ — «Внешняя служба»)"
