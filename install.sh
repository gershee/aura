#!/bin/sh
set -eu

# Aura one-command installer (POSIX sh, idempotent, curl | sh friendly)
AURA_HOME_DIR="${AURA_HOME:-$HOME/.aura}"
VENV_DIR="$AURA_HOME_DIR/venv"
BIN_DIR="$HOME/.local/bin"
AURA_REPO_URL="${AURA_REPO_URL:-https://github.com/aura-health/aura.git}"
AURA_EXTRAS="${AURA_EXTRAS:-}"

log() {
  printf '%s\n' "$*"
}

die() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

# Detect if install.sh is sitting inside a local repo checkout
SCRIPT_DIR=""
if [ -n "${0:-}" ] && [ -f "$0" ]; then
  SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
fi

INSTALL_TARGET="$AURA_REPO_URL"
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  INSTALL_TARGET="$SCRIPT_DIR"
fi

# Verify Python >= 3.10
PYTHON_BIN=""
for cand in "${AURA_PYTHON:-}" python3 python3.13 python3.12 python3.11 python3.10; do
  [ -n "$cand" ] || continue
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PYTHON_BIN="$cand"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ] && ! command -v uv >/dev/null 2>&1; then
  die "Python 3.10+ (or uv) is required."
fi

mkdir -p "$AURA_HOME_DIR" "$BIN_DIR"

PKG_SPEC="$INSTALL_TARGET"
if [ -n "$AURA_EXTRAS" ]; then
  PKG_SPEC="${INSTALL_TARGET}[${AURA_EXTRAS}]"
fi

if command -v uv >/dev/null 2>&1; then
  log "Using uv to prepare $VENV_DIR..."
  if [ ! -d "$VENV_DIR" ]; then
    if [ -n "$PYTHON_BIN" ]; then
      uv venv --python "$PYTHON_BIN" "$VENV_DIR"
    else
      uv venv --python 3.12 "$VENV_DIR"
    fi
  fi
  if [ -d "$INSTALL_TARGET" ]; then
    if [ -n "${UV_CACHE_DIR:-}" ]; then
      uv pip install --offline --python "$VENV_DIR/bin/python" "$PKG_SPEC" || uv pip install --python "$VENV_DIR/bin/python" "$PKG_SPEC"
    else
      uv pip install --python "$VENV_DIR/bin/python" "$PKG_SPEC"
    fi
  else
    uv pip install --python "$VENV_DIR/bin/python" "git+$PKG_SPEC"
  fi
else
  log "Using $PYTHON_BIN to prepare $VENV_DIR..."
  if [ ! -d "$VENV_DIR" ]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
  if [ -d "$INSTALL_TARGET" ]; then
    "$VENV_DIR/bin/pip" install "$PKG_SPEC"
  else
    "$VENV_DIR/bin/pip" install "git+$PKG_SPEC"
  fi
fi

ln -sf "$VENV_DIR/bin/aura" "$BIN_DIR/aura"
log "Installed aura CLI at $BIN_DIR/aura"

case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *) log "Note: add $BIN_DIR to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")." ;;
esac

log "Launching aura setup..."
exec "$VENV_DIR/bin/aura" setup "$@"
