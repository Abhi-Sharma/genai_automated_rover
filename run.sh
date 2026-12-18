#!/usr/bin/env bash
# Start the Webots world if it is not already waiting, then run the rover controller.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:0}"
PYTHON_BIN="${PYTHON:-python3}"
WEBOTS_PID=""
export ROVER_MISSION_UI_ENABLED="${ROVER_MISSION_UI_ENABLED:-1}"
export ROVER_MISSION_UI_PORT="${ROVER_MISSION_UI_PORT:-8765}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

# Keep a reusable environment for machines that do not already have the rover
# dependencies. Existing Python installations are left alone when imports work.
if ! "$PYTHON_BIN" -c 'import cv2, matplotlib, numpy, sklearn, torch, transformers, safetensors' >/dev/null 2>&1; then
  VENV_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/genai_automated_rover/venv"
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    mkdir -p "$(dirname "$VENV_DIR")"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  if ! "$VENV_DIR/bin/python" -c 'import cv2, matplotlib, numpy, sklearn, torch, transformers, safetensors' >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install -r "$ROOT/requirements.txt"
  fi
  PYTHON_BIN="$VENV_DIR/bin/python"
fi

# Catch syntax errors before opening Webots, which otherwise stays at its
# controller connection screen after a Python import fails.
"$PYTHON_BIN" - "$ROOT" <<'PY'
import ast
from pathlib import Path
import sys

root = Path(sys.argv[1])
for source in sorted((root / "controllers").rglob("*.py")):
    ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
PY

port_open() {
  "$PYTHON_BIN" -c 'import socket; s=socket.socket(); s.settimeout(.2); result=s.connect_ex(("127.0.0.1",1234)); s.close(); raise SystemExit(result != 0)' 2>/dev/null
}

wait_for_webots() {
  local pid="$1"
  for _ in $(seq 1 60); do
    if port_open; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" || true
      return 1
    fi
    sleep 1
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  return 1
}

cleanup() {
  if [[ -n "$WEBOTS_PID" ]] && kill -0 "$WEBOTS_PID" 2>/dev/null; then
    kill "$WEBOTS_PID" 2>/dev/null || true
    wait "$WEBOTS_PID" 2>/dev/null || true
  fi
}
# Keep Webots open if the Python controller exits unexpectedly so its error
# state remains visible and the controller can be restarted. Stop the child
# only when the user explicitly interrupts the launcher.
trap cleanup INT TERM

start_webots_directly() {
  local snap_root="/snap/webots/current"
  local webots_home="$snap_root/usr/share/webots"
  local binary="$webots_home/bin/webots-bin"
  local core_libs="/snap/core22/current/usr/lib/x86_64-linux-gnu"
  local runtime_libs="${TMPDIR:-/tmp}/webots-runtime-libs-${UID}"

  if [[ ! -x "$binary" || ! -d "$core_libs" ]]; then
    return 1
  fi

  mkdir -p "$runtime_libs"
  for library in libpcre.so.3 libbsd.so.0 libmd.so.0; do
    if [[ -e "$core_libs/$library" ]]; then
      ln -sf "$core_libs/$library" "$runtime_libs/$library"
    fi
  done
  if [[ -e "$snap_root/usr/lib/x86_64-linux-gnu/libsndio.so.7" ]]; then
    ln -sf "$snap_root/usr/lib/x86_64-linux-gnu/libsndio.so.7" "$runtime_libs/libsndio.so.7"
  fi

  export WEBOTS_HOME="$webots_home"
  export QT_QPA_PLATFORM=xcb
  export QT_PLUGIN_PATH="$webots_home/lib/webots/qt/plugins"
  export QML2_IMPORT_PATH="$webots_home/lib/webots/qt/qml"
  export LD_LIBRARY_PATH="$runtime_libs:$snap_root/usr/lib/x86_64-linux-gnu:$webots_home/lib/webots${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$binary" --stdout --stderr --batch --mode=realtime "$ROOT/worlds/project_world.wbt" &
  WEBOTS_PID=$!
  wait_for_webots "$WEBOTS_PID"
}

if ! port_open; then
  echo "Starting Webots..."
  WEBOTS_EXECUTABLE="${WEBOTS_EXECUTABLE:-$(command -v webots || true)}"
  if [[ -z "$WEBOTS_EXECUTABLE" ]]; then
    if ! start_webots_directly; then
      echo "Webots was not found. Install Webots or set WEBOTS_EXECUTABLE." >&2
      exit 1
    fi
  else
    "$WEBOTS_EXECUTABLE" --stdout --stderr --batch --mode=realtime "$ROOT/worlds/project_world.wbt" &
    WEBOTS_PID=$!
    if ! wait_for_webots "$WEBOTS_PID"; then
      echo "Webots wrapper failed; trying the bundled Webots binary directly..." >&2
      if ! start_webots_directly; then
        echo "Webots did not open controller port 1234. Check that the desktop display is available." >&2
        exit 1
      fi
    fi
  fi
fi

"$PYTHON_BIN" -u "$ROOT/controllers/main/main.py"
