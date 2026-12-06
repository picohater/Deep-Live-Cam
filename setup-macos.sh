#!/usr/bin/env bash
# One-shot macOS setup + launch for Deep-Live-Cam.
# Idempotent: re-running only does what is missing.
#   ./setup-macos.sh            # set up, verify, launch with CoreML
#   ./setup-macos.sh --no-run   # set up and verify only
set -euo pipefail

cd "$(dirname "$0")"
VENV=.venv
RUN=1
[[ "${1:-}" == "--no-run" ]] && RUN=0

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || fail "this script is for macOS"
ARCH="$(uname -m)"
say "macOS $(sw_vers -productVersion) on $ARCH"

# 1. Python >= 3.11 (3.14 preferred, per README)
find_python() {
  for c in python3.14 python3.13 python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      command -v "$c"; return 0
    fi
  done
  return 1
}
if [[ ! -x "$VENV/bin/python" ]]; then
  PY="$(find_python)" || {
    command -v brew >/dev/null || fail "Python >= 3.11 not found and Homebrew is missing. Install Python 3.14 first."
    say "Installing Python 3.14 via Homebrew"
    brew install python@3.14
    PY="$(find_python)" || fail "Python install failed"
  }
  say "Creating virtualenv with $PY"
  "$PY" -m venv "$VENV"
fi
say "Using $("$VENV/bin/python" --version) in $VENV"

# 2. Python dependencies
say "Installing/updating dependencies (requirements.txt)"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
if "$VENV/bin/python" -m pip show onnxruntime-silicon >/dev/null 2>&1; then
  say "Removing onnxruntime-silicon (shadows the official onnxruntime)"
  "$VENV/bin/python" -m pip uninstall -y onnxruntime-silicon
fi
"$VENV/bin/python" -m pip install --quiet -r requirements.txt

# 3. ffmpeg (needed for video targets, not for live camera)
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null; then
    say "Installing ffmpeg via Homebrew"; brew install ffmpeg
  else
    printf 'Warning: ffmpeg not found; video processing will not work.\n' >&2
  fi
fi

# 4. Models (URLs from models/instructions.txt)
HF=https://huggingface.co/hacksider/deep-live-cam/resolve/main
for m in inswapper_128_fp16.onnx gfpgan-1024.onnx; do
  f="models/$m"
  if [[ ! -s "$f" ]] || (( $(stat -f%z "$f") < 100000000 )); then
    say "Downloading $m"
    curl -fL --retry 3 -o "$f.part" "$HF/$m?download=true"
    mv "$f.part" "$f"
  fi
done

# 5. Verify
say "Verifying install"
"$VENV/bin/python" - <<'EOF'
import onnxruntime as ort, cv2, insightface, PySide6
p = ort.get_available_providers()
print("  onnxruntime", ort.__version__, p)
print("  opencv", cv2.__version__, "| insightface", insightface.__version__, "| PySide6", PySide6.__version__)
EOF
PROVIDER=cpu
"$VENV/bin/python" -c 'import onnxruntime as o,sys; sys.exit(0 if "CoreMLExecutionProvider" in o.get_available_providers() else 1)' && PROVIDER=coreml
say "Execution provider: $PROVIDER"

say "Setup complete."
if (( RUN )); then
  say "Launching Deep-Live-Cam (first launch may download extra models)"
  exec "$VENV/bin/python" run.py --execution-provider "$PROVIDER"
fi
