#!/bin/bash
# Double-click on macOS to start the A820 Test control panel.
# First run creates a private Python environment in .venv (needs internet once).
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python3 ]; then
  echo "Setting up (first run only)..."
  python3 -m venv .venv || { echo "python3 is missing: install it from python.org or run 'xcode-select --install'."; read -r; exit 1; }
  .venv/bin/python3 -m pip install --upgrade pip >/dev/null
  .venv/bin/python3 -m pip install -r requirements.txt || { echo "Install failed."; read -r; exit 1; }
fi
exec .venv/bin/python3 -m a820test "$@"
