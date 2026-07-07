#!/usr/bin/env bash
# Convenience launcher for Linux/macOS.
set -e

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv ..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "Installing/upgrading dependencies (this can take a while the first time)..."
pip install --upgrade pip -q
# CPU-only torch wheel first, so we don't accidentally pull a huge CUDA build.
pip install torch --index-url https://download.pytorch.org/whl/cpu -q
pip install -r requirements.txt -q

echo ""
echo "Starting server at http://localhost:8000 ..."
python main.py
