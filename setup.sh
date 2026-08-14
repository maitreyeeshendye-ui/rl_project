#!/usr/bin/env bash
# One-time setup for the RL self-healing project (Linux/macOS/Git-Bash on Windows).
# Requires Python 3.11 on PATH. Run:  bash setup.sh
set -e

PY=${PYTHON:-python}
echo "Using interpreter: $($PY --version)"

$PY -m venv .venv
# shellcheck disable=SC1091
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate      # Windows (Git-Bash)
else
  source .venv/bin/activate          # Linux/macOS
fi

python -m pip install --upgrade pip
pip install -r requirements.txt

# Browser for the evaluation harness.
python -m playwright install chromium

echo
echo "Setup complete. Activate the venv, then try:"
echo "  python -m env.dom_sim              # smoke test the environment"
echo "  python scripts/run_all.py --quick  # full pipeline on reduced settings"
