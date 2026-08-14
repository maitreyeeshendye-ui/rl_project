# One-time setup for the RL self-healing project (Windows PowerShell).
# Requires Python 3.11 on PATH. Run:  powershell -ExecutionPolicy Bypass -File setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "Using interpreter:"
python --version

python -m venv .venv
. .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

# Browser for the evaluation harness.
python -m playwright install chromium

Write-Host ""
Write-Host "Setup complete. With the venv active, try:"
Write-Host "  python -m env.dom_sim              # smoke test the environment"
Write-Host "  python scripts/run_all.py --quick  # full pipeline on reduced settings"
