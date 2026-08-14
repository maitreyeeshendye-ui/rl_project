"""
Live training dashboard — FastAPI server.

Provides:
  WS  /ws/metrics          — streams new monitor.csv rows as JSON in real time
  GET /status              — current pipeline stage string
  GET /results             — aggregated eval JSON files (all results/eval_*.json)
  GET /heal                — results/heal_accuracy.json
  GET /algo_comparison     — results/algo_comparison.json
  GET /                    — serves dashboard/static/index.html

Start standalone:
    uvicorn dashboard.server:app --reload --port 8000

Or programmatically (from run_all.py with --dashboard):
    from dashboard.server import start_background
    start_background(cfg)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── FastAPI / Starlette ──────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False
    FastAPI = object  # type: ignore

# ── Project helpers ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_config

# ---------------------------------------------------------------------------
# Shared mutable state (written by training thread, read by API handlers)
# ---------------------------------------------------------------------------
_STAGE = "idle"          # human-readable pipeline stage label
_STAGE_LOCK = threading.Lock()
_RESULTS_DIR: Path = Path("results")
_MONITOR_PATHS: Dict[str, Path] = {}   # label -> monitor.csv path


def set_stage(label: str) -> None:
    global _STAGE
    with _STAGE_LOCK:
        _STAGE = label


def register_monitor(label: str, path: Path) -> None:
    """Tell the dashboard which monitor.csv to tail for the given algo label."""
    _MONITOR_PATHS[label] = path


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _sanitise(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitise(v) for v in obj]
    return obj


def _read_monitor_tail(path: Path, after_line: int) -> List[dict]:
    """Return new rows from monitor.csv starting after `after_line` (0-indexed)."""
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            all_lines = fh.readlines()
        # SB3 monitor format: first line is JSON comment, second is header, then data.
        data_lines = [l for l in all_lines if not l.startswith("#") and l.strip()]
        if len(data_lines) < 2:
            return rows  # header not written yet
        for i, line in enumerate(data_lines[1:], start=0):  # skip header row
            if i < after_line:
                continue
            parts = line.strip().split(",")
            if len(parts) >= 2:
                try:
                    rows.append({
                        "episode": i,
                        "return": float(parts[0]),
                        "length": int(parts[1]),
                        "elapsed_s": float(parts[2]) if len(parts) > 2 else None,
                    })
                except ValueError:
                    pass
    except (FileNotFoundError, PermissionError):
        pass
    return rows


def _load_eval_results() -> List[dict]:
    out = []
    for p in sorted(_RESULTS_DIR.glob("eval_*.json")):
        if "_debug" in p.name:
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except Exception:
            pass
    return _sanitise(out)


def _load_json_file(name: str) -> Optional[Any]:
    p = _RESULTS_DIR / name
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            return _sanitise(json.load(fh))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
if _FASTAPI_AVAILABLE:
    app = FastAPI(title="RL Self-Healing Dashboard")

    _STATIC_DIR = Path(__file__).parent / "static"

    @app.get("/")
    async def index():
        return FileResponse(str(_STATIC_DIR / "index.html"))

    @app.get("/status")
    async def status():
        with _STAGE_LOCK:
            return JSONResponse({"stage": _STAGE})

    @app.get("/results")
    async def results():
        return JSONResponse(_load_eval_results())

    @app.get("/heal")
    async def heal():
        data = _load_json_file("heal_accuracy.json")
        return JSONResponse(data or {})

    @app.get("/algo_comparison")
    async def algo_comparison():
        data = _load_json_file("algo_comparison.json")
        return JSONResponse(data or [])

    @app.get("/debug")
    async def debug(site: str, strategy: str):
        p = _RESULTS_DIR / f"eval_{site}_{strategy}_debug.json"
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            with open(p, encoding="utf-8") as fh:
                return JSONResponse(_sanitise(json.load(fh)))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    @app.websocket("/ws/metrics")
    async def ws_metrics(ws: WebSocket):
        """Stream new monitor.csv rows to connected clients."""
        await ws.accept()
        cursors: Dict[str, int] = {}  # label -> rows already sent
        try:
            while True:
                for label, path in list(_MONITOR_PATHS.items()):
                    cursor = cursors.get(label, 0)
                    new_rows = _read_monitor_tail(path, cursor)
                    if new_rows:
                        cursors[label] = cursor + len(new_rows)
                        for row in new_rows:
                            row["algo"] = label
                            await ws.send_json(row)
                # Also push stage update each tick
                with _STAGE_LOCK:
                    await ws.send_json({"type": "stage", "stage": _STAGE})
                await asyncio.sleep(1.0)
        except (WebSocketDisconnect, Exception):
            pass

    # Mount static files (CSS/JS assets if any) — index.html is served above
    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Background thread launcher (called by run_all.py --dashboard)
# ---------------------------------------------------------------------------
def start_background(cfg: dict, port: int = 8000) -> threading.Thread:
    """Start uvicorn in a daemon thread. Returns immediately."""
    if not _FASTAPI_AVAILABLE:
        print("[dashboard] FastAPI/uvicorn not installed — skipping dashboard.")
        return threading.Thread()  # no-op thread

    global _RESULTS_DIR
    _RESULTS_DIR = Path(cfg["eval"]["results_dir"])

    def _run():
        uvicorn.run(
            "dashboard.server:app",
            host="0.0.0.0",
            port=port,
            log_level="warning",
        )

    t = threading.Thread(target=_run, daemon=True, name="dashboard")
    t.start()
    # Give uvicorn a moment to bind the port before training starts.
    time.sleep(1.5)
    print(f"[dashboard] Live dashboard at http://localhost:{port}")
    return t
