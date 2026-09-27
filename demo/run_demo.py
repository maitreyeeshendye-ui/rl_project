"""
Live presentation driver for the self-healing UI test demo.

By default this just OPENS demo/index.html in a real (headed) Chromium window, preselects
an app, and gets out of your way — you click through the story yourself:

  1. "▶ Run traditional test"     -> PASS
  2. "💥 Break the UI"            -> the developer renames / re-ids the target
  3. "▶ Run traditional test"     -> FAIL (the fixed locator broke)
  4. "🧠 Run self-healing agent"  -> RECOVERS

Pass --auto to have it script those four beats for you instead.

In browse mode the healing decision is made by the page's JS port of heal/heuristic.py.
In --auto mode it is made here in Python, so you can also show the trained DQN
(--strategy dqn / hybrid) or get the ground-truth check scored by the real code.

Usage:
  python demo/run_demo.py                       # open it, you click (login)
  python demo/run_demo.py --ui checkout         # open it on the checkout UI
  python demo/run_demo.py --auto                # script the four beats
  python demo/run_demo.py --auto --all          # script all four UIs
  python demo/run_demo.py --auto --ui admin --manual     # Enter to advance each beat
  python demo/run_demo.py --auto --strategy dqn # show the trained DQN healer

Note: if `python` opens the Microsoft Store, call the real interpreter by full path
(see the main README).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # project root on path

from common import load_config

DEMO_HTML = Path(__file__).resolve().parent / "index.html"
UIS = ["login", "checkout", "admin", "signup"]
STRATEGIES = ["heuristic", "dqn", "hybrid"]
CONF_THRESHOLD = 0.35      # matches eval/playwright_eval.py
MIN_HEURISTIC_SCORE = 0.30  # floor for the heuristic's bounded score (not applied to Q-values)


def _pause(page, manual: bool, pace: float, prompt: str):
    if manual:
        input(f"  next -> {prompt} (press Enter) ")
    else:
        page.wait_for_timeout(int(pace * 1000))


def _to_element(d: dict):
    """Live-DOM candidate dict -> env.mutations.Element (same fields the trainer uses)."""
    from env.mutations import Element

    return Element(
        ref=str(d.get("idx", d.get("ref", "-1"))), tag=d["tag"], text=d["text"],
        elem_id=d["elem_id"], css_class=d["css_class"], parent="root",
        depth=int(d["depth"]), x=float(d["x"]), y=float(d["y"]),
        visible=bool(d["visible"]),
    )


def _rank_heuristic(cands, target, embedder):
    """Score every candidate with heal/heuristic.py and return the ranked order."""
    from heal.heuristic import score_candidate

    scored = [(score_candidate(c, target, embedder), i) for i, c in enumerate(cands)]
    scored.sort(key=lambda t: -t[0])
    return scored


def _rank_dqn(cands, target, embedder, dqn_model, top_k):
    """Q-value ranking from the trained heal model, padding-masked (as in the real eval)."""
    import numpy as np
    from agents.features import encode_candidates
    from eval.playwright_eval import _dqn_choice_with_confidence

    mat = encode_candidates(cands, embedder, top_k, target)
    n_real = min(len(cands), top_k)
    idx, conf = _dqn_choice_with_confidence(dqn_model, mat, n_real)
    if idx >= n_real:
        return None, 0.0
    # Full ranking for the log line: run the net once and read every slot's Q-value.
    import torch

    with torch.no_grad():
        q = dqn_model.q_net(torch.as_tensor(mat.reshape(1, -1).astype(np.float32))
                            .to(dqn_model.device)).cpu().numpy().reshape(-1)[:n_real]
    order = sorted(range(n_real), key=lambda i: -float(q[i]))
    return [(float(q[i]), i) for i in order], conf


def _heal_in_python(page, embedder, dqn_model, strategy, top_k):
    """Rank live candidates with the real heuristic / DQN and click the winner.

    Returns a result dict (also handed to __demo.reportHeal for on-screen rendering).
    """
    cands_raw = page.evaluate("() => window.__demo.extractCandidates()")
    snap = page.evaluate("() => window.__demo.targetSnapshot()")
    if not cands_raw or not snap:
        return {"ok": False, "strategy": strategy, "n_cands": len(cands_raw or []),
                "detail": "No candidates or no target snapshot on the page."}

    cands = [_to_element(d) for d in cands_raw]
    target = _to_element(snap)
    target.ref = "__target__"

    conf = None
    source = "heuristic"   # which scorer produced `ranked` — decides the score scale
    label = strategy
    if strategy in ("dqn", "hybrid") and dqn_model is not None:
        ranked, conf = _rank_dqn(cands, target, embedder, dqn_model, top_k)
        if ranked is None:                      # every Q slot masked out
            ranked, source, label = _rank_heuristic(cands, target, embedder), "heuristic", "heuristic"
        else:
            source, label = "dqn", "dqn"
            if strategy == "hybrid" and conf < CONF_THRESHOLD:
                ranked, source = _rank_heuristic(cands, target, embedder), "heuristic"
                label = "heuristic(fallback)"
    else:
        ranked, source, label = _rank_heuristic(cands, target, embedder), "heuristic", strategy

    best_score, best_idx = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None

    # The 0.30 floor is a property of the heuristic's bounded score. Raw Q-values are
    # unbounded and not on that scale, so on the DQN path the softmax confidence is the
    # gate instead (that is exactly what `hybrid` switches on).
    if source == "heuristic" and best_score < MIN_HEURISTIC_SCORE:
        return {"ok": False, "strategy": label, "n_cands": len(cands),
                "score": best_score, "label": cands[best_idx].text,
                "detail": f"Best candidate scored {best_score:.3f} < "
                          f"{MIN_HEURISTIC_SCORE:.2f} threshold."}

    clicked = page.evaluate("(i) => window.__demo.clickCandidate(i)", int(best_idx))
    truth = page.evaluate("() => window.__demo.groundTruth()")
    correct = bool(clicked and truth and clicked["id"] == truth)

    detail = (f"Recovered: ranked {len(cands)} candidates, matched "
              f"'{cands[best_idx].text or '(no text)'}' (was '{target.text}')")
    if source == "dqn" and conf is not None:
        detail += f", DQN confidence {conf:.2f}"
    detail += "."

    return {
        "ok": True, "strategy": label, "n_cands": len(cands),
        "label": clicked["label"] if clicked else cands[best_idx].text,
        "id": clicked["id"] if clicked else cands[best_idx].elem_id,
        "score": float(best_score),
        "runner_up": cands[int(runner[1])].text if runner else None,
        "runner_score": float(runner[0]) if runner else 0.0,
        "correct": correct, "truth": truth, "detail": detail,
    }


def _walk_ui(page, key, manual, pace, embedder, dqn_model, strategy, top_k):
    page.evaluate("(k) => window.__demo.loadUI(k)", key)
    page.wait_for_timeout(400)

    # Beat 1: traditional test on ORIGINAL ui -> PASS
    _pause(page, manual, pace, f"[{key}] run traditional test (original UI)")
    page.evaluate("() => window.__demo.runStatic()")
    page.wait_for_timeout(500)

    # Beat 2: developer breaks the UI (visible mutation + a new competing control)
    _pause(page, manual, pace, f"[{key}] developer changes the UI")
    page.evaluate("() => window.__demo.breakUI()")
    page.wait_for_timeout(500)

    # Beat 3: traditional test again -> FAIL
    _pause(page, manual, pace, f"[{key}] run traditional test on the changed UI")
    page.evaluate("() => window.__demo.runStatic()")
    page.wait_for_timeout(500)

    # Beat 4: self-healing agent, decided in Python with the project's real scorer
    _pause(page, manual, pace, f"[{key}] run the self-healing agent ({strategy})")
    result = _heal_in_python(page, embedder, dqn_model, strategy, top_k)
    page.evaluate("(r) => window.__demo.reportHeal(r)", result)
    page.wait_for_timeout(600)

    verdict = "CORRECT" if result.get("correct") else ("WRONG ELEMENT" if result.get("ok") else "NO CANDIDATE")
    print(f"    [{key}] {result['strategy']}: {result['n_cands']} candidates -> "
          f"{result.get('label') or '—'!s} score={result.get('score', 0):.3f}  "
          f"[{verdict}]" + ("" if result.get("ok") else f" :: {result.get('detail')}"))
    return result


def _hold_open(browser, note: str) -> None:
    """Keep the browser up until you close the window. No console input needed."""
    print(note)
    try:
        while browser.is_connected():
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(
        description="Open the self-healing demo in a real browser. By default it just opens "
                    "the page and you drive it by clicking; pass --auto to script the beats.")
    parser.add_argument("--ui", choices=UIS, default="login",
                        help="which app UI to preselect in the picker")
    parser.add_argument("--auto", action="store_true",
                        help="script the four beats automatically instead of leaving you to click")
    parser.add_argument("--all", action="store_true",
                        help="with --auto: walk through every UI in turn")
    parser.add_argument("--manual", action="store_true",
                        help="with --auto: advance each beat with Enter instead of timed auto-play")
    parser.add_argument("--pace", type=float, default=2.2,
                        help="with --auto: seconds between beats")
    parser.add_argument("--strategy", choices=STRATEGIES, default="heuristic",
                        help="healing strategy used by --auto: deterministic heuristic, "
                             "trained DQN, or DQN with heuristic confidence fallback")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    if not DEMO_HTML.exists():
        print(f"demo page not found: {DEMO_HTML}", file=sys.stderr)
        sys.exit(1)

    from playwright.sync_api import sync_playwright

    url = DEMO_HTML.as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        page.goto(url)
        page.wait_for_timeout(600)

        if not args.auto:
            # Browse mode: preselect the app, then stay out of the way entirely.
            page.evaluate("(k) => window.__demo.loadUI(k)", args.ui)
            page.wait_for_timeout(200)
            print(f"Demo open on the '{args.ui}' UI. Drive it yourself:\n"
                  "  1. ▶ Run traditional test      -> ✅ PASS\n"
                  "  2. 💥 Break the UI             -> button renamed / re-id'd\n"
                  "  3. ▶ Run traditional test      -> ❌ FAIL\n"
                  "  4. 🧠 Run self-healing agent   -> ✅ RECOVERS\n"
                  "\nHealing here runs the page's JS port of heal/heuristic.py. To show the\n"
                  "trained DQN instead, re-run with:  --auto --strategy dqn")
            _hold_open(browser, "\nClose the browser window to exit.")
            browser.close()
            return

        # Auto mode: the healing decision is made in Python, as before.
        from agents.features import Embedder

        cfg = load_config(args.config)
        embedder = Embedder(cfg["env"]["embed_dim"], cfg["env"]["use_sentence_transformers"])
        top_k = cfg["env"]["top_k"]

        dqn_model = None
        if args.strategy in ("dqn", "hybrid"):
            from stable_baselines3 import DQN

            ckpt = Path(cfg["dqn_heal"]["checkpoint_dir"]) / "dqn_heal.zip"
            if ckpt.exists():
                dqn_model = DQN.load(str(ckpt))
            else:
                print(f"[warn] no DQN checkpoint at {ckpt}; using the heuristic instead.")
                args.strategy = "heuristic"

        keys = UIS if args.all else [args.ui]
        results = []
        for key in keys:
            results.append(_walk_ui(page, key, args.manual, args.pace,
                                    embedder, dqn_model, args.strategy, top_k))
            if len(keys) > 1:
                _pause(page, args.manual, args.pace, "next app")

        healed = sum(1 for r in results if r.get("ok") and r.get("correct"))
        print(f"\nSummary: {healed}/{len(results)} UIs recovered to the correct element "
              f"using '{args.strategy}'.")
        _hold_open(browser, "\nDemo finished — the browser stays open. Close it to exit.")
        browser.close()


if __name__ == "__main__":
    main()
