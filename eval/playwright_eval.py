"""
Real-browser evaluation with Playwright.

We load a real site (SauceDemo login, TodoMVC add-item), optionally inject a UI mutation
via `page.evaluate` DOM patching (rename button text / change id / move node), then run
two strategies to complete each task step:

  * static  -> a fixed CSS selector (traditional script). Breaks under mutation.
  * healing -> extract live candidates from the DOM, encode them with the SAME feature
               encoder used in training, and pick the target using either the trained DQN
               heal model or the deterministic heuristic. Recovers under mutation.

This is the sim-to-real bridge: the model trained in the fast simulator is applied to a
real DOM. We report task success + recovery metrics per strategy.

Usage:
    python eval/playwright_eval.py --site saucedemo
    python eval/playwright_eval.py --site todomvc --mutate none
    python eval/playwright_eval.py --site saucedemo --strategy heuristic --headed
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from common import load_config
from eval.metrics import EpisodeRecord, MetricAccumulator


def _sanitise_json(obj):
    """Recursively replace float NaN/Inf with None so json.dumps produces valid JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitise_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitise_json(v) for v in obj]
    return obj

# ---------------------------------------------------------------------------
# Site specifications: URL, task steps, and the JS mutation to inject.
# Each step names a role (which subgoal), a fixed static selector (for the baseline),
# the interaction, and — for typing — the value to enter.
# ---------------------------------------------------------------------------

SITES: Dict[str, dict] = {
    "saucedemo": {
        "url": "https://www.saucedemo.com/",
        "steps": [
            {"role": "user", "static": "#user-name", "interaction": "type",
             "value": "standard_user", "expect_text": "Username", "expect_id": "user-name",
             "expect_tag": "input", "expect_class": "input_error form_input"},
            {"role": "pass", "static": "#password", "interaction": "type",
             "value": "secret_sauce", "expect_text": "Password", "expect_id": "password",
             "expect_tag": "input", "expect_class": "input_error form_input"},
            {"role": "login", "static": "#login-button", "interaction": "click",
             "value": None, "expect_text": "Login", "expect_id": "login-button",
             "expect_tag": "input", "expect_class": "submit-button btn_action"},
        ],
        # success = we reach the inventory page after login
        "success_selector": ".inventory_list, [data-test='inventory-container']",
        # JS that mutates the DOM to simulate a UI change (renames/reids the login button)
        "mutation_js": """
            const b = document.querySelector('#login-button');
            if (b) { b.id = 'login-button-947'; b.value = 'Sign In'; b.textContent = 'Sign In'; }
            const u = document.querySelector('#user-name');
            if (u) { u.setAttribute('placeholder', 'Email'); }
        """,
    },
    "todomvc": {
        "url": "https://demo.playwright.dev/todomvc/",
        "steps": [
            {"role": "newtodo", "static": ".new-todo", "interaction": "type",
             "value": "buy milk", "expect_text": "What needs to be done?",
             "expect_id": "", "expect_tag": "input", "expect_class": "new-todo"},
            # TodoMVC commits on Enter; we model an explicit "commit" as pressing Enter
            {"role": "commit", "static": ".new-todo", "interaction": "enter",
             "value": None, "expect_text": "What needs to be done?", "expect_id": "",
             "expect_tag": "input", "expect_class": "new-todo"},
        ],
        "success_selector": ".todo-list li",
        "mutation_js": """
            const i = document.querySelector('.new-todo');
            if (i) { i.className = 'new-todo-input-v2'; i.setAttribute('placeholder','Add a task'); }
        """,
    },
    "herokuapp": {
        "url": "https://the-internet.herokuapp.com/login",
        "steps": [
            {"role": "user", "static": "#username", "interaction": "type",
             "value": "tomsmith", "expect_text": "Username", "expect_id": "username",
             "expect_tag": "input", "expect_class": ""},
            {"role": "pass", "static": "#password", "interaction": "type",
             "value": "SuperSecretPassword!", "expect_text": "Password", "expect_id": "password",
             "expect_tag": "input", "expect_class": ""},
            {"role": "login", "static": "button[type=submit]", "interaction": "click",
             "value": None, "expect_text": "Login", "expect_id": "",
             "expect_tag": "button", "expect_class": "radius"},
        ],
        "success_selector": ".flash.success",
        # Harder mutation: rename the button, drop its type=submit (breaks the static
        # selector), AND inject a distracting modal overlay with its own buttons.
        "mutation_js": """
            const b = document.querySelector('button[type=submit]');
            if (b) {
              b.removeAttribute('type');
              b.setAttribute('id','btn-auth-2');
              const span = b.querySelector('i') || b;
              b.childNodes.forEach(n => { if (n.nodeType===3) n.textContent=' Sign In'; });
              if (b.textContent.trim()==='') b.textContent='Sign In';
            }
            if (!document.querySelector('#demo-modal')) {
              const m = document.createElement('div');
              m.id='demo-modal';
              m.innerHTML = '<button id="cookie-ok">Accept cookies</button>'
                          + '<a id="modal-close" role="button">Dismiss</a>';
              document.body.insertBefore(m, document.body.firstChild);
            }
        """,
    },
}


def _extract_candidates(page) -> List[dict]:
    """Pull interactable elements from the live DOM as plain dicts matching Element fields."""
    js = r"""
    () => {
      const sel = 'input,button,a,textarea,select,[role=button]';
      const nodes = Array.from(document.querySelectorAll(sel));
      const vw = window.innerWidth || 1, vh = window.innerHeight || 1;
      return nodes.slice(0, 40).map((n, idx) => {
        const r = n.getBoundingClientRect();
        let depth = 0, p = n;
        while (p && p.parentElement) { depth++; p = p.parentElement; }
        return {
          idx,
          tag: n.tagName.toLowerCase(),
          text: (n.value || n.textContent || n.getAttribute('placeholder') || '').trim().slice(0, 60),
          elem_id: n.id || '',
          css_class: (typeof n.className === 'string' ? n.className : '') || '',
          depth: depth,
          x: r.left / vw,
          y: r.top / vh,
          visible: r.width > 0 && r.height > 0,
        };
      });
    }
    """
    return page.evaluate(js)


def _dict_to_element(d: dict):
    from env.mutations import Element
    return Element(
        ref=str(d["idx"]), tag=d["tag"], text=d["text"], elem_id=d["elem_id"],
        css_class=d["css_class"], parent="root", depth=int(d["depth"]),
        x=float(d["x"]), y=float(d["y"]), visible=bool(d["visible"]),
    )


def _target_element_from_step(step: dict):
    """The 'original' expected element (pre-mutation) that the heal module matches against.

    A self-healing tool legitimately knows the original selector's tag and class (those
    are exactly what broke), so we pass them through as matching hints.
    """
    from env.mutations import Element
    default_tag = "input" if step["interaction"] in ("type", "enter") else "button"
    return Element(
        ref="__target__",
        tag=step.get("expect_tag", default_tag),
        text=step["expect_text"],
        elem_id=step["expect_id"],
        css_class=step.get("expect_class", ""),
        parent="root", depth=5, x=0.5, y=0.4, visible=True,
    )


def _dqn_choice_with_confidence(dqn_model, mat, n_cands: int):
    """Return (chosen_idx, confidence) from the DQN's Q-values over candidate slots.

    Confidence = softmax gap of the top Q-value restricted to real (non-padding) slots.
    """
    import torch

    obs = mat.reshape(1, -1).astype(np.float32)
    with torch.no_grad():
        q = dqn_model.q_net(torch.as_tensor(obs).to(dqn_model.device))
        q = q.cpu().numpy().reshape(-1)
    # mask padding slots beyond the real candidate count
    if n_cands < len(q):
        q[n_cands:] = -1e9
    # softmax for a bounded confidence score
    z = q - q.max()
    p = np.exp(z)
    p = p / (p.sum() or 1.0)
    idx = int(np.argmax(q))
    conf = float(p[idx])
    return idx, conf


def _pick_healing(page, step, embedder, dqn_model, strategy: str, top_k: int,
                  conf_threshold: float = 0.35):
    """Return (live-DOM index, decision_record) for the chosen element.

    decision_record is a dict with keys:
      chosen_slot, confidence, strategy_used, candidates (list of scored dicts)
    """
    from agents.features import encode_candidates
    from heal.heuristic import heal as heuristic_heal, score_candidate

    raw = _extract_candidates(page)
    if not raw:
        return None, {}
    cands = [_dict_to_element(d) for d in raw]
    target = _target_element_from_step(step)

    strategy_used = strategy
    conf = None
    chosen_slot = None

    if strategy in ("dqn", "hybrid") and dqn_model is not None:
        mat = encode_candidates(cands, embedder, top_k, target)
        chosen_slot, conf = _dqn_choice_with_confidence(dqn_model, mat, min(len(cands), top_k))
        if strategy == "hybrid" and conf < conf_threshold:
            chosen_slot = heuristic_heal(target, cands, embedder)
            strategy_used = "hybrid_fallback_heuristic"
        else:
            strategy_used = "dqn"
    else:
        chosen_slot = heuristic_heal(target, cands, embedder)
        strategy_used = "heuristic"

    # Build per-candidate debug record with heuristic scores for inspection.
    from agents.features import _str_similarity
    scored_candidates = []
    for i, (c, r) in enumerate(zip(cands, raw)):
        h_score = score_candidate(c, target, embedder)
        scored_candidates.append({
            "slot": i,
            "dom_idx": r["idx"],
            "tag": c.tag,
            "text": c.text[:40],
            "elem_id": c.elem_id,
            "id_sim": round(_str_similarity(c.elem_id, target.elem_id), 3),
            "class_sim": round(_str_similarity(c.css_class, target.css_class), 3),
            "text_sim": round(embedder.similarity(c.text, target.text), 3),
            "heuristic_score": round(h_score, 3),
            "chosen": (i == chosen_slot),
        })

    decision = {
        "chosen_slot": chosen_slot,
        "confidence": round(conf, 3) if conf is not None else None,
        "strategy_used": strategy_used,
        "candidates": scored_candidates,
    }

    if chosen_slot is None or chosen_slot >= len(cands):
        return None, decision
    return raw[chosen_slot]["idx"], decision


def _act_on_index(page, dom_idx: int, step: dict) -> bool:
    """Perform the interaction on the element at the given querySelectorAll index."""
    handle = page.evaluate_handle(
        """(i) => document.querySelectorAll('input,button,a,textarea,select,[role=button]')[i]""",
        dom_idx,
    )
    el = handle.as_element()
    if el is None:
        return False
    try:
        if step["interaction"] == "type":
            el.fill(step["value"])
        elif step["interaction"] == "click":
            el.click()
        elif step["interaction"] == "enter":
            el.press("Enter")
        return True
    except Exception:
        return False


def _goto(page, url: str, retries: int = 3):
    """Navigate with retries — public demo sites occasionally stall."""
    last = None
    for _ in range(retries):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            return
        except Exception as e:
            last = e
            page.wait_for_timeout(1000)
    if last:
        raise last


def _run_episode(page, site: dict, strategy: str, embedder, dqn_model, top_k: int,
                 mutate: bool) -> EpisodeRecord:
    t0 = time.time()
    _goto(page, site["url"])
    try:
        page.evaluate("() => { try { localStorage.clear(); sessionStorage.clear(); } catch(e){} }")
        _goto(page, site["url"])
    except Exception:
        pass
    if mutate:
        page.evaluate(site["mutation_js"])

    retries = 0
    steps_done = 0
    heal_decisions = []

    for step_idx, step in enumerate(site["steps"]):
        acted = False
        if strategy == "static":
            from eval.baselines import find_static
            el = find_static(page, step["static"])
            if el is not None:
                try:
                    if step["interaction"] == "type":
                        el.fill(step["value"])
                    elif step["interaction"] == "click":
                        el.click()
                    elif step["interaction"] == "enter":
                        el.press("Enter")
                    acted = True
                except Exception:
                    acted = False
            if not acted:
                retries += 1
        else:  # healing strategies
            dom_idx, decision = _pick_healing(
                page, step, embedder, dqn_model, strategy=strategy, top_k=top_k
            )
            decision["step_idx"] = step_idx
            decision["step_role"] = step.get("role", "")
            decision["expect_id"] = step.get("expect_id", "")
            heal_decisions.append(decision)
            if dom_idx is not None:
                acted = _act_on_index(page, dom_idx, step)
            if not acted:
                retries += 1
        if acted:
            steps_done += 1
        page.wait_for_timeout(150)

    success = False
    try:
        page.wait_for_selector(site["success_selector"], timeout=2000)
        success = True
    except Exception:
        success = False

    return EpisodeRecord(
        success=success,
        mutated=mutate,
        recovered=(success and mutate),
        steps=steps_done,
        retries=retries,
        reward=(10.0 if success else -1.0) - 0.1 * retries,
        wall_time_s=time.time() - t0,
        heal_decisions=heal_decisions if heal_decisions else None,
    )


def run(site_name: str, strategy: str, cfg, mutate_mode: str, headed: bool):
    from playwright.sync_api import sync_playwright
    from agents.features import Embedder

    site = SITES[site_name]
    embedder = Embedder(cfg["env"]["embed_dim"], cfg["env"]["use_sentence_transformers"])
    top_k = cfg["env"]["top_k"]

    dqn_model = None
    if strategy in ("dqn", "hybrid"):
        from stable_baselines3 import DQN
        ckpt = Path(cfg["dqn_heal"]["checkpoint_dir"]) / "dqn_heal.zip"
        if ckpt.exists():
            dqn_model = DQN.load(str(ckpt))
        else:
            print(f"[warn] no DQN checkpoint at {ckpt}; falling back to heuristic.")
            strategy = "heuristic"

    episodes = cfg["eval"]["episodes_per_site"]
    acc = MetricAccumulator()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not headed)
        ctx = browser.new_context()
        page = ctx.new_page()
        for ep in range(episodes):
            if mutate_mode == "none":
                mutate = False
            elif mutate_mode == "always":
                mutate = True
            else:  # "mixed": half mutated
                mutate = (ep % 2 == 1)
            rec = _run_episode(page, site, strategy, embedder, dqn_model, top_k, mutate)
            acc.add(rec)
        browser.close()

    summary = acc.summary()
    summary.update({"site": site_name, "strategy": strategy, "mutate_mode": mutate_mode})
    results_dir = Path(cfg["eval"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"eval_{site_name}_{strategy}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_sanitise_json(summary), fh, indent=2)
    print(json.dumps(_sanitise_json(summary), indent=2))
    print(f"-> {out}")

    # Write per-episode healing decision trace for the debug panel.
    if strategy != "static":
        debug_records = []
        for ep_idx, rec in enumerate(acc.records):
            debug_records.append({
                "episode": ep_idx,
                "success": rec.success,
                "mutated": rec.mutated,
                "heal_decisions": rec.heal_decisions or [],
            })
        debug_out = results_dir / f"eval_{site_name}_{strategy}_debug.json"
        with open(debug_out, "w", encoding="utf-8") as fh:
            json.dump(_sanitise_json(debug_records), fh, indent=2)
        print(f"-> {debug_out}  (healing debug trace)")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", choices=list(SITES), default="saucedemo")
    parser.add_argument("--strategy", choices=["static", "heuristic", "dqn", "hybrid"],
                        default="hybrid")
    parser.add_argument("--mutate", choices=["none", "always", "mixed"], default="mixed")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(args.site, args.strategy, cfg, args.mutate, args.headed)


if __name__ == "__main__":
    main()
