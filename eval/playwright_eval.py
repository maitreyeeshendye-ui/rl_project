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
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from common import load_config
from eval.metrics import EpisodeRecord, MetricAccumulator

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
    """Return (live-DOM index, raw) for the chosen element.

    strategy:
      "heuristic" -> deterministic similarity engine
      "dqn"       -> learned DQN choice (argmax Q)
      "hybrid"    -> DQN choice, but fall back to heuristic when DQN confidence is low
    """
    from agents.features import encode_candidates
    from heal.heuristic import heal as heuristic_heal

    raw = _extract_candidates(page)
    if not raw:
        return None, raw
    cands = [_dict_to_element(d) for d in raw]
    target = _target_element_from_step(step)

    if strategy in ("dqn", "hybrid") and dqn_model is not None:
        mat = encode_candidates(cands, embedder, top_k, target)
        idx, conf = _dqn_choice_with_confidence(dqn_model, mat, min(len(cands), top_k))
        if strategy == "hybrid" and conf < conf_threshold:
            # low-confidence DQN -> defer to the deterministic heuristic
            idx = heuristic_heal(target, cands, embedder)
    else:
        idx = heuristic_heal(target, cands, embedder)

    if idx >= len(cands):
        return None, raw
    return raw[idx]["idx"], raw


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
    # Clear any persisted state (e.g. TodoMVC keeps todos in localStorage across reloads),
    # otherwise a success check can spuriously pass on leftovers from a prior episode.
    try:
        page.evaluate("() => { try { localStorage.clear(); sessionStorage.clear(); } catch(e){} }")
        _goto(page, site["url"])
    except Exception:
        pass
    if mutate:
        page.evaluate(site["mutation_js"])

    retries = 0
    steps_done = 0
    for step in site["steps"]:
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
        else:  # healing (dqn / hybrid / heuristic)
            dom_idx, _ = _pick_healing(
                page, step, embedder, dqn_model, strategy=strategy, top_k=top_k
            )
            if dom_idx is not None:
                acted = _act_on_index(page, dom_idx, step)
            if not acted:
                retries += 1
        if acted:
            steps_done += 1
        page.wait_for_timeout(150)

    # success check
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
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")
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
