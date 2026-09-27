# Live Demo — Self-Healing UI Test (team edition)

Two parts, designed so each teammate can own a piece:

- **Part A — Live self-healing across several app UIs** (browser demo)
- **Part B — RL algorithm comparison** (training charts)

---

## Part A · Live demo (4 app UIs)

`demo/index.html` is a self-contained page with an **app selector**, a **💥 Break the UI**
button, and a side-by-side **traditional vs self-healing** dashboard with a live log.

The four UIs (assign one per presenter):

| UI | What it shows | The break |
| --- | --- | --- |
| `login`    | Simple warm-up | "Login" → "Sign In", id gets a suffix |
| `checkout` | Multi-step e-commerce payment | "Place Order" → "Confirm & Pay", **id fully replaced** |
| `admin`    | Dense dashboard (sidebar, table, toolbar) | "Add User" → "＋ New", sibling "Export" → "Download CSV" |
| `signup`   | Longer form (name/email/password/plan) | "Create account" → "Sign Up", id changes |

### Run it (headed Chromium)

```bash
python demo/run_demo.py                    # opens the page, you click through it yourself
python demo/run_demo.py --ui checkout      # open it on a specific app
python demo/run_demo.py --auto             # script the four beats for you
```

By default it just opens the demo, preselects an app, and gets out of the way — you press
**▶ Run traditional test**, **💥 Break the UI**, **▶ Run traditional test**,
**🧠 Run self-healing agent** yourself, in any order you like. The browser stays open
until you close the window.

To hand the clicking over to the script:

```bash
python demo/run_demo.py --auto --ui admin            # one app, auto-paced
python demo/run_demo.py --auto --all --pace 0.5      # all four in turn
python demo/run_demo.py --auto --ui admin --manual   # press Enter to advance each beat
python demo/run_demo.py --auto --strategy dqn        # use the trained DQN healer
```

`--strategy` applies to `--auto` and selects the healing agent:

| Value | Meaning |
|---|---|
| `heuristic` (default) | the deterministic engine in `heal/heuristic.py` |
| `dqn` | the trained model in `models/dqn_heal/`, argmax Q-value |
| `hybrid` | DQN, deferring to the heuristic when DQN confidence < 0.35 |

> **Which code runs the healer?** When you click the buttons yourself, healing runs in the
> page (the JS port of `heal/heuristic.py`). Under `--auto` it runs in Python, which is
> the only way to show the DQN. If you want the trained model on screen, use
> `--auto --strategy dqn`.

> If `python` opens the Microsoft Store, use the full interpreter path (see main README).

### What runs under `--auto`

The healing decision is made **in Python, by `demo/run_demo.py`**, using the project's real
code — not by a script in the page:

1. candidates are pulled from the live DOM with the same selector and measurement JS as
   the evaluation harness (`eval/playwright_eval.py`),
2. encoded with `agents/features.py`,
3. ranked by `heal/heuristic.py`, or by the trained DQN's Q-values.

`demo/index.html` exposes the hooks it needs: `__demo.extractCandidates()`,
`__demo.targetSnapshot()` (the pristine pre-mutation element), `__demo.clickCandidate(i)`,
`__demo.groundTruth()` and `__demo.reportHeal(result)`.

### The four beats (per UI)

The page has buttons for all of these, so you can click through it yourself:

1. **▶ Run traditional test** on the original UI → **✅ PASS**
2. **💥 Break the UI** — button visibly renamed / id changed, **and a new competing control
   appears** on screen (mirroring `add_confuser` in `env/mutations.py`)
3. **▶ Run traditional test** again → **❌ FAIL** (the fixed locator broke)
4. **🧠 Run self-healing agent** → **✅ RECOVERS** (re-ranks ~8–10 candidates by tag, id,
   class, text, tree depth and position)

`demo/run_demo.py --auto` performs exactly these four beats for you, paced, with the
healing decided in Python.

Each app carries 7–9 distractor controls (sidebar links, sibling buttons, form fields,
cancel links), so recovery is a real ranking decision rather than a 1-of-1 lookup. After
the break the page also injects a confuser, taking the pool to 8–10.

### Every heal is checked against ground truth

The page records the id the target carries after the break. The driver compares that
against the element it actually clicked, so the demo reports **`CORRECT`** or
**`WRONG ELEMENT`** and the log says so explicitly. A heal that clicks the wrong control
shows ❌ on screen rather than a green tick — worth leaving visible if it happens, since it
is the honest result.

**Known limit:** if a mutation destroys the id, the text *and* the CSS class at once, the
heuristic recovers on about half the UIs — only tree depth and screen position are left to
go on. The project's own mutation operators never rename the class, so this is outside the
modelled threat, but it is the regime where a DOM-graph or vision-based healer would be
needed.

### "Why does the traditional test still fail after the agent recovered?"

Because that is the point. The self-healing agent **re-identifies the element at runtime**;
it does not rewrite the broken selector. `#login-button` stays gone, so the hard-coded
script keeps failing on every subsequent run — click *▶ Run traditional test* as many times
as you like after a recovery and it will still be ❌. The log says this explicitly each
time. A production self-healing tool would additionally patch the script with the
discovered selector; that step is out of scope here.

### No-Python backup — just click

Open `demo/index.html` in any browser. The page is fully self-driving; the run buttons sit
above the two result panels:

1. **▶ Run traditional test** → ✅ PASS
2. **💥 Break the UI** → the button visibly renames/re-ids and a competing control appears
3. **▶ Run traditional test** → ❌ FAIL (`ElementNotFound`)
4. **🧠 Run self-healing agent** → ✅ RECOVERS, with the ground-truth check in the log

`__demo.runHealing()` is a **JS port of `heal/heuristic.py`** — same weights, same tag
bonus, same bigram-Jaccard attribute similarity. The only difference is the text hash
(FNV-1a in the browser, MD5 in Python), so the embedding vectors differ while the method is
identical. Verified to pick the same winning element on all four UIs; the *runner-up* can
differ, because the text-similarity term is not bit-identical between the two hashes.
Treat the Python run as the authoritative one.

The console still works if you prefer it: `__demo.runStatic()`, `__demo.runHealing()`,
`__demo.extractCandidates()`, `__demo.groundTruth()`.

> If the 🧠 button is pressed before the UI is broken it refuses and says so, rather than
> claiming a recovery that never happened.

---

## Part B · RL algorithm comparison (charts)

`agents/train_compare.py` trains **PPO, A2C, DQN** and a **random baseline** on the same
DOM-simulator navigation task, and `eval/plots.py` overlays their learning curves.

```bash
python agents/train_compare.py --seeds 42 7 123 --timesteps 50000
python eval/plots.py                                 # -> results/algo_comparison.png + .json
```

Outputs:
- `results/algo_comparison.png` — moving-average return per algorithm
- `results/algo_comparison.json` — final/best return table

### Suggested team split
- Presenter 1 — the problem + `login` live demo
- Presenter 2 — `checkout` live demo
- Presenter 3 — `admin` + `signup` live demos
- Presenter 4 — Part B: the RL algorithm comparison + the sim-to-real finding (`../RESULTS.md`)
