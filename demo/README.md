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
| `login`    | Simple warm-up | "Login" → "Sign In", id changes |
| `checkout` | Multi-step e-commerce payment | "Place Order" → "Confirm & Pay", id changes |
| `admin`    | Dense dashboard (sidebar, table, toolbar) | "Add User" → "＋ New", toolbar restructured |
| `signup`   | Longer form (name/email/password/plan) | "Create account" → "Sign Up", id changes |

### Run it (headed Chromium, presentation-paced)
```bash
python demo/run_demo.py                 # login, auto-paced
python demo/run_demo.py --ui checkout    # a specific app
python demo/run_demo.py --ui admin --manual   # press Enter to advance each beat
python demo/run_demo.py --all            # walk through all four in turn
```
> If `python` opens the Microsoft Store, use the full interpreter path (see main README).

### The four beats (per UI)
1. Traditional test on the original UI → **✅ PASS**
2. "Developer changes the UI" — button visibly renamed / id changed on screen
3. Traditional test again → **❌ FAIL** (the fixed locator broke)
4. Self-healing agent → **✅ RECOVERS** (re-finds the element by tag + text + attributes)

### No-Python backup
Open `demo/index.html` directly in any browser, pick an app, click **💥 Break the UI**,
then in the console: `__demo.runStatic()` (fails) and `__demo.runHealing()` (recovers).
Good insurance if the laptop setup misbehaves at the venue.

---

## Part B · RL algorithm comparison (charts)

`agents/train_compare.py` trains **PPO, A2C, DQN** and a **random baseline** on the same
DOM-simulator navigation task, and `eval/plots.py` overlays their learning curves.

```bash
python agents/train_compare.py --timesteps 15000    # quick (all four)
python agents/train_compare.py --algos PPO A2C       # a subset
python eval/plots.py                                 # -> results/algo_comparison.png + .json
```

Outputs:
- `results/algo_comparison.png` — moving-average return per algorithm
- `results/algo_comparison.json` — final/best return table

**What it shows (example 15k-step run):** DQN (value-based, small discrete action space)
learns fastest here; PPO improves steadily but needs more steps; A2C lags at this budget;
random is the floor. A fair caveat to mention: the x-axis is *episodes*, and faster learners
complete more episodes within the same step budget.

### Suggested team split
- Presenter 1 — the problem + `login` live demo
- Presenter 2 — `checkout` live demo
- Presenter 3 — `admin` + `signup` live demos
- Presenter 4 — Part B: the RL algorithm comparison + the sim-to-real finding (`../RESULTS.md`)
