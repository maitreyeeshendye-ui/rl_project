# Presentation Outline — Self-Healing UI Test Automation with RL

A slide-by-slide script mapping each result to a talking point and to the gaps named in the
Systematic Literature Review (`Submission_document-1.docx`). Figures live in `results/`.

---

## Slide 1 — The problem (30s)
Automated UI tests use fixed locators (`#login-button`). A routine UI change — rename a
button, change an id, restructure the DOM — breaks the test even though the app works.
QA teams spend huge effort repairing scripts after every release.
> **Talking point:** "Fragile locators are the #1 maintenance cost in UI test automation."

## Slide 2 — The research question (20s)
*Can a Reinforcement Learning agent learn to recover from UI changes and improve over time,
without the cost/latency of cloud LLMs?*
> Maps to SLR RQ4/RQ5 (limitations of current self-healing; fast deterministic non-LLM).

## Slide 3 — Our approach: a hybrid, offline design (45s)
- **Fast in-memory DOM simulator** → train thousands of steps/sec (attacks *sample inefficiency*).
- **PPO** learns navigation; **DQN** learns locator *healing*.
- **Real-browser evaluation** on live sites (attacks *sim-to-real gap*).
- **Bounded top-K action space** (attacks *state explosion*). **No LLM** (fast, free, deterministic).
> One line per SLR gap (§6) — show they map 1:1.

## Slide 4 — Figure (a): PPO learns  [results/learning_curve.png]
Moving-average return climbs from ≈ −5 to positive; episodes get shorter as it succeeds.
> "The agent genuinely learns the task in the simulator."

## Slide 5 — Figure (b): RL algorithm comparison  [results/algo_comparison.png]
PPO vs A2C vs DQN vs random, **mean ± std over 3 seeds**.
> "DQN (value-based, small discrete action space) converges fastest here; PPO is steadier;
> A2C lags at this budget; random is the floor." Honest caveat: x-axis is training progress.
> *(Teammate can own this slide.)*

## Slide 6 — Figure (c): the headline — real-browser recovery  [results/eval_comparison.png]
Across **3 real sites** (SauceDemo, TodoMVC, the-internet Herokuapp) under injected mutations:
- **Static locators: 0% recovery** — break on every mutated page.
- **Self-healing (DQN / hybrid / heuristic): ~100% recovery.**
> "This is the payoff: traditional tests break, the self-healing agent keeps working — on
> real browsers, including a hard mutation (button loses its type, gets renamed, modal added)."

## Slide 7 — Live demo (2–3 min)
Open `demo/` — pick an app (login / checkout / admin / signup), click **💥 Break the UI**,
run the test: traditional **FAILS**, self-healing **RECOVERS**, live on screen.
> Backup: the page also runs with no Python (console `__demo.runStatic()/runHealing()`).

## Slide 8 — Figure (d): learned vs rule-based healing  [results/heal_accuracy.json]
On synthetic data both reach ~0.99. The interesting result is transfer:
> **Key finding:** after we *widened the training distribution*, the **trained DQN now
> generalizes to unseen real sites** (it previously failed on TodoMVC). This is direct
> evidence for the SLR's *generalization / transfer* gap (§6.4) — and how to close it.

## Slide 9 — Contributions (30s)
1. A Gymnasium DOM simulator with controlled UI mutations + curriculum.
2. A semantic feature encoding (tag + text embedding + attribute/tree similarity).
3. PPO navigation + DQN healing, with a confidence-fallback hybrid healer.
4. Real-browser evaluation across 3 sites; algorithm comparison with seeds.

## Slide 10 — Limitations & future work (30s)
- Synthetic-to-real transfer still needs representative training data.
- Two task types; extend to multi-step flows.
- Future: multimodal (screenshot + DOM), MARL for parallel exploration — per SLR §7.
> Ends on the review's own future-directions, showing the loop closed.

---

### Suggested team split
| Presenter | Slides |
| --- | --- |
| 1 | 1–3 (problem, question, approach) + login live demo |
| 2 | 6 (real-browser headline) + checkout live demo |
| 3 | 7–8 (admin/signup demo + transfer finding) |
| 4 | 4–5 (learning curve + algorithm comparison) |

### One combined figure for a poster
`results/summary.png` — panels (a)–(d) in a single image.
