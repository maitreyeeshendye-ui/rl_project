# Hybrid RL Self-Healing UI Test Automation

A reinforcement-learning framework for **self-healing UI test automation** on dynamic web applications. Automated UI tests break whenever a DOM element is renamed, re-identified, or restructured — even when the application behaviour is unchanged. This project trains RL agents to recover from those changes automatically, without any LLM, without a live browser during training, and entirely offline.

The design reconciles two source documents: a PPO-based proposal (`RL_idea.docx`) and a Systematic Literature Review (`Submission_document-1.docx`) that concluded a fast, offline, non-LLM DQN is the right path. The result is a **hybrid system** with two separate learners.

---

## Table of Contents

- [Motivation](#motivation)
- [Architecture](#architecture)
- [Component Reference](#component-reference)
  - [Environment](#environment-env)
  - [Mutation Operators](#mutation-operators-envmutationspy)
  - [Feature Encoding](#feature-encoding-agentsfeaturespy)
  - [PPO Navigation Agent](#ppo-navigation-agent-agentstrainppopy)
  - [Algorithm Comparison](#algorithm-comparison-agentstrain_comparepy)
  - [DQN Heal Module](#dqn-heal-module-healdqn_healpy)
  - [Heuristic Baseline](#heuristic-baseline-healheuristicpy)
  - [Real-Browser Evaluation](#real-browser-evaluation-evalplaywrightevalppy)
  - [Metrics](#metrics-evalmetricspy)
  - [Plots](#plots-evalplotspy)
  - [Demo](#demo-demo)
- [Configuration](#configuration-configyaml)
- [Setup](#setup)
- [Running the Pipeline](#running-the-pipeline)
- [Results](#results)
- [Project Layout](#project-layout)
- [Dependencies](#dependencies)
- [Scope and Future Work](#scope-and-future-work)

---

## Motivation

Modern UI tests are written against fixed CSS selectors or XPath locators (e.g. `#login-button`). Any routine DOM change — a button id changed by a frontend developer, a field relabelled, a node moved — breaks the test even though the application still works correctly. Existing self-healing tools patch locators using handcrafted similarity rules and never generalise.

Reinforcement learning can learn recovery strategies, but the literature flags four hard gaps that make naive RL approaches impractical. This project is built to attack each gap directly:

| Gap (from the SLR) | How this project addresses it |
|---|---|
| **Sample inefficiency** | Train PPO in a *fast in-memory DOM simulator* (thousands of steps/sec, no browser needed during training). |
| **Sim-to-real gap** | Evaluate the trained policy on *real Chromium* against live public websites via Playwright. |
| **State-space explosion** | Bounded action space: agent picks among top-K=15 candidate elements, not "every element on the page". |
| **LLM latency / cost** | No LLM anywhere. Deterministic hashing-embedding fallback. Fully offline and CPU-friendly. |

---

## Architecture

The system is composed of two independent learners and a real-browser evaluation harness:

```
config.yaml  (all hyperparameters in one file)
     |
     +-- env/          DOM simulator (Gymnasium)
     |     dom_sim.py  episodes: pick task -> apply mutations -> ask agent to complete sub-goals
     |     mutations.py  6 curriculum-scaled mutation operators
     |     tasks.py      task pages with sub-goals and reward signals
     |
     +-- agents/       RL training
     |     features.py      DOM feature encoder + text embedder (hashing fallback)
     |     env_factory.py   environment construction + action-space wrappers
     |     train_ppo.py     PPO navigation agent (learns which action to take)
     |     train_compare.py multi-algorithm comparison (PPO / A2C / DQN / random)
     |
     +-- heal/         Locator-healing subsystem
     |     dataset.py     synthetic (broken_locator, candidates, correct_idx) generator
     |     page_gen.py    randomised page generator for wide training distribution
     |     dqn_heal.py    DQN heal model (re-ranks candidates after mutation)
     |     heuristic.py   deterministic tree-distance + similarity baseline
     |
     +-- eval/         Evaluation and reporting
     |     baselines.py       static-locator (no healing) baseline
     |     metrics.py         metric definitions and accumulators
     |     playwright_eval.py real-browser harness (SauceDemo, TodoMVC, Herokuapp)
     |     plots.py           all chart generation
     |
     +-- scripts/
     |     run_all.py   end-to-end pipeline (train -> eval -> plots)
     |
     +-- demo/
           index.html    self-contained 4-UI browser demo page
           run_demo.py   Playwright driver for live presentation
```

Two learners, separate concerns:

- **PPO** (`agents/train_ppo.py`) learns *navigation* — which element to interact with and which action to take — in the fast simulated environment.
- **DQN heal module** (`heal/dqn_heal.py`) learns *locator healing* — re-identifying a target element after the DOM has been mutated. Evaluated against a non-learning heuristic baseline (`heal/heuristic.py`) that implements the SLR's proposed tree-distance + similarity scoring.

---

## Component Reference

### Environment (`env/`)

`DomSimEnv` is a custom `gymnasium.Env`. Each episode:
1. Picks a task at random (`login` or `add_todo`).
2. Applies curriculum-scaled UI mutations to the element list.
3. Shuffles candidates so position carries no identity signal.
4. Asks the agent to complete ordered sub-goals by selecting the correct element and interaction type.

**Observation space** — `Dict` with two keys:

| Key | Shape | Description |
|---|---|---|
| `candidates` | `(top_k=15, feat_dim=47)` | Each row is one DOM element encoded relative to the current target |
| `context` | `(small vector)` | `[progress_fraction, steps_left_fraction, prev_action_onehot...]` |

**Action space** — `MultiDiscrete([top_k, n_interactions])`: pick one of 15 candidate elements AND one of 6 interaction types (`click`, `type`, `scroll`, `wait`, `back`, `refresh`).

**Reward shaping:**

| Event | Reward |
|---|---|
| Correct element + correct interaction (sub-goal progress) | `+1.0` |
| Final sub-goal completed (task success) | `+10.0` |
| Wrong element or wrong interaction | `-0.1` |
| Invalid action (e.g. `type` on a non-input) | `-0.5` |
| Per-step time penalty | `-0.02` |

**Tasks** (`env/tasks.py`):

| Task | Sub-goals | Notes |
|---|---|---|
| `login` | type username → type password → click login button | Includes distractor logo, links, filter controls |
| `add_todo` | type into new-todo input → click Add | Includes distractor filter/clear buttons |

### Mutation Operators (`env/mutations.py`)

Six operators, each applied with a per-operator probability scaled by curriculum difficulty:

| Operator | What it does |
|---|---|
| `rename_text` | Replaces button/field text with synonyms (Login → Sign In, etc.) |
| `change_id` | Appends a random suffix to DOM ids |
| `reparent` | Changes an element's parent reference and depth |
| `move_position` | Perturbs normalised x/y layout coordinates |
| `add_modal` | Inserts a distracting modal overlay button |
| `add_confuser` | Inserts a plausible distractor control (Cancel, Reset, Help, …) |

**Curriculum:** `MutationSchedule` ramps difficulty from 0 to 1 over the first `curriculum_fraction=0.4` of training. Before that fraction, operators fire at a lower effective rate, letting the agent learn the basic task structure before full mutation pressure is applied.

### Feature Encoding (`agents/features.py`)

Each DOM element is encoded into a 47-dimensional vector:

```
[tag onehot (8 dims)] + [text embedding (32 dims)] + [7 scalar similarity features]
```

The 7 scalar features (computed relative to the reference/broken target):

| Feature | Description |
|---|---|
| `attr_id_sim` | Bigram Jaccard similarity of `elem_id` vs. target |
| `attr_class_sim` | Bigram Jaccard of `css_class` vs. target |
| `text_sim` | Cosine similarity of text embeddings |
| `tree_dist` | Normalised absolute depth difference |
| `x`, `y` | Normalised layout position |
| `visible` | 0/1 visibility flag |

**Text embedder:** Defaults to a deterministic **hashing embedding** — character 3-grams hashed and L2-normalised. No model download, no internet, no GPU required. Set `use_sentence_transformers: true` in `config.yaml` to use `all-MiniLM-L6-v2` from `sentence-transformers` instead.

### PPO Navigation Agent (`agents/train_ppo.py`)

Uses Stable-Baselines3's `PPO` with `MlpPolicy`. The dict observation is flattened with `gymnasium.wrappers.FlattenObservation` before passing to the MLP. TensorBoard logs are written to `runs/ppo/`; the final policy is saved to `models/ppo/ppo_dom.zip`.

Key hyperparameters (from `config.yaml`):

| Parameter | Value |
|---|---|
| `total_timesteps` | 200,000 |
| `learning_rate` | 0.0003 |
| `n_steps` | 2,048 |
| `batch_size` | 256 |
| `gamma` | 0.99 |
| `ent_coef` | 0.01 |

### Algorithm Comparison (`agents/train_compare.py`)

Trains PPO, A2C, DQN, and a random baseline on the same environment over multiple seeds, producing per-seed `monitor.csv` files for mean±std learning curves. DQN requires a `MultiDiscreteToDiscrete` wrapper (defined in `env_factory.py`) that flattens the 2D action space into `Discrete(top_k * n_interactions)`. Results are written to `results/algo_comparison.json`.

### DQN Heal Module (`heal/dqn_heal.py`)

Frames locator healing as a **one-step contextual bandit**: given the mutated page's candidate matrix (flattened to a 1D observation vector), choose which slot is the true target. Reward: `+1` correct, `−1` wrong; episode terminates after one step.

`HealBanditEnv` wraps a precomputed dataset `(X, y)` where `X` is shape `(N, top_k, feat_dim)` and `y` is the correct slot index. The trained model is saved to `models/dqn_heal/dqn_heal.zip`.

Key hyperparameters:

| Parameter | Value |
|---|---|
| `total_timesteps` | 50,000 |
| `learning_rate` | 0.0005 |
| `buffer_size` | 50,000 |
| `batch_size` | 128 |
| `gamma` | 0.95 |
| `exploration_fraction` | 0.3 |
| Training samples | 20,000 |
| Eval samples | 4,000 |

### Heuristic Baseline (`heal/heuristic.py`)

A weighted sum scoring function implementing the SLR's proposed deterministic engine:

```
score = 0.30 × id_similarity
      + 0.20 × class_similarity
      + 0.30 × text_similarity
      + 0.10 × tree_similarity
      + 0.10 × position_similarity
      + tag_bonus (0.35 if tag matches, −0.15 if not)
```

Returns the index of the highest-scoring candidate. Used as both a standalone evaluation strategy and the fallback in the hybrid strategy.

### Dataset and Page Generator (`heal/dataset.py`, `heal/page_gen.py`)

`dataset.py` generates heal training samples. By default (`mode="random"`) it calls `page_gen.random_page()` to generate varied synthetic pages (5–12 elements sampled from vocabulary pools of button words, input labels, link text, CSS classes, container names) rather than only the two fixed task pages. This widens the training distribution so the DQN generalises to unseen real sites.

### Real-Browser Evaluation (`eval/playwright_eval.py`)

Drives real Chromium via Playwright. Three target sites:

| Site | URL | Task | Mutation injected |
|---|---|---|---|
| `saucedemo` | saucedemo.com | Login | Rename login button id + text, relabel username placeholder |
| `todomvc` | demo.playwright.dev/todomvc | Add a todo item | Rename input class |
| `herokuapp` | the-internet.herokuapp.com/login | Login | Rename + re-id submit button, inject modal overlay |

Four healing strategies evaluated per site:

| Strategy | Description |
|---|---|
| `static` | Fixed CSS selector; breaks on any mutation |
| `heuristic` | Deterministic scoring baseline (no learning) |
| `dqn` | Trained DQN model (argmax Q-value) |
| `hybrid` | DQN with confidence fallback: if DQN softmax confidence < 0.35, defer to heuristic |

The `hybrid` strategy extracts Q-values from `dqn_model.q_net` via PyTorch, computes softmax probabilities, masks padding slots, and falls back to the heuristic when confidence is low. Candidate elements are extracted live from the real page via a JS snippet that queries `input, button, a, textarea, select, [role=button]` and captures tag, text/placeholder/value, id, class, depth, bounding-rect-normalised x/y, and visibility for up to 40 elements.

### Metrics (`eval/metrics.py`)

Per the SLR's stated evaluation set:

| Metric | Description |
|---|---|
| Task success rate | Fraction of episodes in which the full task completed |
| Recovery success rate | Fraction of episodes in which recovery succeeded despite mutation |
| Average recovery time | Wall-clock seconds from mutation to successful action |
| Average retries | Failed actions before success |
| Average reward | Mean episode return |
| Average steps | Mean steps to task completion |

Also provides `moving_average()` and `convergence_step()` helpers for learning-curve analysis.

### Plots (`eval/plots.py`)

Generates five figures saved to `results/`:

| File | Content |
|---|---|
| `learning_curve.png` | PPO episode returns with moving-average overlay |
| `algo_comparison.png` | Multi-algorithm mean±std bands over seeds |
| `heal_comparison.png` | DQN vs heuristic accuracy bar chart |
| `eval_comparison.png` | Task success + recovery rate by site and strategy |
| `summary.png` | 2×2 combined panel (a–d) for poster/slide use |

### Demo (`demo/`)

`demo/index.html` is a fully self-contained HTML+JS page with four simulated app UIs (login, checkout, admin, signup). It exposes a `__demo` JavaScript object with `loadUI()`, `runStatic()`, `breakUI()`, and `runHealing()` methods, and every step has an on-page button, so it can be driven entirely by clicking. The Python driver `demo/run_demo.py` opens it in a headed Chromium window and hands you the controls; pass `--auto` if you would rather it script the four-beat narrative — *pass → break → fail → recover* — itself, which also moves the healing decision into Python so you can demo the trained DQN. See `demo/README.md` for live presentation instructions.

---

## Configuration (`config.yaml`)

All hyperparameters live in a single file. Every script reads from it; nothing is hardcoded in Python files.

```yaml
seed: 42

env:
  top_k: 15          # candidate elements per step
  actions: [click, type, scroll, wait, back, refresh]
  max_steps: 40      # episode horizon
  embed_dim: 32      # text embedding dimension
  use_sentence_transformers: false   # set true for semantic embeddings

mutations:
  operators:
    rename_text: 0.6
    change_id: 0.6
    reparent: 0.3
    move_position: 0.3
    add_modal: 0.2
    add_confuser: 0.4
  curriculum_fraction: 0.4   # difficulty ramps over first 40% of training

ppo:
  total_timesteps: 200000
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 256
  gamma: 0.99
  ent_coef: 0.01

dqn_heal:
  total_timesteps: 50000
  learning_rate: 0.0005
  buffer_size: 50000
  batch_size: 128
  gamma: 0.95
  exploration_fraction: 0.3
  n_train_samples: 20000
  n_eval_samples: 4000

eval:
  sites: [saucedemo, todomvc, herokuapp]
  episodes_per_site: 30
  headless: true
```

---

## Setup

Requires **Python 3.11+** (verified on 3.14). If `python` on your PATH resolves to the Windows Store stub, use the full interpreter path:
`C:/Users/<you>/AppData/Local/Python/pythoncore-3.14-64/python.exe`.

```bash
# Git-Bash / Linux / macOS
bash setup.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Both scripts create a `.venv` virtual environment, install `requirements.txt`, and run `playwright install chromium`. After setup, activate the environment:

```bash
# Bash
source .venv/Scripts/activate   # Windows
source .venv/bin/activate        # Linux / macOS

# PowerShell
.venv\Scripts\Activate.ps1
```

---

## Running the Pipeline

```bash
# 1. Smoke-test the environment with a random agent
python -m env.dom_sim

# 2a. Train the PPO navigation agent
python agents/train_ppo.py                      # full run (200k steps)
python agents/train_ppo.py --timesteps 20000    # quick sanity check

# 2b. Compare algorithms (PPO / A2C / DQN / random) over multiple seeds
python agents/train_compare.py --seeds 42 7 123 --timesteps 50000

# 3. Train and evaluate the DQN heal module
python heal/dqn_heal.py --train
python heal/dqn_heal.py --eval

# 4. Real-browser evaluation (requires Playwright + Chromium)
#    --strategy: static | heuristic | dqn | hybrid
#    --mutate:   none | light | mixed | heavy
python eval/playwright_eval.py --site saucedemo --strategy hybrid  --mutate mixed
python eval/playwright_eval.py --site todomvc   --strategy static  --mutate mixed
python eval/playwright_eval.py --site herokuapp --strategy hybrid  --mutate mixed

# 5. Generate all charts
python eval/plots.py

# 6. End-to-end pipeline (reduced settings for a quick pass)
python scripts/run_all.py --quick
```

**Outputs:**

| Directory | Contents |
|---|---|
| `models/ppo/` | `ppo_dom.zip` (policy), `monitor.csv` (episode returns) |
| `models/dqn_heal/` | `dqn_heal.zip`, `eval_set.npz`, `eval_raw.pkl` |
| `models/compare/` | Per-algorithm, per-seed `model.zip` + `monitor.csv` |
| `results/` | Metrics JSON files + PNG charts |
| `runs/` | TensorBoard event files (`tensorboard --logdir runs`) |

---

## Results

### Algorithm Comparison (50k steps, 3 seeds)

| Algorithm | Final return (mean±std) | Notes |
|---|---|---|
| PPO | **+9.29 ± 0.15** | Stable convergence |
| DQN | −2.97 ± 0.09 | Peaks at 11.68 then collapses (overestimation) |
| A2C | −4.67 ± 0.14 | Does not learn the task |
| Random | −4.80 ± 0.34 | Floor |

PPO is the clear winner for the navigation task on this environment.

### Heal Accuracy (4,000 eval samples)

| Strategy | Accuracy |
|---|---|
| Heuristic (non-learning) | **0.997** |
| DQN heal | 0.993 |

The heuristic's weighted-similarity scoring is very competitive. The DQN matches it closely and offers a learned confidence score usable for the hybrid fallback.

### Real-Browser Recovery (`mixed` mutation mode)

| Site | Strategy | Task success | Recovery rate |
|---|---|---|---|
| SauceDemo | `static` | 0.50 | 0.00 |
| SauceDemo | `hybrid` | **1.00** | **1.00** |
| TodoMVC | `static` | 0.50 | 0.00 |
| TodoMVC | `hybrid` | **1.00** | **1.00** |
| Herokuapp | `static` | 0.50 | 0.00 |
| Herokuapp | `hybrid` | **0.92** | **0.83** |

The static baseline fails on every mutated episode. The hybrid strategy recovers to 100% on two sites and 92% on the harder Herokuapp scenario (which injects a modal overlay in addition to locator mutations).

See `RESULTS.md` for the full write-up and `SLIDES.md` for the presentation outline.

---

## Project Layout

```
RL_project/
├── common.py                   config loader + seeding
├── config.yaml                 all hyperparameters
├── requirements.txt            Python dependencies
├── setup.sh / setup.ps1        one-time environment setup
├── README.md                   this file
├── RESULTS.md                  experimental results write-up
├── SLIDES.md                   presentation slide outline
├── env/
│   ├── dom_sim.py              fast Gymnasium DOM simulator
│   ├── mutations.py            mutation operators + curriculum
│   └── tasks.py                task definitions (login, add_todo)
├── agents/
│   ├── features.py             DOM feature encoding + text embeddings
│   ├── env_factory.py          environment construction + action wrappers
│   ├── train_ppo.py            PPO training entry point
│   └── train_compare.py        multi-algorithm comparison
├── heal/
│   ├── heuristic.py            deterministic similarity baseline
│   ├── dataset.py              synthetic heal dataset generator
│   ├── page_gen.py             randomised page generator
│   └── dqn_heal.py             DQN heal model (train + eval)
├── eval/
│   ├── baselines.py            static-locator baseline
│   ├── metrics.py              metric definitions
│   ├── playwright_eval.py      real-browser evaluation harness
│   └── plots.py                chart generation
├── scripts/
│   └── run_all.py              end-to-end pipeline runner
├── demo/
│   ├── index.html              self-contained browser demo page
│   ├── run_demo.py             Playwright presentation driver
│   └── README.md               demo instructions
├── models/                     saved checkpoints (ppo/, dqn_heal/, compare/)
├── results/                    metrics JSON + PNG charts
└── runs/                       TensorBoard event files
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `torch` | ≥2.9 | Neural network backend for SB3 |
| `stable-baselines3` | ≥2.9 | PPO, A2C, DQN implementations |
| `gymnasium` | ≥1.0 | RL environment API |
| `numpy` | ≥2.0 | Numeric arrays |
| `playwright` | ≥1.44 | Real-browser evaluation (requires `playwright install chromium`) |
| `matplotlib` | ≥3.9 | Chart generation |
| `pyyaml` | ≥6.0 | `config.yaml` loading |
| `tensorboard` | ≥2.16 | Training metrics logging |
| `tqdm` | ≥4.66 | Progress bars |
| `rich` | ≥13.0 | Required by SB3's `progress_bar=True` |
| `beautifulsoup4` | ≥4.12 | DOM/HTML parsing |
| `lxml` | ≥5.2 | HTML parser backend |
| `sentence-transformers` | ≥2.7 | Optional semantic embeddings (runtime-optional; hashing fallback is default) |

All packages are pinned in `requirements.txt`. The project runs on Python 3.14 with the above version constraints.

---

## Scope and Future Work

**v1 targets:** SauceDemo (login) and TodoMVC (add-item), plus the Herokuapp login page.

**Out of scope for v1** (noted as future directions in the SLR):
- Additional test sites (OrangeHRM, OpenCart, Automation-Exercise)
- Multi-agent RL (MARL) for collaborative recovery
- Vision/screenshot-based features alongside DOM features
- Graph Neural Network policy over the full DOM tree
- Online / continual learning from production test failures
