# MH6832 Assignment 1 — Portfolio optimisation in a binomial market

Value iteration, policy iteration and first-visit Monte Carlo control for maximising expected  
discounted CARA utility in a finite, time-homogeneous MDP built from a binomial market.

## Repository layout
.
├── README.md                    this file
├── common.py                    shared market, grid, portfolio menu, exact MDP kernel, simulator
├── task1_value_iteration.py     Task 1 -> Figure 1
├── task2_policy_iteration.py    Task 2 -> Figure 2, Table 1
├── task3_mc_control.py          Task 3 -> Figure 3, Table 2
└── results/                     all generated outputs (figures/, CSV/TeX tables, JSON)

## Setup

Python 3.10+ is required. Only `numpy` and `matplotlib` are used.

bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt


## Run

Task by task:

bash
python common.py                         # prints/saves market + menu summary, runs sanity checks
python task1_value_iteration.py          # Figure 1
python task2_policy_iteration.py         # Figure 2, Table 1 (also re-runs Task 1 for the agreement check)
python task3_mc_control.py               # Figure 3, Table 2 (defaults: seed 0, 300,000 episodes, eps = 0.1, 0.3)


Task 3 options: `--episodes N`, `--eps E1 E2`, `--seed S`, `--n-test N`, `--n-pilot N`,  
`--table-eps-index {0,1}`. For a quick smoke test: `python task3_mc_control.py --episodes 10000 --n-test 2000`.

All randomness is seeded, so the same command gives identical output on the same library versions.

## The shared MDP (`common.py`)

| Item        | Choice                                                                                                                                               |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Stocks      | d = 10; `r+` from 0.15 to 0.40, `r-` from −0.12 to −0.35 (linearly spaced); `p` from 0.55 down to 0.52 (all distinct)                                |
| Wealth grid | whole dollars `G = {30,…,69}` (m = 40), `L = 30`, `x0 = 50`, `H = 70`; projection `Φ_G` = floor, with `Low`/`High` absorbing                         |
| Menu `D`    | 35 portfolios: $20/$30/$40 in a single stock (30) + five two-stock pairs ($20 + $20, safest with riskiest, …). `min b(a) = 20 ≤ L`                   |
| Objective   | `U(y) = 1 − exp(−0.02 y)`, `γ = 0.95`; reward uses `Y` *before* projection, next budget is `Φ_G(Y)`                                                  |
| Exact law   | all `2^10 = 1024` weekly outcomes enumerated once; gives `P(x,a,·)` and `E[reward]` used by Tasks 1–2 and by every "evaluate exactly" step in Task 3 |
| Sampling    | Task 3 samples returns from the same law (`ReturnSampler`)                                                                                           |

Portfolio labels: `$30 S4` = $30 in stock 4; `$20 S1 + $20 S10` = $20 in each of stocks 1 and 10.  
The menu is sorted cheapest first, and **all ties (argmax) resolve to the lowest index**.

**Risk–return trade-off at `x0`.** `$40 S10` has `E[a·Z] = 1.60`, `Var = 224.6`, versus `$20 S1` with  
`E[a·Z] = 0.57`, `Var = 7.2`: the riskier position has higher mean *and* higher variance (see  
`results/menu_summary.csv`). `High` is reachable from `x0` (checked in `common.py`).

**Why such volatile stocks (episode-length pilot).** With cumulative weekly utility, a policy that can choose a  
low-volatility position simply stays alive. In a first design with ±2–25 % stocks, the optimal policy's expected  
time to exit from `x0` was in the thousands of weeks, which makes Monte Carlo episodes impractically long. With  
every available position volatile, even the survival-maximising policy exits in ~60 weeks. Piloted lengths  
from `x0` (2,000 episodes, `results/pilot_episode_lengths.json`): cheapest-portfolio policy ≈ 43 weeks, uniform-random  
portfolios ≈ 9 weeks, optimal policy ≈ 68 weeks (max ≈ 480). The simulator also has a 5,000-week safety cap  
(`MAX_WEEKS`), which was never reached (`truncated_episodes = 0` in `task3_results.json`).  
*(Termination is guaranteed anyway: each all-down week lowers wealth by at least one grid step, so `m` consecutive  
all-down weeks always exit.)*

## What each task does

### Task 1 — Value iteration (`task1_value_iteration.py`)

Starts from `v_0 = 0` and applies synchronous Bellman-optimality sweeps with terminal values fixed at zero until  
`max_x |v_{k+1}(x) − v_k(x)| ≤ η`, with **η = 1e-10**. Output: **Figure 1** (`v_k(x0)` vs sweep `k`) and a caption  
helper `results/task1_caption.txt` with the final value and greedy portfolio.

Reported: converged in **338 sweeps**; `v(x0) = 10.764130`; greedy portfolio at `x0`: **`$20 S2`**.

### Task 2 — Policy iteration (`task2_policy_iteration.py`)

Initial policy: the **most aggressive** (highest-variance) feasible portfolio at each wealth. Alternates exact policy  
evaluation (linear solve under the known law) and greedy improvement; **the current portfolio is kept in a tie**  
(tolerance `1e-10`). Stops when the policy is unchanged. The converged value is the benchmark `v*` for Task 3.  
Outputs: **Figure 2** (`v_{π_j}(x0)` vs round `j`) and **Table 1** (portfolios at selected rounds and wealth levels,  
plus the Task 1 greedy row), as `results/table1_policy_iteration.{csv,tex}`.

Reported: converged after **10 improvement rounds**; `v*(x0) = 10.764130`; `max_x |v_PI − v_VI| = 1.4e-9`  
(consistent with the VI stopping error `γη/(1−γ) ≈ 2e-9`); the PI and VI policies coincide at **all 40** wealth levels  
(no tie-driven differences).

### Task 3 — First-visit Monte Carlo control (`task3_mc_control.py`)

Three runs, each with `q_0 = 0`, initial policy = tie rule (cheapest feasible portfolio), and its own seed  
(`seed`, `seed+1`, `seed+2` = 0, 1, 2):

1. **Exploring starts** — `(X_0, A_0)` uniform over all 1250 feasible pairs (positive probability for each), then  
   follow the current deterministic policy.
2. **ε-greedy, ε = 0.1** — start at `x0`, follow `π_n(a|x) = (1−ε)1{a=g_n(x)} + ε/|A(x)|`.
3. **ε-greedy, ε = 0.3** — same, with a second distinct ε.

After each episode, every visited `(x,a)` has its sample mean updated with the discounted return from its **first  
visit**, and `g_n(x) = argmax_a q_n(x,a)` is recomputed at each visited `x` (unvisited states keep their previous  
action). Training budget: **300,000 episodes per run**; checkpoints at `n = 10, 30, 100, 300, 10³, 3·10³, 10⁴, 3·10⁴, 10⁵, 3·10⁵`.

*Figure 3*: at each checkpoint the frozen `π_n` is evaluated **exactly** under the known law (linear solve) from `x0`;  
the plot shows `v*(x0) − v_{π_n}(x0)`. Exploring-starts policies are evaluated greedily; ε-greedy policies keep their  
exploration. `results/task3_caption.txt` lists `g_n(x0)` at the first and last checkpoints for each curve.

*Table 2*: the final exploring-starts policy and the final ε-greedy policies are tested on **20,000 fresh episodes each**  
from `x0` (seed `seed + 5000 + i`), reporting lower/upper exit fractions and mean weeks to exit, next to the exact  
values from linear solves as a cross-check. `table2_fresh_episodes.tex` contains the exploring-starts row and one ε-greedy row (choose with  
`--table-eps-index`); the `.csv` has all three.

Reported (seed 0):

| Run              | final gap `v*(x0) − v_{π_n}(x0)` | `g_n(x0)` first → last checkpoint |
| ---------------- | -------------------------------- | --------------------------------- |
| Exploring starts | 0.056                            | `$20 S1` → `$30 S1`               |
| ε = 0.1          | 1.58                             | `$20 S3 + $20 S8` → `$20 S4`      |
| ε = 0.3          | 3.51                             | `$40 S5` → `$20 S2`               |

| Fresh-episode test (20,000 each) | `g(x0)`  | Lower exit | Upper exit | Mean weeks |
| -------------------------------- | -------- | ---------- | ---------- | ---------- |
| Exploring starts (greedy)        | `$30 S1` | 0.178      | 0.822      | 65.5       |
| ε-greedy, ε = 0.1                | `$20 S4` | 0.264      | 0.736      | 39.3       |
| ε-greedy, ε = 0.3                | `$20 S2` | 0.306      | 0.694      | 21.9       |

Note that the ε-greedy gap includes the permanent cost of exploration (random portfolios exit much sooner, ≈ 9 weeks  
under uniform random choice, so they forfeit weekly rewards); it does not shrink to zero as `n → ∞`, whereas the greedy  
exploring-starts policy can approach the benchmark.

## Output map (what goes in the report)

| Report item               | File(s)                                                                                        |
| ------------------------- | ---------------------------------------------------------------------------------------------- |
| Figure 1                  | `results/figures/fig1_value_iteration.pdf`, caption info in `results/task1_caption.txt`        |
| Figure 2                  | `results/figures/fig2_policy_iteration.pdf`                                                    |
| Table 1                   | `results/table1_policy_iteration.tex` (or `.csv`)                                              |
| Figure 3                  | `results/figures/fig3_mc_control.pdf`, caption info in `results/task3_caption.txt`             |
| Table 2                   | `results/table2_fresh_episodes.tex` (or `.csv`)                                                |
| Market/menu justification | `results/market_summary.csv`, `results/menu_summary.csv`, `results/pilot_episode_lengths.json` |
| All raw numbers           | `results/task{1,2,3}_results.json`                                                             |

## Reproducibility notes

- Tolerances: VI `η = 1e-10`; PI tie tolerance `1e-10`; wealth `Y` is rounded to 9 decimals before projection (used by both  
  the exact kernel and the simulator, so they agree exactly at grid boundaries).
- Seeds: Task 3 uses `numpy.random.default_rng(seed + k)`; pilot uses `seed + 1000`; tests use `seed + 5000 + k`.
- Software used: Python 3.12, numpy 2.x, matplotlib 3.x.

Re-running a task overwrites its files in results/. Close any of those files (for example the CSVs in Excel) before re-running, especially on Windows.
