"""
Shared definitions

Everything that must be identical across Tasks 1-3 lives here:
  * the binomial market (d = 10 stocks),
  * the whole-dollar wealth grid and the projection Phi_G,
  * the finite portfolio menu D and the feasible sets A(x),
  * the exact finite MDP (transition kernel + expected reward), built by enumerating
    all 2^d = 1024 weekly outcomes,
  * a sampler for Task 3, policy-evaluation helpers and small I/O utilities.

Running `python common.py` prints and saves a summary of the market/menu and checks the
assignment's requirements (non-trivial risk-return trade-off, min b(a) <= L, High reachable).
"""
from __future__ import annotations

import csv
import itertools
import math
import os
from dataclasses import dataclass

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
os.makedirs(FIGS, exist_ok=True)

# Market: d = 10 stocks, weekly returns Z_i = r+_i w.p. p_i, r-_i w.p. 1 - p_i
# Weekly moves are deliberately large (+-12% .. +-40%).  Reason (found by piloting): with the
# cumulative-utility objective, a policy that can pick a low-volatility action simply stays alive for
# thousands of weeks, which makes Monte Carlo episodes impractically long.  With every position this
# volatile, even the survival-maximising policy exits after ~60 weeks on average.
# Riskier stocks (bigger |r|) have higher expected return, so the menu has a genuine risk-return
# trade-off.  The p_i are pairwise distinct.
D = 10
R_PLUS = np.linspace(0.15, 0.40, D)
R_MINUS = -np.linspace(0.12, 0.35, D)
P_UP = np.linspace(0.55, 0.52, D)

# Wealth grid: whole-dollar grid G = {30, ..., 69}, L = 30 < x0 = 50 < H = 70
L, X0, H = 30, 50, 70
GRID = np.arange(L, H, dtype=float)      # g_0 = L < ... < g_{m-1} = 99 < H
M = len(GRID)                            # m = 80
X0_IDX = int(X0 - L)
LOW, HIGH = -1, -2                       # codes for the two absorbing terminal states

# Objective: CARA utility U(y) = 1 - exp(-alpha y), weekly discount gamma
ALPHA = 0.02
GAMMA = 0.95

# Numerical settings shared by the tasks
ETA = 1e-10          # Task 1 stopping tolerance
TIE_TOL = 1e-10      # Task 2 tie tolerance for "keep the current portfolio in a tie"
ROUND_DEC = 9        # y is rounded to 9 decimals before projection (avoids float jitter at
                     # integer boundaries; used identically by the DP kernel and the simulator)
MAX_WEEKS = 5_000    # safety cap for simulated episodes (never reached in practice)


def utility(y):
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


# Projection Phi_G
def project(y):
    """Vectorised Phi_G.  Returns grid index in 0..M-1, or LOW (-1) / HIGH (-2)."""
    yr = np.round(np.asarray(y, dtype=float), ROUND_DEC)
    out = np.floor(yr).astype(np.int64) - L
    out = np.where(yr < L, LOW, out)
    out = np.where(yr >= H, HIGH, out)
    return out


def project_scalar(y: float) -> int:
    yr = round(y, ROUND_DEC)
    if yr < L:
        return LOW
    if yr >= H:
        return HIGH
    return int(math.floor(yr)) - L


# Portfolio menu D (index 0 = cheapest; ties in any argmax resolve to the lowest index)
def build_menu():
    items = []
    for amt in (20, 30, 40):                          # single-stock positions
        for i in range(D):
            a = np.zeros(D)
            a[i] = amt
            items.append((a, f"${amt} S{i + 1}"))
    for i in range(D // 2):                           # two-stock pairs: safest+riskiest, ... ($20 each)
        a = np.zeros(D)
        a[i] = 20
        a[D - 1 - i] = 20
        items.append((a, f"$20 S{i + 1} + $20 S{D - i}"))
    items.sort(key=lambda t: t[0].sum())              # stable sort: cheapest first
    A = np.array([t[0] for t in items])
    names = [t[1] for t in items]
    return A, names


# Exact MDP
@dataclass
class Model:
    A: np.ndarray          # (nA, D) dollar amounts
    b: np.ndarray          # (nA,)   total invested b(a)
    names: list
    feas: np.ndarray       # (M, nA) bool, a in A(x)
    P: np.ndarray          # (M, nA, M) prob. of moving to non-terminal grid state
    P_low: np.ndarray      # (M, nA)    prob. of exiting Low
    P_high: np.ndarray     # (M, nA)    prob. of exiting High
    R: np.ndarray          # (M, nA)    E[U_alpha(Y)]  (reward uses Y before projection)
    mu: np.ndarray         # (nA,) E[a . Z]
    var: np.ndarray        # (nA,) Var(a . Z)

    @property
    def nA(self):
        return self.A.shape[0]


_MODEL = None


def build_model() -> Model:
    """Enumerate all 2^d weekly outcomes once and build the finite MDP (cached)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    A, names = build_menu()
    b = A.sum(axis=1)
    nA = A.shape[0]
    assert b.min() <= L, "need min_a b(a) <= L"

    up = np.array(list(itertools.product((False, True), repeat=D)))          # (2^d, D)
    Z = np.where(up, R_PLUS, R_MINUS)                                         # (2^d, D)
    prob = np.prod(np.where(up, P_UP, 1.0 - P_UP), axis=1)                    # (2^d,)
    assert abs(prob.sum() - 1.0) < 1e-12
    dot = Z @ A.T                                                             # (2^d, nA)

    feas = GRID[:, None] >= b[None, :] - 1e-12
    P = np.zeros((M, nA, M))
    P_low = np.zeros((M, nA))
    P_high = np.zeros((M, nA))
    R = np.zeros((M, nA))
    for a in range(nA):
        Y = GRID[:, None] + dot[:, a][None, :]                                # (M, 2^d)
        nxt = project(Y)
        R[:, a] = utility(Y) @ prob
        for x in range(M):
            if not feas[x, a]:
                continue
            n = nxt[x]
            inn = n >= 0
            P[x, a] = np.bincount(n[inn], weights=prob[inn], minlength=M)
            P_low[x, a] = prob[n == LOW].sum()
            P_high[x, a] = prob[n == HIGH].sum()
    R[~feas] = 0.0

    mean_i = P_UP * R_PLUS + (1 - P_UP) * R_MINUS
    var_i = P_UP * (1 - P_UP) * (R_PLUS - R_MINUS) ** 2
    mu = A @ mean_i
    var = (A ** 2) @ var_i
    _MODEL = Model(A, b, names, feas, P, P_low, P_high, R, mu, var)
    return _MODEL


# Dynamic-programming helpers
def masked_q(model: Model, v: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """q(x,a) = E[U(Y) + gamma v(Phi(Y))] with -inf for infeasible actions (terminal v = 0)."""
    q = model.R + gamma * (model.P @ v)
    return np.where(model.feas, q, -np.inf)


def det_pi(model: Model, g: np.ndarray) -> np.ndarray:
    pi = np.zeros((M, model.nA))
    pi[np.arange(M), g] = 1.0
    return pi


def eps_pi(model: Model, g: np.ndarray, eps: float) -> np.ndarray:
    """pi(a|x) = (1-eps) 1{a = g(x)} + eps / |A(x)| on A(x)."""
    n_feas = model.feas.sum(axis=1)
    pi = model.feas * (eps / n_feas)[:, None]
    pi[np.arange(M), g] += 1.0 - eps
    return pi


def _pi_matrices(model: Model, pi: np.ndarray):
    P_pi = np.einsum("xa,xas->xs", pi, model.P)
    r_pi = (pi * model.R).sum(axis=1)
    return P_pi, r_pi


def evaluate_policy(model: Model, pi: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Exact v_pi under the known law: solve (I - gamma P_pi) v = r_pi."""
    P_pi, r_pi = _pi_matrices(model, pi)
    return np.linalg.solve(np.eye(M) - gamma * P_pi, r_pi)


def exit_statistics(model: Model, pi: np.ndarray):
    """Exact (undiscounted) upper-exit probability and expected weeks to exit from each x."""
    P_pi, _ = _pi_matrices(model, pi)
    p_high_pi = (pi * model.P_high).sum(axis=1)
    I = np.eye(M)
    p_up = np.linalg.solve(I - P_pi, p_high_pi)
    weeks = np.linalg.solve(I - P_pi, np.ones(M))
    return p_up, weeks


def high_reachable_from_x0(model: Model) -> bool:
    seen = {X0_IDX}
    stack = [X0_IDX]
    while stack:
        x = stack.pop()
        for a in np.flatnonzero(model.feas[x]):
            if model.P_high[x, a] > 0:
                return True
            for y in np.flatnonzero(model.P[x, a] > 0):
                if y not in seen:
                    seen.add(int(y))
                    stack.append(int(y))
    return False


# Sampling (Task 3 and fresh-episode tests)
class ReturnSampler:
    """Draws weekly return vectors Z from the binomial law, in blocks for speed."""

    def __init__(self, rng: np.random.Generator, block: int = 8192):
        self.rng, self.block = rng, block
        self.buf, self.i = None, block

    def draw(self) -> np.ndarray:
        if self.i >= self.block:
            u = self.rng.random((self.block, D))
            self.buf = np.where(u < P_UP, R_PLUS, R_MINUS)
            self.i = 0
        z = self.buf[self.i]
        self.i += 1
        return z


def run_episode(model: Model, sampler: ReturnSampler, rng: np.random.Generator, x_idx: int,
                g: np.ndarray, eps: float = 0.0, first_action: int | None = None):
    """
    Simulate one episode from grid index x_idx until exit.
      * action = first_action at t = 0 if given (exploring starts),
      * otherwise eps-greedy w.r.t. the deterministic policy g (eps = 0 -> greedy).
    Rewards use Y before projection; the next budget is Phi_G(Y).
    Returns (states, actions, rewards, outcome) with outcome in {LOW, HIGH, 0 = truncated}.
    """
    feas_lists = _feas_lists(model)
    xs, acts, rews = [], [], []
    A = model.A
    for t in range(MAX_WEEKS):
        if t == 0 and first_action is not None:
            a = int(first_action)
        elif eps > 0.0 and rng.random() < eps:
            fl = feas_lists[x_idx]
            a = int(fl[rng.integers(len(fl))])
        else:
            a = int(g[x_idx])
        y = GRID[x_idx] + float(A[a] @ sampler.draw())
        xs.append(x_idx)
        acts.append(a)
        rews.append(1.0 - math.exp(-ALPHA * y))
        nxt = project_scalar(y)
        if nxt < 0:
            return xs, acts, rews, nxt
        x_idx = nxt
    return xs, acts, rews, 0


_FEAS_LISTS = None


def _feas_lists(model: Model):
    global _FEAS_LISTS
    if _FEAS_LISTS is None:
        _FEAS_LISTS = [np.flatnonzero(model.feas[x]) for x in range(M)]
    return _FEAS_LISTS


# Output helpers
def tex_escape(s: str) -> str:
    for ch, rep in (("\\", r"\textbackslash{}"), ("$", r"\$"), ("%", r"\%"), ("&", r"\&"),
                    ("_", r"\_"), ("#", r"\#")):
        s = s.replace(ch, rep)
    return s


def write_csv(path: str, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_tex_table(path: str, header, rows, align: str | None = None):
    """Write a booktabs tabular fragment (no caption; add that in the report)."""
    align = align or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(tex_escape(str(h)) for h in header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(tex_escape(str(c)) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=300, bbox_inches="tight")


def main():
    model = build_model()
    os.makedirs(RESULTS, exist_ok=True)

    mean_i = P_UP * R_PLUS + (1 - P_UP) * R_MINUS
    sd_i = np.sqrt(P_UP * (1 - P_UP)) * (R_PLUS - R_MINUS)
    write_csv(os.path.join(RESULTS, "market_summary.csv"),
              ["stock", "r_plus", "r_minus", "p_up", "mean", "std"],
              [[f"S{i + 1}", R_PLUS[i], R_MINUS[i], P_UP[i], round(mean_i[i], 5), round(sd_i[i], 5)]
               for i in range(D)])
    write_csv(os.path.join(RESULTS, "menu_summary.csv"),
              ["idx", "portfolio", "b(a)", "E[a.Z]", "Var(a.Z)", "feasible_at_x0"],
              [[k, model.names[k], model.b[k], round(model.mu[k], 5), round(model.var[k], 5),
                bool(model.feas[X0_IDX, k])] for k in range(model.nA)])

    print(f"d = {D} stocks | grid {int(GRID[0])}..{int(GRID[-1])} (m = {M}), L = {L}, x0 = {X0}, H = {H}")
    print(f"alpha = {ALPHA}, gamma = {GAMMA} | menu size |D| = {model.nA}")
    print("p_i pairwise distinct:", len(set(P_UP.tolist())) == D)
    print("min_a b(a) =", model.b.min(), "<= L =", L, ":", model.b.min() <= L)

    feas0 = np.flatnonzero(model.feas[X0_IDX])
    agg = feas0[np.argmax(model.var[feas0])]
    con = feas0[np.argmin(model.var[feas0])]
    print(f"Risk-return pair in A(x0): aggressive '{model.names[agg]}' "
          f"(mean {model.mu[agg]:.4f}, var {model.var[agg]:.4f})  vs  conservative '{model.names[con]}' "
          f"(mean {model.mu[con]:.4f}, var {model.var[con]:.4f})")
    assert model.mu[agg] > model.mu[con] and model.var[agg] > model.var[con]
    print("High reachable from x0 with positive probability:", high_reachable_from_x0(model))
    assert high_reachable_from_x0(model)
    assert model.feas.any(axis=1).all(), "every grid state needs a feasible action"
    rowsum = model.P.sum(axis=2) + model.P_low + model.P_high
    assert np.allclose(rowsum[model.feas], 1.0), "kernel rows must sum to one"
    print("Kernel sanity checks passed. Summaries saved to results/.")


if __name__ == "__main__":
    main()
