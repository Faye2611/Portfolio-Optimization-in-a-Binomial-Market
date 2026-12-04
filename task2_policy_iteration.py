from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (GAMMA, GRID, M, RESULTS, TIE_TOL, X0, X0_IDX, build_model, det_pi,
                    evaluate_policy, masked_q, save_fig, write_csv, write_tex_table)
from task1_value_iteration import value_iteration

WEALTH_SHOWN = (30, 38, 46, 54, 62, 69)       


def policy_iteration(model, g0: np.ndarray | None = None, tie_tol: float = TIE_TOL,
                     gamma: float = GAMMA, max_rounds: int = 1000):
    """
    g0: initial deterministic policy (array of action indices); default = the MOST AGGRESSIVE
    feasible portfolio at every x (largest Var(a.Z); ties -> lowest index).
    Returns dict with policies[j], values[j] = v_{pi_j}, x0-values per round and the final v.
    """
    g = (np.argmax(np.where(model.feas, model.var, -np.inf), axis=1) if g0 is None else g0.copy())
    assert model.feas[np.arange(M), g].all(), "initial policy must be feasible"
    policies, values = [], []
    for j in range(max_rounds):
        v = evaluate_policy(model, det_pi(model, g), gamma)       # policy evaluation
        policies.append(g.copy())
        values.append(v)
        q = masked_q(model, v, gamma)                             # greedy improvement
        best = q.max(axis=1)
        keep = q[np.arange(M), g] >= best - tie_tol               # keep current action in a tie
        g_new = np.where(keep, g, np.argmax(q, axis=1))
        if np.array_equal(g_new, g):
            break
        g = g_new
    return {"policies": policies, "values": values, "v": values[-1], "g": policies[-1],
            "rounds": len(policies) - 1, "x0_values": [float(v[X0_IDX]) for v in values]}


def main():
    model = build_model()
    pi_res = policy_iteration(model)
    vi_res = value_iteration(model)                  
    J = pi_res["rounds"]
    v_pi, g_pi = pi_res["v"], pi_res["g"]
    print(f"Policy iteration converged after {J} improvement rounds "
          f"(policies pi_0..pi_{J}; pi_{J} is stable).")
    print("v_{pi_j}(x0) by round:", [round(x, 8) for x in pi_res["x0_values"]])

    max_diff = float(np.max(np.abs(v_pi - vi_res["v"])))
    diff_states = np.flatnonzero(g_pi != vi_res["greedy"])
    q_vi = vi_res["q"]
    tie_gap = [float(abs(q_vi[x, g_pi[x]] - q_vi[x, vi_res["greedy"][x]])) for x in diff_states]
    print(f"max_x |v_PI - v_VI| = {max_diff:.3e}")
    print(f"States where PI and VI choose different portfolios: {len(diff_states)}"
          + (f" (max Q-gap between the two choices = {max(tie_gap):.2e}, i.e. ties)" if len(diff_states) else ""))

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(range(J + 1), pi_res["x0_values"], "o-", lw=1.8, color="tab:green")
    ax.axhline(v_pi[X0_IDX], ls="--", lw=0.8, color="gray")
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_title(rf"Policy iteration, $x_0={X0}$", fontsize=10)
    ax.set_xticks(range(J + 1))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "fig2_policy_iteration")

    sel_rounds = sorted(set(np.unique(np.linspace(0, J, min(J + 1, 5)).round().astype(int)).tolist()) | {0, min(1, J), J})  # always show initial, first improvement, final
    cols = [int(w - GRID[0]) for w in WEALTH_SHOWN]
    header = ["Round"] + [f"x={w}" for w in WEALTH_SHOWN]
    rows = [[f"j={j}"] + [model.names[pi_res["policies"][j][c]] for c in cols] for j in sel_rounds]
    rows.append(["VI greedy (Task 1)"] + [model.names[vi_res["greedy"][c]] for c in cols])
    write_csv(os.path.join(RESULTS, "table1_policy_iteration.csv"), header, rows)
    write_tex_table(os.path.join(RESULTS, "table1_policy_iteration.tex"), header, rows)
    print("\nTable 1 (portfolios chosen):")
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(r))

    out = {"rounds": J, "x0_values": pi_res["x0_values"], "v_star_x0": float(v_pi[X0_IDX]),
           "greedy_x0": model.names[g_pi[X0_IDX]], "max_abs_diff_vs_VI": max_diff,
           "n_states_policy_differs_from_VI": int(len(diff_states)),
           "max_tie_gap_at_differing_states": float(max(tie_gap)) if tie_gap else 0.0,
           "tie_tol": TIE_TOL, "v": v_pi.tolist(), "policy_names": [model.names[a] for a in g_pi],
           "initial_policy": "most aggressive (highest-variance) feasible portfolio at every wealth"}
    with open(os.path.join(RESULTS, "task2_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nSaved results/task2_results.json, table1_policy_iteration.{csv,tex}, figures/fig2_policy_iteration.*")


if __name__ == "__main__":
    main()