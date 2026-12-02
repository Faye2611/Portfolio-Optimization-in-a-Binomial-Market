from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (ETA, GAMMA, M, RESULTS, X0, X0_IDX, build_model, masked_q, save_fig)


def value_iteration(model, eta: float = ETA, gamma: float = GAMMA, max_sweeps: int = 100_000):
    """Returns dict with final v, greedy policy (lowest index on ties), x0-history and sweep count."""
    v = np.zeros(M)                                   
    history = [float(v[X0_IDX])]                      
    deltas = []
    for k in range(1, max_sweeps + 1):
        v_new = masked_q(model, v, gamma).max(axis=1)   
        delta = float(np.max(np.abs(v_new - v)))
        v = v_new
        history.append(float(v[X0_IDX]))
        deltas.append(delta)
        if delta <= eta:
            break
    q = masked_q(model, v, gamma)
    greedy = np.argmax(q, axis=1)                     
    return {"v": v, "greedy": greedy, "history": history, "deltas": deltas, "sweeps": k, "q": q}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=ETA, help="stopping tolerance (sup-norm)")
    args = ap.parse_args()

    model = build_model()
    res = value_iteration(model, eta=args.eta)
    v, greedy, hist = res["v"], res["greedy"], res["history"]
    name0 = model.names[greedy[X0_IDX]]

    print(f"Value iteration converged in {res['sweeps']} sweeps (eta = {args.eta:g}).")
    print(f"v*(x0 = {X0}) = {v[X0_IDX]:.8f}; greedy portfolio at x0: {name0}")
    print(f"Contraction check: last delta = {res['deltas'][-1]:.2e}")

    # Figure 1
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(range(len(hist)), hist, lw=1.8, color="tab:blue")
    ax.axhline(v[X0_IDX], ls="--", lw=0.8, color="gray")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_title(rf"Value iteration, $x_0={X0}$", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "fig1_value_iteration")

    caption = (f"Value iteration from v_0 = 0: v_k(x_0) against sweep k (x_0 = {X0}). "
               f"Stopped after {res['sweeps']} sweeps (eta = {args.eta:g}); final value "
               f"v(x_0) = {v[X0_IDX]:.6f}; greedy portfolio at x_0: {name0}.")
    with open(os.path.join(RESULTS, "task1_caption.txt"), "w") as f:
        f.write(caption + "\n")

    out = {"eta": args.eta, "gamma": GAMMA, "sweeps": res["sweeps"],
           "v_x0": float(v[X0_IDX]), "greedy_x0": name0,
           "v": v.tolist(), "greedy_idx": greedy.tolist(),
           "greedy_names": [model.names[a] for a in greedy], "history_x0": hist}
    with open(os.path.join(RESULTS, "task1_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("Saved results/task1_results.json, results/task1_caption.txt, results/figures/fig1_value_iteration.*")


if __name__ == "__main__":
    main()
