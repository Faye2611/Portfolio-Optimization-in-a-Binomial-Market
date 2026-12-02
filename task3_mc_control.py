from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (GAMMA, HIGH, LOW, M, RESULTS, X0, X0_IDX, ReturnSampler, build_model,
                    det_pi, eps_pi, evaluate_policy, exit_statistics, run_episode, save_fig,
                    write_csv, write_tex_table)
from task2_policy_iteration import policy_iteration

def train(model, mode: str, eps: float, n_episodes: int, seed: int, checkpoints, v_star: np.ndarray):
    """mode in {'es', 'eps'}.  Returns dict of checkpoint gaps, g_n(x0) names and the final policy."""
    rng = np.random.default_rng(seed)
    sampler = ReturnSampler(rng)
    q = np.where(model.feas, 0.0, -np.inf)             
    N = np.zeros((M, model.nA), dtype=np.int64)
    g = np.argmax(q, axis=1)                           
    pairs = np.argwhere(model.feas)                    
    cps, gaps, g_x0, lens = [], [], [], []
    cp_set = set(checkpoints)
    total_weeks, truncated = 0, 0
    t0 = time.time()

    for n in range(1, n_episodes + 1):
        if mode == "es":
            x_start, a_start = pairs[rng.integers(len(pairs))]
            xs, acts, rews, out = run_episode(model, sampler, rng, int(x_start), g, 0.0, int(a_start))
        else:
            xs, acts, rews, out = run_episode(model, sampler, rng, X0_IDX, g, eps, None)
        total_weeks += len(rews)
        truncated += out == 0

        # first-visit returns: sweep backwards, later assignments (earlier times) overwrite
        G, first = 0.0, {}
        for t in range(len(rews) - 1, -1, -1):
            G = rews[t] + GAMMA * G
            first[(xs[t], acts[t])] = G
        for (x, a), ret in first.items():
            N[x, a] += 1
            q[x, a] += (ret - q[x, a]) / N[x, a]       
        for x in set(xs):                             
            g[x] = np.argmax(q[x])

        if n in cp_set:
            pi = det_pi(model, g) if mode == "es" else eps_pi(model, g, eps)
            v = evaluate_policy(model, pi)
            cps.append(n)
            gaps.append(float(v_star[X0_IDX] - v[X0_IDX]))
            g_x0.append(model.names[g[X0_IDX]])
            lens.append(total_weeks / n)
            print(f"  [{mode}{'' if mode == 'es' else f' eps={eps}'}] n={n:>7d}  gap={gaps[-1]:.6f}  "
                  f"g_n(x0)={g_x0[-1]:<10s} ({time.time() - t0:.0f}s)", flush=True)
    return {"mode": mode, "eps": eps, "seed": seed, "checkpoints": cps, "gaps": gaps,
            "g_x0": g_x0, "avg_train_episode_weeks": lens, "truncated_episodes": int(truncated),
            "g_final": g.copy(), "visited_pairs": int((N > 0).sum()), "feasible_pairs": int(model.feas.sum())}

# Fresh-episode tests (Table 2) and pilot of episode lengths
def test_policy(model, g, eps: float, n: int, seed: int, x_idx: int = X0_IDX):
    rng = np.random.default_rng(seed)
    sampler = ReturnSampler(rng)
    low = high = trunc = 0
    weeks = []
    for _ in range(n):
        _, _, rews, out = run_episode(model, sampler, rng, x_idx, g, eps, None)
        low += out == LOW
        high += out == HIGH
        trunc += out == 0
        weeks.append(len(rews))
    weeks = np.array(weeks)
    return {"lower_frac": low / n, "upper_frac": high / n, "mean_weeks": float(weeks.mean()),
            "se_weeks": float(weeks.std(ddof=1) / np.sqrt(n)), "truncated": int(trunc)}


def pilot_lengths(model, n: int, seed: int):
    """Pilot episode lengths from x0 under (i) the cheapest-portfolio policy, (ii) uniform random
    portfolios (eps = 1), (iii) the optimal policy from Task 2."""
    star = policy_iteration(model)["g"]
    cheapest = np.argmax(model.feas, axis=1)
    out = {}
    for name, g, eps in (("cheapest (initial policy)", cheapest, 0.0),
                         ("uniform random portfolio", cheapest, 1.0),
                         ("optimal (policy iteration)", star, 0.0)):
        rng = np.random.default_rng(seed)
        sampler = ReturnSampler(rng)
        L_ = np.array([len(run_episode(model, sampler, rng, X0_IDX, g, eps, None)[2]) for _ in range(n)])
        out[name] = {"mean": float(L_.mean()), "median": float(np.median(L_)),
                     "p99": float(np.percentile(L_, 99)), "max": int(L_.max())}
    return out

def make_checkpoints(n_episodes: int):
    base = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    cps = [c for c in base if c < n_episodes] + [n_episodes]
    return sorted(set(cps))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300_000, help="training episodes per run")
    ap.add_argument("--eps", type=float, nargs=2, default=[0.1, 0.3], help="two distinct epsilons")
    ap.add_argument("--seed", type=int, default=0, help="base seed (runs use seed, seed+1, seed+2)")
    ap.add_argument("--n-test", type=int, default=20_000, help="fresh test episodes per policy (Table 2)")
    ap.add_argument("--n-pilot", type=int, default=2_000, help="pilot episodes for length study")
    ap.add_argument("--table-eps-index", type=int, default=0, choices=[0, 1],
                    help="which eps-greedy run is shown in the LaTeX Table 2")
    args = ap.parse_args()
    assert args.eps[0] != args.eps[1] and all(0 < e < 1 for e in args.eps)

    model = build_model()
    star = policy_iteration(model)                      
    v_star = star["v"]
    print(f"Benchmark v*(x0) = {v_star[X0_IDX]:.8f} (policy iteration, {star['rounds']} rounds)\n")

    print("Pilot of episode lengths from x0 (weeks to exit):")
    pilot = pilot_lengths(model, args.n_pilot, args.seed + 1000)
    for k, d in pilot.items():
        print(f"  {k:<28s} mean {d['mean']:.1f}  median {d['median']:.0f}  p99 {d['p99']:.0f}  max {d['max']}")
    with open(os.path.join(RESULTS, "pilot_episode_lengths.json"), "w") as f:
        json.dump(pilot, f, indent=1)

    cps = make_checkpoints(args.episodes)
    specs = [("es", 0.0, args.seed), ("eps", args.eps[0], args.seed + 1), ("eps", args.eps[1], args.seed + 2)]
    runs = []
    for mode, eps, seed in specs:
        print(f"\nTraining: {'exploring starts' if mode == 'es' else f'eps-greedy (eps={eps})'} "
              f"| seed {seed} | {args.episodes} episodes")
        runs.append(train(model, mode, eps, args.episodes, seed, cps, v_star))

    def label(r):
        return "Exploring starts" if r["mode"] == "es" else rf"$\varepsilon$-greedy, $\varepsilon={r['eps']}$"

    # Figure 3
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for r, c, m in zip(runs, ("tab:red", "tab:blue", "tab:orange"), ("o", "s", "^")):
        ax.plot(r["checkpoints"], r["gaps"], marker=m, ms=4, lw=1.5, color=c, label=label(r))
    ax.set_xscale("log")
    ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig3_mc_control")

    cap = []
    for r in runs:
        nm = "ES" if r["mode"] == "es" else f"eps={r['eps']}"
        cap.append(f"{nm}: g_n(x0) = {r['g_x0'][0]} at n={r['checkpoints'][0]} -> "
                   f"{r['g_x0'][-1]} at n={r['checkpoints'][-1]}")
    with open(os.path.join(RESULTS, "task3_caption.txt"), "w") as f:
        f.write("Figure 3 caption helper (g_n(x0) at first/last checkpoint):\n" + "\n".join(cap) + "\n")
    print("\n" + "\n".join(cap))

    # Table 2: fresh-episode tests from x0
    tests = []
    for i, r in enumerate(runs):
        pi = det_pi(model, r["g_final"]) if r["mode"] == "es" else eps_pi(model, r["g_final"], r["eps"])
        v = evaluate_policy(model, pi)
        p_up, wk = exit_statistics(model, pi)
        t = test_policy(model, r["g_final"], r["eps"], args.n_test, args.seed + 5000 + i)
        t.update({"policy": "Exploring starts (greedy)" if r["mode"] == "es" else f"eps-greedy (eps={r['eps']})",
                  "portfolio_x0": model.names[r["g_final"][X0_IDX]], "v_pi_x0": float(v[X0_IDX]),
                  "exact_upper_frac": float(p_up[X0_IDX]), "exact_mean_weeks": float(wk[X0_IDX])})
        tests.append(t)
    header = ["Policy", "g(x0)", "Lower exit", "Upper exit", "Mean weeks", "Exact upper", "Exact weeks"]
    rows = [[t["policy"], t["portfolio_x0"], f"{t['lower_frac']:.3f}", f"{t['upper_frac']:.3f}",
             f"{t['mean_weeks']:.1f}", f"{t['exact_upper_frac']:.3f}", f"{t['exact_mean_weeks']:.1f}"]
            for t in tests]
    write_csv(os.path.join(RESULTS, "table2_fresh_episodes.csv"), header, rows)
    sel = [0, 1 + args.table_eps_index]                 
    write_tex_table(os.path.join(RESULTS, "table2_fresh_episodes.tex"), header[:5],
                    [rows[i][:5] for i in sel], align="llrrr")
    print(f"\nTable 2 ({args.n_test} fresh episodes from x0 = {X0} per policy):")
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(r))

    out = {"config": {"episodes": args.episodes, "eps": args.eps, "seed": args.seed, "checkpoints": cps,
                      "n_test": args.n_test, "gamma": GAMMA, "q0": 0.0, "tie_rule": "lowest index (cheapest)",
                      "es_start_distribution": "uniform over all feasible (x, a) pairs",
                      "eps_start": f"x0 = {X0}"},
           "v_star_x0": float(v_star[X0_IDX]),
           "runs": [{k: v for k, v in r.items() if k != "g_final"} for r in runs],
           "final_policy_names": [[model.names[a] for a in r["g_final"]] for r in runs],
           "table2": tests, "pilot": pilot}
    with open(os.path.join(RESULTS, "task3_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nSaved results/task3_results.json, table2_fresh_episodes.{csv,tex}, figures/fig3_mc_control.*")


if __name__ == "__main__":
    main()
