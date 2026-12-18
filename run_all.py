"""Run every scenario x method, 30 replicates each, and write results/results.json + results/fdr_power.png."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from medst.simulate import simulate
from medst.methods import run, bh

Q = 0.10
REPS = 30
METHODS = ["marginal", "same-data", "split", "cross-fit"]
SCENARIOS = {
    "many exposure-only nulls": dict(n=300, p=500, n_true=10, n_alpha_only=200, n_beta_only=10, effect=0.5, rho=0.3),
    "correlated mediators": dict(n=400, p=500, n_true=10, n_alpha_only=30, n_beta_only=30, effect=0.5, rho=0.6),
    "no true mediators": dict(n=300, p=500, n_true=0, n_alpha_only=100, n_beta_only=100, effect=0.5, rho=0.3),
}


def evaluate(sel, truth):
    fdp = (sel & ~truth).sum() / max(sel.sum(), 1)
    power = (sel & truth).sum() / truth.sum() if truth.sum() else np.nan
    return fdp, power, int((sel & ~truth).sum())


def main():
    os.makedirs("results", exist_ok=True)
    out = {"q": Q, "reps": REPS, "scenarios": {}}
    t0 = time.time()
    for name, kw in SCENARIOS.items():
        out["scenarios"][name] = {"params": kw, "methods": {}}
        for m in METHODS:
            fdp, pw, nfp = [], [], []
            for r in range(REPS):
                d = simulate(seed=1000 + r, **kw)
                a, b, c = evaluate(bh(run(d, m, seed=r), Q), d.truth)
                fdp.append(a); pw.append(b); nfp.append(c)
            res = {"FDR": round(float(np.mean(fdp)), 3),
                   "FDR_se": round(float(np.std(fdp) / np.sqrt(REPS)), 3),
                   "power": None if np.isnan(pw).all() else round(float(np.nanmean(pw)), 3),
                   "mean_false_mediators": round(float(np.mean(nfp)), 2),
                   "any_false_rate": round(float(np.mean(np.array(nfp) > 0)), 3)}
            out["scenarios"][name]["methods"][m] = res
            print(f"{name:28s} {m:10s} {res}")
    out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open("results/results.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    col = {"marginal": "#c0392b", "same-data": "#e67e22", "split": "#2471a3", "cross-fit": "#117a65"}
    for ax, (name, s) in zip(axes, out["scenarios"].items()):
        x = np.arange(len(METHODS))
        f = [s["methods"][m]["FDR"] for m in METHODS]
        p = [s["methods"][m]["power"] or 0 for m in METHODS]
        ax.bar(x - 0.2, f, 0.4, color=[col[m] for m in METHODS], label="FDR")
        ax.bar(x + 0.2, p, 0.4, color=[col[m] for m in METHODS], alpha=0.35, hatch="//", label="power")
        ax.axhline(Q, ls="--", c="k", lw=1)
        ax.set_xticks(x, METHODS, rotation=20); ax.set_title(name, fontsize=10); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("solid = FDR   hatched = power"); axes[0].text(3.3, Q + 0.02, f"target {Q}", ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig("results/fdr_power.png", dpi=150)


if __name__ == "__main__":
    main()
