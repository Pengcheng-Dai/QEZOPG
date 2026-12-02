"""Mean ± std over seeds, optional moving-average smoothing, and a final table.

    python plot.py --tag main --metric eval --smooth 5
    python plot.py --tag main --metric greedy
"""
import argparse, glob, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"BF": "ZOPO-BF", "SF": "ZOPO-SF", "TF": "ZOPO-TF", "TF-K": "ZOPO-TF (K)"}


def smooth(y, k):
    if k <= 1:
        return y
    return pd.Series(y).rolling(k, min_periods=1).mean().values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--algos", nargs="+", default=["TF", "TF-K", "BF", "SF"])
    ap.add_argument("--metric", choices=["eval", "greedy"], default="eval")
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--last", type=int, default=5)
    args = ap.parse_args()
    col = f"{args.metric}_return"

    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for algo in args.algos:
        runs = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.root, args.tag, algo, "seed*.csv")))]
        if not runs:
            continue
        n = min(len(r) for r in runs)
        it = runs[0]["iter"].values[:n]
        R = np.stack([smooth(r[col].values[:n], args.smooth) for r in runs])
        m, s = R.mean(0), R.std(0)
        ax.plot(it, m, label=LABELS.get(algo, algo))
        ax.fill_between(it, m - s, m + s, alpha=0.2)
        final = np.array([r[col].tail(args.last).mean() for r in runs])
        rows.append({"algo": algo, "seeds": len(runs), "final_mean": final.mean(),
                     "final_std": final.std(), "true_queries": max(r["true_queries"].max() for r in runs)})
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Value of objective function")
    ax.set_title(f"CartPole-v1 ({args.tag}, {args.metric})")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(args.root, args.tag, f"curve_{args.metric}.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    print(f"saved {out}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
