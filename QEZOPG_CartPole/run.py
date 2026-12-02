"""Train one (algo, seed).

    python run.py --algo SF --seed 0 --workers 4 --tag main
    python run.py --algo BF --seed 0 --set algo.iterations=200 feedback.biased.b=3

All randomness comes from one rng = default_rng(seed): first the 50 evaluation
seeds are drawn, then everything used in training (v_t, episode seeds, feedback, SF subsets).
"""
import argparse, copy, csv, json, os, time

import numpy as np
import yaml

from cartpole_env import init_theta
from evaluate import evaluate
from feedback import LogisticLink, alpha_bar, delta_sigma, mismatch_error
from rollout import Sampler
from zopo import ALGOS, ZOPO


def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, val = item.split("=", 1)
        node, parts = cfg, key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--set", nargs="*", help="config overrides key.sub=value")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    workers = args.workers or cfg.get("workers", 1)
    x_max = cfg["env"]["horizon"] * cfg["env"]["reward_scale"]

    link_true = LogisticLink(**cfg["feedback"]["human"])
    link_biased = LogisticLink(**cfg["feedback"]["biased"])
    a_clip = cfg["algo"]["alpha_clip"] or alpha_bar(link_biased, x_max)
    eps_sigma = mismatch_error(link_true, link_biased, x_max)

    out_dir = os.path.join(args.out, args.tag, args.algo)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"seed{args.seed}_meta.json"), "w") as f:
        json.dump({"config": cfg, "algo": args.algo, "seed": args.seed, "eps_sigma": eps_sigma,
                   "delta_sigma": delta_sigma(link_biased, x_max), "alpha_clip": a_clip}, f, indent=2)
    print(f"[{args.algo} seed={args.seed}] eps_sigma={eps_sigma:.4f} alpha_clip={a_clip:.3f}", flush=True)

    rng = np.random.default_rng(args.seed)
    eval_seeds = rng.integers(0, 2**31 - 1, size=int(cfg["eval"]["episodes"]))
    sampler = Sampler(cfg["env"], n_workers=workers)
    agent = ZOPO(args.algo, init_theta(), sampler, link_true, link_biased, cfg["algo"], a_clip, rng)

    T, every = int(cfg["algo"]["iterations"]), int(cfg["eval"]["every"])
    fields = ["iter", "true_queries", "eval_return", "eval_return_std", "eval_length",
              "greedy_return", "greedy_length", "train_return", "mean_abs_x", "alpha",
              "theta_norm", "wall_time"]
    t0 = time.time()
    with open(os.path.join(out_dir, f"seed{args.seed}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        last = {}
        for t in range(T + 1):
            if t % every == 0 or t == T:
                row = {"iter": t, "true_queries": agent.true_queries,
                       "train_return": last.get("train_return", np.nan),
                       "mean_abs_x": last.get("mean_abs_x", np.nan),
                       "alpha": last.get("alpha", np.nan),
                       "theta_norm": float(np.linalg.norm(agent.theta)),
                       "wall_time": round(time.time() - t0, 1)}
                row.update(evaluate(sampler, agent.theta, eval_seeds))
                w.writerow(row)
                f.flush()
                print(f"iter {t:5d} | V={row['eval_return']:6.2f} (len {row['eval_length']:5.1f}) "
                      f"greedy V={row['greedy_return']:6.2f} | |x|={row['mean_abs_x']:.2f} "
                      f"|theta|={row['theta_norm']:.2f} | {row['wall_time']}s", flush=True)
            if t < T:
                last = agent.step(t)
    np.save(os.path.join(out_dir, f"seed{args.seed}_theta.npy"), agent.theta)
    sampler.close()


if __name__ == "__main__":
    main()
