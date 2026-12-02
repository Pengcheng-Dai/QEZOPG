"""Evaluation on a FIXED set of initial states (same scenarios at every evaluation)."""
import numpy as np


def evaluate(sampler, theta, eval_seeds):
    st = sampler.run([(theta, s, False) for s in eval_seeds])
    gr = sampler.run([(theta, s, True) for s in eval_seeds])
    r = np.array([s["return"] for s in st])
    g = np.array([s["return"] for s in gr])
    return {"eval_return": float(r.mean()), "eval_return_std": float(r.std()),
            "eval_length": float(np.mean([s["length"] for s in st])),
            "greedy_return": float(g.mean()),
            "greedy_length": float(np.mean([s["length"] for s in gr]))}
