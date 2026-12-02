"""ZOPO algorithms.

    TF   : N true feedbacks                      ("ZOPO-TF")
    TF-K : K true feedbacks (same true-query budget as SF)
    BF   : N biased feedbacks                    (Algorithm 1)
    SF   : N biased + K true feedbacks, control-variate synthesis (Algorithm 2)

Every iteration t:
    v_t ~ N(0, I), theta' = theta_t + mu v_t
    for n = 1..n_pairs: batch D0 ~ pi_theta (D episodes), D1 ~ pi_theta' (D episodes)
    x_n = mean return(D1) - mean return(D0)
    g_t = sign[score] v_t / ||v_t||                (normalized direction)
    theta_{t+1} = Proj_R(theta_t + beta g_t)       (constant step; no projection if theta_max is null)
"""
import numpy as np

ALGOS = ("TF", "TF-K", "BF", "SF")


class ZOPO:
    def __init__(self, algo, theta0, sampler, link_true, link_biased, cfg, alpha_clip, rng):
        assert algo in ALGOS, f"unknown algo {algo}"
        self.algo = algo
        self.theta = np.array(theta0, dtype=np.float64)
        self.sampler = sampler
        self.link_true = link_true
        self.link_biased = link_biased
        self.N = int(cfg["N"])
        self.D = int(cfg["D"])
        self.K = int(cfg["K"])
        assert 1 <= self.K <= self.N
        self.mu = float(cfg["mu"])
        self.beta0 = float(cfg["beta0"])
        self.schedule = cfg.get("step_schedule", "constant")      # "constant" or "sqrt"
        self.normalize = bool(cfg.get("normalize", True))
        self.theta_max = cfg.get("theta_max", None)
        self.paired = bool(cfg.get("paired_scenarios", False))
        self.alpha_clip = float(alpha_clip)
        self.rng = rng
        self.true_queries = 0

    def _n_pairs(self):
        return self.K if self.algo == "TF-K" else self.N

    def _sample_return_differences(self, theta, theta_p, n_pairs):
        D = self.D
        seeds = self.rng.integers(0, 2**31 - 1, size=(n_pairs, 2, D))
        if self.paired:                       # D1 faces the same initial states as D0
            seeds[:, 1, :] = seeds[:, 0, :]
        tasks = []
        for n in range(n_pairs):
            tasks += [(theta, seeds[n, 0, i]) for i in range(D)]
            tasks += [(theta_p, seeds[n, 1, i]) for i in range(D)]
        stats = self.sampler.run(tasks)
        rets = np.array([s["return"] for s in stats]).reshape(n_pairs, 2, D)
        x = rets[:, 1, :].mean(axis=1) - rets[:, 0, :].mean(axis=1)
        return x, stats

    def _score(self, x):
        info = {}
        if self.algo in ("TF", "TF-K"):
            o = self.link_true.sample(x, self.rng)
            self.true_queries += len(x)
            return np.sum(o - 0.5), info

        o_hat = self.link_biased.sample(x, self.rng)
        if self.algo == "BF":
            return np.sum(o_hat - 0.5), info

        # ---- SF: control-variate synthesis on a random subset of size K ----
        mu_hat = o_hat.mean()
        idx = self.rng.choice(self.N, size=self.K, replace=False)
        o_k = self.link_true.sample(x[idx], self.rng)
        self.true_queries += self.K
        oh_k = o_hat[idx]
        var = oh_k.var()
        alpha = 0.0 if var < 1e-12 else np.mean((o_k - o_k.mean()) * (oh_k - oh_k.mean())) / var
        alpha = float(np.clip(alpha, -self.alpha_clip, self.alpha_clip))
        o_tilde = o_k - alpha * (oh_k - mu_hat)
        info["alpha"] = alpha
        return np.sum(o_tilde - 0.5), info

    def step(self, t):
        v = self.rng.standard_normal(self.theta.shape)
        theta_p = self.theta + self.mu * v
        x, stats = self._sample_return_differences(self.theta, theta_p, self._n_pairs())
        score, info = self._score(x)
        direction = np.sign(score)
        beta = self.beta0 if self.schedule == "constant" else self.beta0 / np.sqrt(t + 1.0)
        g = v / np.linalg.norm(v) if self.normalize else v
        self.theta = self.theta + beta * direction * g
        if self.theta_max is not None:
            nrm = np.linalg.norm(self.theta)
            if nrm > self.theta_max:
                self.theta *= self.theta_max / nrm
        info.update({"score": float(score), "direction": float(direction), "beta": beta,
                     "mean_abs_x": float(np.mean(np.abs(x))),
                     "train_return": float(np.mean([s["return"] for s in stats])),
                     "true_queries": self.true_queries,
                     "theta_norm": float(np.linalg.norm(self.theta))})
        return info
