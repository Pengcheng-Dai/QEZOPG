"""
ZOPO-SF: Zeroth-Order Policy Optimization with Synthetic Feedback (CVE)
=======================================================================
Single-agent 20x20 gridworld environment.

Notation follows the paper:
- theta        : policy parameter (grid_size^2 x num_actions)
- v_t          : perturbation vector ~ N(0, I)
- mu           : perturbation distance
- D            : trajectory batch size
- N            : number of automated feedback queries per iteration
- K            : number of human feedback queries per iteration  (K <= N)
- alpha_t      : learning rate (= 1/sqrt(t+1))
- sigma        : true human preference link function
- hat_sigma    : surrogate (automated) link function
- eps_sigma    : link function mismatch error  varepsilon_sigma
- o_{t,i_k}   : human feedback in {0,1}
- hat_o_{t,n} : automated feedback in {0,1}
- mu_hat_o_t  : empirical mean of automated scores  (1/N) sum hat_o_{t,n}
- alpha_t_cve : CVE coefficient  hat_alpha_t
- tilde_o     : CVE-debiased feedback
- hat_g_SF_t  : gradient estimate in ZOPO-SF
"""

import numpy as np
from scipy import special
from tqdm import trange
import time
import os


# ─────────────────────────────────────────────
# 1. Environment  (same as ZOPO-AF)
# ─────────────────────────────────────────────
class GridWorldEnv:
    """
    10x10 single-agent gridworld.

    Actions:
        0: stay
        1: right  (+y)
        2: left   (-y)
        3: up     (-x)
        4: down   (+x)

    Reward:
        +100  upon reaching goal
        -1 - dist  otherwise
    """
    def __init__(self, grid_size=20, goal=(16, 18),
                 noise_max=0.1, noise_min=0.02):
        self.grid_size   = grid_size
        self.goal        = np.array(goal)
        self.noise_max   = noise_max
        self.noise_min   = noise_min
        self.num_actions = 5
        self.reset()

    def reset(self):
        self.pos  = np.array([2, 1])
        self.done = False
        return self.pos.copy()

    def step(self, action):
        if self.done:
            return self.pos.copy(), 0.0, True

        move_map = {
            0: np.array([ 0,  0]),
            1: np.array([ 0,  1]),
            2: np.array([ 0, -1]),
            3: np.array([-1,  0]),
            4: np.array([ 1,  0]),
        }
        perturbations = list(move_map.values())

        at_goal = (np.linalg.norm(self.pos - self.goal) == 0)
        noise   = self.noise_min if at_goal else self.noise_max
        probs   = [1 - noise] + [noise / 4] * 4
        epsilon = perturbations[np.random.choice(5, p=probs)]

        new_pos  = np.clip(self.pos + move_map[action] + epsilon,
                           0, self.grid_size - 1)
        self.pos = new_pos.astype(int)

        if np.linalg.norm(self.pos - self.goal) == 0:
            self.done = True
            reward    = 10.0
        else:
            dist   = np.linalg.norm(self.pos - self.goal)
            reward = -1.0 - dist

        return self.pos.copy(), reward, self.done


# ─────────────────────────────────────────────
# 2. Softmax policy
# ─────────────────────────────────────────────
def softmax_policy(theta, state, grid_size):
    s_idx  = int(state[0]) * grid_size + int(state[1])
    logits = theta[s_idx, :]
    return special.softmax(logits)


# ─────────────────────────────────────────────
# 3. Trajectory generation
# ─────────────────────────────────────────────
def generate_trajectory(env, theta, H, grid_size):
    env.reset()
    state        = env.pos.copy()
    traj_rewards = []

    for _ in range(H):
        probs  = softmax_policy(theta, state, grid_size)
        action = np.random.choice(env.num_actions, p=probs)
        state, reward, done = env.step(action)
        traj_rewards.append(reward)
        if done:
            break

    return traj_rewards


def batch_return(env, theta, H, D, gamma, grid_size):
    """
    Average discounted return over D trajectories.
    Corresponds to (1/D) sum_{i=1}^D r(tau_i) in the paper.
    """
    total = 0.0
    for _ in range(D):
        traj_rewards = generate_trajectory(env, theta, H, grid_size)
        G = sum(gamma**h * r for h, r in enumerate(traj_rewards))
        total += G
    return total / D


# ─────────────────────────────────────────────
# 4. Link functions
# ─────────────────────────────────────────────
def sigma(x, tau=1.0):
    """True human preference link function (logistic)."""
    return 1.0 / (1.0 + np.exp(-x / tau))


# def hat_sigma(x, tau=1.0, eps_sigma=0.0):
#     """
#     Surrogate automated link function with mismatch error eps_sigma.
#         hat_sigma(x) = sigma(x) + eps_sigma * sin(x)
#     clipped to satisfy Assumption~2 (non-saturating).
#     """
#     val = sigma(x, tau) + eps_sigma * np.sin(x)
#     return np.clip(val, 1e-6, 1 - 1e-6)
def hat_sigma(x, tau=1.0, eps_sigma=0.0):
    """True human preference link function (logistic)."""
    return 1.0 / (1.0 + np.exp(-x / (tau+5)))

# ─────────────────────────────────────────────
# 5. Automated feedback  hat_o_{t,n}
# ─────────────────────────────────────────────
def automated_feedback(R, tau=1.0, eps_sigma=0.0):
    """
    One-bit automated feedback hat_o_{t,n} ~ Bernoulli(hat_sigma(R)).

    Parameters
    ----------
    R : float
        Batch-wise return difference  R_{(D_0, D_1)}

    Returns
    -------
    hat_o : int in {0,1}
    """
    p = hat_sigma(R, tau=tau, eps_sigma=eps_sigma)
    return np.random.binomial(1, p)


# ─────────────────────────────────────────────
# 6. Human feedback  o_{t,i_k}
# ─────────────────────────────────────────────
def human_feedback(R, tau=1.0):
    """
    One-bit human feedback o_{t,i_k} ~ Bernoulli(sigma(R)).

    Parameters
    ----------
    R : float
        Batch-wise return difference  R_{(D_0, D_1)}

    Returns
    -------
    o : int in {0,1}
    """
    p = sigma(R, tau=tau)
    return np.random.binomial(1, p)


# ─────────────────────────────────────────────
# 7. CVE coefficient estimation
#
#    hat_alpha_t = Cov[{o_{t,i_k}}, {hat_o_{t,i_k}}]
#                 / Var[{hat_o_{t,i_k}}]
# ─────────────────────────────────────────────
def estimate_cve_coefficient(o_human, hat_o_subset):
    """
    Estimate CVE coefficient hat_alpha_t from K annotated pairs.

    Parameters
    ----------
    o_human     : array of shape (K,)  human feedbacks  o_{t,i_k}
    hat_o_subset: array of shape (K,)  automated feedbacks  hat_o_{t,i_k}

    Returns
    -------
    hat_alpha_t : float
    """
    cov = np.cov(o_human, hat_o_subset, ddof=1)[0, 1]
    var = np.var(hat_o_subset, ddof=1)

    if var < 1e-10:
        return 0.0      # degenerate case: no variance in automated scores

    return cov / var


# ─────────────────────────────────────────────
# 8. ZOPO-SF gradient estimate
#
#    Step 2: collect N automated feedbacks  hat_o_{t,n}
#    Step 3: randomly select K subset indices {i_1,...,i_K}
#             query human evaluator for  o_{t,i_k}
#    Step 4: compute mu_hat_o_t, hat_alpha_t, tilde_o_{t,i_k}
#    Step 5: hat_g^SF_t = sign[sum_k (tilde_o_{t,i_k} - 1/2)] * v_t
# ─────────────────────────────────────────────
def zopo_sf_gradient(env, theta, v_t, mu, N, K, D, H, gamma,
                     grid_size, tau=1.0, eps_sigma=0.0):
    """
    Estimate the policy gradient for ZOPO-SF.

    Parameters
    ----------
    theta     : current policy parameter
    v_t       : perturbation vector, same shape as theta
    mu        : perturbation distance
    N         : total number of automated feedback queries
    K         : number of human annotation queries  (K <= N)
    D         : trajectory batch size
    H         : planning horizon
    gamma     : discount factor
    eps_sigma : link function mismatch error  varepsilon_sigma

    Returns
    -------
    hat_g_SF    : gradient estimate, same shape as theta
    hat_alpha_t : estimated CVE coefficient
    tilde_o     : debiased feedbacks, shape (K,)
    """
    assert K <= N, "K must be <= N"

    theta_prime = theta + mu * v_t

    # ── Step 2: collect N automated feedbacks and return differences ──
    hat_o_all = np.zeros(N)   # hat_o_{t,n}  for n = 1,...,N
    R_diff_all = np.zeros(N)  # R_{(D^{t,n}_0, D^{t,n}_1)}
    R0_total = 0
    for n in range(N):
        R0 = batch_return(env, theta,       H, D, gamma, grid_size)
        R1 = batch_return(env, theta_prime, H, D, gamma, grid_size)
        R_diff_all[n] = R1 - R0
        hat_o_all[n]  = automated_feedback(R_diff_all[n],
                                           tau=tau, eps_sigma=eps_sigma)
        R0_total += R0
    # ── Step 3: randomly select subset of size K  {i_1,...,i_K} ──────
    subset_idx = np.random.choice(N, size=K, replace=False)  # {i_1,...,i_K}

    # query human evaluator for the K selected pairs
    o_human      = np.zeros(K)   # o_{t,i_k}
    hat_o_subset = hat_o_all[subset_idx]  # hat_o_{t,i_k}

    for k, idx in enumerate(subset_idx):
        o_human[k] = human_feedback(R_diff_all[idx], tau=tau)

    # ── Step 4: compute CVE estimator ────────────────────────────────
    # empirical mean of automated scores  mu_hat_o_t = (1/N) sum hat_o_{t,n}
    mu_hat_o_t = np.mean(hat_o_all)

    # CVE coefficient  hat_alpha_t
    hat_alpha_t = estimate_cve_coefficient(o_human, hat_o_subset)

    # debiased feedback  tilde_o_{t,i_k} = o_{t,i_k} - hat_alpha_t*(hat_o_{t,i_k} - mu_hat_o_t)
    tilde_o = o_human - hat_alpha_t * (hat_o_subset - mu_hat_o_t)

    # ── Step 5: majority vote on debiased feedback ───────────────────
    # hat_g^SF_t = sign[ sum_{k=1}^K (tilde_o_{t,i_k} - 1/2) ] * v_t
    hat_g_SF = np.sign(np.sum(tilde_o - 0.5)) * v_t
    hat_g_SF = hat_g_SF / (np.linalg.norm(hat_g_SF) + 1e-9)
    return_ave = R0_total / N
    return hat_g_SF, hat_alpha_t, tilde_o, return_ave


# ─────────────────────────────────────────────
# 9. ZOPO-SF main loop
# ─────────────────────────────────────────────
def run_zopo_sf(seed=0, grid_size=20, goal=(16, 18),
                H=50, D=20, N=20, K=10, mu=1.0,
                gamma=0.9, T=500,
                tau=1.0, eps_sigma=0.1,
                save_path="./results"):

    np.random.seed(seed)
    os.makedirs(save_path, exist_ok=True)

    env = GridWorldEnv(grid_size=grid_size, goal=goal)

    # initialise theta_0
    theta = np.zeros((grid_size * grid_size, env.num_actions))

    returns_record  = []
    gradient_norms  = []
    alpha_record    = []   # track CVE coefficient hat_alpha_t

    print(f"\n=== ZOPO-SF | seed={seed} | eps_sigma={eps_sigma} | K={K}/{N} ===")
    start = time.time()

    for t in trange(T):
        # learning rate  alpha_t = 1 / sqrt(t+1)
        # alpha_t = 1.0 / np.sqrt(t + 1)
        alpha_t = 2.0
        # sample perturbation  v_t ~ N(0, I_{d_theta})
        v_t = np.random.randn(grid_size * grid_size, env.num_actions)
        # v_t = v_t / (np.linalg.norm(v_t) + 1e-9)

        # estimate gradient via CVE
        hat_g_SF, hat_alpha_t, tilde_o, re_ave = zopo_sf_gradient(
            env, theta, v_t, mu, N, K, D, H, gamma,
            grid_size, tau=tau, eps_sigma=eps_sigma)

        # policy parameter update  theta_{t+1} = theta_t + alpha_t * hat_g^SF_t
        theta = theta + alpha_t * hat_g_SF
        returns_record.append(re_ave)
        # # ── evaluation ──────────────────────────────────────────────
        # eval_return = batch_return(env, theta, H, D=D, gamma=gamma,
        #                            grid_size=grid_size)
        # returns_record.append(eval_return)
        #
        # R0 = batch_return(env, theta,          H, D, gamma, grid_size)
        # R1 = batch_return(env, theta + mu*v_t, H, D, gamma, grid_size)
        # grad_norm_approx = abs(R1 - R0) / mu
        # gradient_norms.append(grad_norm_approx)
        # alpha_record.append(hat_alpha_t)
        # save results
        np.save(f"{save_path}/ZOPO_SF_returns_seed{seed}_eps{eps_sigma}_N{N}_D{D}_alpha{alpha_t}_K{K}.npy",
                np.array(returns_record))

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s")

    # # save results
    # np.save(f"{save_path}/ZOPO_SF_returns_seed{seed}_eps{eps_sigma}_K{K}.npy",
    #         np.array(returns_record))
    # np.save(f"{save_path}/ZOPO_SF_gradnorms_seed{seed}_eps{eps_sigma}_K{K}.npy",
    #         np.array(gradient_norms))
    # np.save(f"{save_path}/ZOPO_SF_alpha_seed{seed}_eps{eps_sigma}_K{K}.npy",
    #         np.array(alpha_record))
    # np.save(f"{save_path}/ZOPO_SF_theta_seed{seed}_eps{eps_sigma}_K{K}.npy",
    #         theta)

    return returns_record, gradient_norms, alpha_record, theta


# ─────────────────────────────────────────────
# 10. Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # hyper-parameters
    GRID_SIZE  = 20
    GOAL       = (16, 18)
    H          = 50          # planning horizon
    D          = 20           # trajectory batch size
    N          = 20          # number of automated feedback queries per iter
    K          = 10           # number of human feedback queries  (K <= N)
    MU         = 1.0         # perturbation distance  mu
    GAMMA      = 0.9       # discount factor  gamma
    T          = 18001         # number of policy iterations
    TAU        = 1.0         # link function temperature  tau
    EPS_SIGMA  = 0.1         # mismatch error  varepsilon_sigma

    SEEDS      = [0,10, 20, 30, 40,50,60,70,80,90]
    # SEEDS = [0]
    SAVE_PATH  = "./SF_results"

    all_returns   = []
    all_gradnorms = []
    all_alphas    = []

    for seed in SEEDS:
        ret, gnorm, alphas, _ = run_zopo_sf(
            seed=seed,
            grid_size=GRID_SIZE,
            goal=GOAL,
            H=H, D=D, N=N, K=K, mu=MU,
            gamma=GAMMA, T=T,
            tau=TAU, eps_sigma=EPS_SIGMA,
            save_path=SAVE_PATH,
        )
        all_returns.append(ret)
        all_gradnorms.append(gnorm)
        all_alphas.append(alphas)

    # # ── plot ────────────────────────────────────────────────────────
    # import matplotlib.pyplot as plt
    #
    # mean_ret   = np.mean(all_returns,   axis=0)
    # std_ret    = np.std(all_returns,    axis=0)
    # mean_gnorm = np.mean(all_gradnorms, axis=0)
    # std_gnorm  = np.std(all_gradnorms,  axis=0)
    # mean_alpha = np.mean(all_alphas,    axis=0)
    # std_alpha  = np.std(all_alphas,     axis=0)
    #
    # iters = np.arange(T)
    #
    # fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    #
    # # learning curve
    # axes[0].plot(iters, mean_ret, label="ZOPO-SF")
    # axes[0].fill_between(iters,
    #                      mean_ret - std_ret,
    #                      mean_ret + std_ret, alpha=0.3)
    # axes[0].set_xlabel("Iteration $t$")
    # axes[0].set_ylabel("Average Discounted Return $V(\\pi_{\\theta_t})$")
    # axes[0].set_title("ZOPO-SF: Learning Curve")
    # axes[0].legend(); axes[0].grid(True)
    #
    # # gradient norm
    # axes[1].plot(iters, mean_gnorm, label="ZOPO-SF", color="orange")
    # axes[1].fill_between(iters,
    #                      mean_gnorm - std_gnorm,
    #                      mean_gnorm + std_gnorm, alpha=0.3, color="orange")
    # axes[1].set_xlabel("Iteration $t$")
    # axes[1].set_ylabel("Approx. Gradient Norm $\\|\\nabla V(\\pi_{\\theta_t})\\|$")
    # axes[1].set_title("ZOPO-SF: Gradient Norm")
    # axes[1].legend(); axes[1].grid(True)
    #
    # # CVE coefficient hat_alpha_t
    # axes[2].plot(iters, mean_alpha, label="$\\hat{\\alpha}_t$", color="green")
    # axes[2].fill_between(iters,
    #                      mean_alpha - std_alpha,
    #                      mean_alpha + std_alpha, alpha=0.3, color="green")
    # axes[2].set_xlabel("Iteration $t$")
    # axes[2].set_ylabel("CVE Coefficient $\\hat{\\alpha}_t$")
    # axes[2].set_title("ZOPO-SF: Adaptive CVE Coefficient")
    # axes[2].legend(); axes[2].grid(True)
    #
    # plt.tight_layout()
    # plt.savefig(f"{SAVE_PATH}/ZOPO_SF_results.pdf", dpi=150)
    # plt.savefig(f"{SAVE_PATH}/ZOPO_SF_results.png", dpi=150)
    # plt.show()
    # print("Figures saved.")
