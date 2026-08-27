"""
ZOPO-AF: Zeroth-Order Policy Optimization with Automated Feedback
================================================================
Single-agent 20x20 gridworld environment.

Notation follows the paper:
- theta      : policy parameter (grid_size^2 x num_actions)
- v_t        : perturbation vector ~ N(0, I)
- mu         : perturbation distance
- D          : trajectory batch size
- N          : number of trials (preference queries)
- alpha_t    : learning rate (= 1/sqrt(t+1))
- hat_sigma  : surrogate link function (automated evaluator)
- sigma      : true link function (human evaluator)
- eps_sigma  : link function mismatch error
- hat_o_tn   : automated feedback in {0,1}
- hat_g_AF_t : gradient estimate in ZOPO-AF
"""

import numpy as np
from scipy import special
from tqdm import trange
import time
import os

# ─────────────────────────────────────────────
# 1. Environment
# ─────────────────────────────────────────────
class GridWorldEnv:
    """
    20x20 single-agent gridworld.

    Actions:
        0: stay
        1: right  (+y)
        2: left   (-y)
        3: up     (-x)
        4: down   (+x)

    Reward:
        +10  upon reaching goal
        -1 - dist  otherwise
    """
    def __init__(self, grid_size=20, goal=(16, 18),
                 noise_max=0.1, noise_min=0.02):
        self.grid_size  = grid_size
        self.goal       = np.array(goal)
        self.noise_max  = noise_max # move noise
        self.noise_min  = noise_min
        self.num_actions = 5
        self.reset()

    def reset(self):
        # fixed start position
        self.pos  = np.array([2, 1]) # start position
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

        at_goal = (np.linalg.norm(self.pos - self.goal) == 0) # distance
        noise   = self.noise_min if at_goal else self.noise_max # fixed noise
        probs   = [1 - noise] + [noise / 4] * 4
        epsilon = perturbations[np.random.choice(5, p=probs)]

        new_pos      = np.clip(self.pos + move_map[action] + epsilon,
                               0, self.grid_size - 1)
        self.pos     = new_pos.astype(int)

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
    """
    theta : (grid_size^2, num_actions)
    state : (2,)  [x, y]
    """
    s_idx  = int(state[0]) * grid_size + int(state[1])
    logits = theta[s_idx, :]
    return special.softmax(logits)


# ─────────────────────────────────────────────
# 3. Trajectory generation
# ─────────────────────────────────────────────
def generate_trajectory(env, theta, H, grid_size):
    """
    Generate one trajectory of length H.

    Returns
    -------
    traj_rewards : list of length H
    """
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
    Collect a batch of D trajectories and return the average
    discounted return.

    Returns
    -------
    avg_return : float
        (1/D) * sum_{i=1}^{D} r(tau_i)
    """
    total = 0.0
    for _ in range(D):
        traj_rewards = generate_trajectory(env, theta, H, grid_size)
        G = sum(gamma**h * r for h, r in enumerate(traj_rewards))
        total += G
    return total / D


# ─────────────────────────────────────────────
# 4. Link functions  (sigma and hat_sigma)
# ─────────────────────────────────────────────
def sigma(x, tau=1.0):
    """True human preference link function (logistic)."""
    return 1.0 / (1.0 + np.exp(-x / tau))


# def hat_sigma(x, tau=1.0, eps_sigma=0.0):
#     """
#     Surrogate (automated) link function.
#     We model the mismatch as a uniform shift:
#         hat_sigma(x) = sigma(x) + eps_sigma * sin(x)
#     clipped to [delta, 1-delta] to satisfy Assumption 2.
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
    Generate one-bit automated feedback hat_o in {0,1}.

    Parameters
    ----------
    R : float
        Batch-wise return difference
        R = (1/D) sum r(tau_{1,i}) - (1/D) sum r(tau_{0,i})

    Returns
    -------
    hat_o : int in {0, 1}
        1  means D_1 is preferred
    """
    p     = hat_sigma(R, tau=tau, eps_sigma=eps_sigma)
    hat_o = np.random.binomial(1, p)
    return hat_o


# ─────────────────────────────────────────────
# 6. ZOPO-AF gradient estimate
#
#    hat_g^AF_t = sign[ sum_{n=1}^{N} (hat_o_{t,n} - 1/2) ] * v_t
# ─────────────────────────────────────────────
def zopo_af_gradient(env, theta, v_t, mu, N, D, H, gamma,
                     grid_size, tau=1.0, eps_sigma=0.0):
    """
    Estimate the policy gradient for ZOPO-AF.

    Parameters
    ----------
    theta     : current policy parameter
    v_t       : perturbation vector, same shape as theta
    mu        : perturbation distance
    N         : number of preference queries (trials)
    D         : trajectory batch size
    H         : planning horizon
    gamma     : discount factor
    eps_sigma : link function mismatch error

    Returns
    -------
    hat_g_AF : gradient estimate, same shape as theta
    votes    : array of N automated feedbacks hat_o_{t,n}
    """
    theta_prime = theta + mu * v_t          # perturbed parameter
    R0_total = 0
    votes = np.zeros(N)
    for n in range(N):
        # collect batch D_0 ~ pi_{theta_t}
        R0 = batch_return(env, theta,       H, D, gamma, grid_size)
        # collect batch D_1 ~ pi_{theta'_t}
        R1 = batch_return(env, theta_prime, H, D, gamma, grid_size)

        # batch-wise return difference  R_{(D_0, D_1)}
        R_diff = R1 - R0

        # automated feedback  hat_o_{t,n} in {0,1}
        votes[n] = automated_feedback(R_diff, tau=tau, eps_sigma=eps_sigma)
        R0_total += R0
    # majority vote gradient estimate  (Eq. policygradientestimation)
    hat_g_AF = np.sign(np.sum(votes - 0.5)) * v_t
    hat_g_AF = hat_g_AF / (np.linalg.norm(hat_g_AF) + 1e-9)
    return_ave = R0_total / N
    return hat_g_AF, votes, return_ave


# ─────────────────────────────────────────────
# 7. ZOPO-AF main loop
# ─────────────────────────────────────────────
def run_zopo_af(seed=0, grid_size=20, goal=(16, 18),
                H=50, D=20, N=20, mu=1.0,
                gamma=0.9, T=1001,
                tau=1.0, eps_sigma=0.1,
                save_path="./results"):

    np.random.seed(seed)
    os.makedirs(save_path, exist_ok=True)

    env   = GridWorldEnv(grid_size=grid_size, goal=goal)
    d_theta = grid_size * grid_size * env.num_actions   # parameter dimension

    # initialise theta_0
    theta = np.zeros((grid_size * grid_size, env.num_actions))

    returns_record  = []   # average discounted return at each iteration
    gradient_norms  = []   # ||nabla V(pi_{theta_t})||  (approximated)

    print(f"\n=== ZOPO-AF | seed={seed} | eps_sigma={eps_sigma} ===")
    start = time.time()

    for t in trange(T):
        # learning rate  alpha_t = 1 / sqrt(t+1)
        # alpha_t = 1.0 / np.sqrt(t + 1)
        alpha_t = 2.0

        # sample perturbation  v_t ~ N(0, I_{d_theta})
        v_t = np.random.randn(grid_size * grid_size, env.num_actions)
        # v_t = v_t / (np.linalg.norm(v_t) + 1e-9)   # normalise for stability

        # estimate gradient
        hat_g_AF, votes, re_ave = zopo_af_gradient(
            env, theta, v_t, mu, N, D, H, gamma,
            grid_size, tau=tau, eps_sigma=eps_sigma)

        # policy parameter update  theta_{t+1} = theta_t + alpha_t * hat_g^AF_t
        theta = theta + alpha_t * hat_g_AF
        returns_record.append(re_ave)
        # # ── evaluation ──────────────────────────────────────────────
        # # approximate current value V(pi_{theta_t}) via Monte-Carlo
        # eval_return = batch_return(env, theta, H, D=D, gamma=gamma,
        #                            grid_size=grid_size)
        # returns_record.append(eval_return)

        # # approximate gradient norm  (finite difference along v_t)
        # R0 = batch_return(env, theta,          H, D, gamma, grid_size)
        # R1 = batch_return(env, theta + mu*v_t, H, D, gamma, grid_size)
        # grad_norm_approx = abs(R1 - R0) / mu
        # gradient_norms.append(grad_norm_approx)
        # save results
        np.save(f"{save_path}/ZOPO_AF_returns_seed{seed}_eps{eps_sigma}_N{N}_D{D}_alpha{alpha_t}.npy",
                np.array(returns_record))

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s")

    # # save results
    # np.save(f"{save_path}/ZOPO_AF_returns_seed{seed}_eps{eps_sigma}.npy",
    #         np.array(returns_record))
    # np.save(f"{save_path}/ZOPO_AF_gradnorms_seed{seed}_eps{eps_sigma}.npy",
    #         np.array(gradient_norms))
    # np.save(f"{save_path}/ZOPO_AF_theta_seed{seed}_eps{eps_sigma}.npy",
    #         theta)

    return returns_record, gradient_norms, theta


# ─────────────────────────────────────────────
# 8. Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # hyper-parameters
    GRID_SIZE  = 20
    GOAL       = (16, 18)
    H          = 50          # planning horizon
    D          = 20           # trajectory batch size
    N          = 20          # number of automated feedback queries per iter
    MU         = 1.0         # perturbation distance
    GAMMA      = 0.9        # discount factor
    T          = 18001         # number of policy iterations
    TAU        = 1.0         # link function temperature
    EPS_SIGMA  = 0.1         # mismatch error  varepsilon_sigma

    SEEDS      = [0,10, 20, 30, 40,50,60,70,80,90]
    # SEEDS = [0]
    SAVE_PATH  = "./AF_results"

    all_returns    = []
    all_gradnorms  = []

    for seed in SEEDS:
        ret, gnorm, _ = run_zopo_af(
            seed=seed,
            grid_size=GRID_SIZE,
            goal=GOAL,
            H=H, D=D, N=N, mu=MU,
            gamma=GAMMA, T=T,
            tau=TAU, eps_sigma=EPS_SIGMA,
            save_path=SAVE_PATH,
        )
        all_returns.append(ret)
        all_gradnorms.append(gnorm)


