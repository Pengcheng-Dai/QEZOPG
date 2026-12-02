"""CartPole-v1 with a softmax-linear policy.

State s = (x, x_dot, angle, angle_dot) in R^4, actions {0: push left, 1: push right}.
Features phi(s) = [s / s_scale; 1] in R^5, so theta in R^{2 x 5}, d_theta = 10.

    pi(a | s; theta) = exp(theta_a^T phi(s)) / sum_a' exp(theta_a'^T phi(s))

True return: r(tau) = reward_scale * (number of steps the pole stays up), in [0, H * reward_scale],
H = 500 for CartPole-v1. The agent never sees this return; it is only used to simulate the
preference feedback and to evaluate the policy.
"""
import numpy as np
import gymnasium as gym

N_ACTIONS = 2
OBS_DIM = 4
S_SCALE = np.array([2.4, 3.0, 0.2095, 3.0])  # position limit, typical velocity, angle limit, ang. velocity


def make_env(env_cfg):
    return gym.make("CartPole-v1", max_episode_steps=int(env_cfg["horizon"]))


def features(obs):
    return np.append(np.asarray(obs, dtype=np.float64) / S_SCALE, 1.0)


def action_probs(theta, obs):
    logits = theta @ features(obs)
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


def init_theta():
    """theta = 0, i.e. the uniform random policy."""
    return np.zeros((N_ACTIONS, OBS_DIM + 1))


def run_episode(env, theta, seed, reward_scale, greedy=False):
    """One episode. `seed` fixes both the initial state and the action sampling."""
    rng = np.random.default_rng(int(seed))
    obs, _ = env.reset(seed=int(seed))
    length, done = 0, False
    while not done:
        p = action_probs(theta, obs)
        a = int(np.argmax(p)) if greedy else int(rng.random() < p[1])
        obs, _, terminated, truncated, _ = env.step(a)
        length += 1
        done = terminated or truncated
    return {"return": reward_scale * length, "length": length}
