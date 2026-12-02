"""Parallel episode sampling. A task is (theta, seed, greedy)."""
import multiprocessing as mp

from cartpole_env import make_env, run_episode

_ENV = None
_SCALE = None


def _init_worker(env_cfg):
    global _ENV, _SCALE
    _ENV = make_env(env_cfg)
    _SCALE = float(env_cfg["reward_scale"])


def _task(task):
    theta, seed, greedy = task if len(task) == 3 else (*task, False)
    return run_episode(_ENV, theta, seed, _SCALE, greedy)


class Sampler:
    def __init__(self, env_cfg, n_workers=1):
        self.n_workers = n_workers
        if n_workers > 1:
            self.pool = mp.get_context("fork").Pool(n_workers, initializer=_init_worker,
                                                    initargs=(env_cfg,))
        else:
            self.pool = None
            _init_worker(env_cfg)

    def run(self, tasks):
        if self.pool is None:
            return [_task(t) for t in tasks]
        chunk = max(1, len(tasks) // (4 * self.n_workers))
        return self.pool.map(_task, tasks, chunksize=chunk)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
