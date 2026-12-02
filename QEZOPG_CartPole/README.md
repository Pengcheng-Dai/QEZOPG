# ZOPO on CartPole-v1

Same structure and conventions as the highway code: constant step + normalized direction,
one rng = default_rng(seed), seeds 0,10,...,90, 50 fixed evaluation scenarios, greedy evaluation.

| file | content |
|---|---|
| cartpole_env.py | CartPole-v1, softmax-linear policy theta in R^{2x5} (d_theta = 10), episode rollout |
| rollout.py | multi-process sampler |
| feedback.py | logistic true / biased links, eps_sigma, alpha_bar |
| zopo.py | TF, TF-K, BF, SF (paired_scenarios / theta_max options as in highway v4+) |
| evaluate.py | stochastic + greedy evaluation on fixed scenarios |
| run.py / run_all.sh / plot.py | one run / all algos x 10 seeds / curves + table |

    pip install -r requirements.txt
    python run.py --algo TF --seed 0 --workers 4 --tag test
    bash run_all.sh
    python plot.py --tag main --metric eval --smooth 5

Return = 0.1 x (steps the pole stays up), max 50.
