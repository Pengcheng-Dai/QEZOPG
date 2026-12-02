import numpy as np
import matplotlib.pyplot as plt

seed_list = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
metric = "eval_return"


def load(path):
    table = []
    for seed in seed_list:
        data = np.genfromtxt("{}/seed{}.csv".format(path, seed), delimiter=",", names=True)
        table.append(data[metric])
    return data["iter"], np.array(table)


curves = [
    ("./results/main_b4_K3/SF", r"$K=3$", "purple", '^'),
    ("./results/main_b4_K4/SF", r"$K=4$", "brown",  'd'),
    ("./results/main_b4_K5/SF", r"$K=5$", "green",  's'),
]

plt.figure()
for path, label, color, marker in curves:
    x, table = load(path)
    mean = np.mean(table, axis=0)
    std = np.std(table, axis=0)
    print(label, "final mean", round(mean[-1], 2), "std", round(std[-1], 2))
    plt.plot(x, mean, color=color, linestyle='-', marker=marker, label=label)
    plt.fill_between(x, np.clip(mean - std, 0, 50), np.clip(mean + std, 0, 50), color=color, alpha=0.2)

plt.plot(x, np.ones(len(x)) * 50.0, color="red", linestyle='-', label="Optimal value")
plt.legend(loc="lower right", fontsize=12)
plt.xlabel("Iteration", fontsize=15)
plt.ylabel("Value of objective function", fontsize=15)
plt.grid(linestyle='--', linewidth=0.5)
plt.title("ZOPO-SF with different K in CartPole", fontsize=15)
plt.tick_params(axis='both', which='major', labelsize=12)
plt.tight_layout()
plt.savefig("./CartPole_SF_K.png")
plt.savefig("./CartPole_SF_K.pdf")
# plt.show()

# $K=3$ final mean 44.65 std 14.58
# $K=4$ final mean 49.82 std 0.5
# $K=5$ final mean 49.85 std 0.36