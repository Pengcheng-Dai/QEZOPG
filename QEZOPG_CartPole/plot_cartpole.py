import numpy as np
import matplotlib.pyplot as plt

seed_list = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
path = "./results/main_b4_K3"
metric = "eval_return"          # "eval_return": 随机评估; "greedy_return": 确定性评估


def load(algo):
    table = []
    for seed in seed_list:
        data = np.genfromtxt("{}/{}/seed{}.csv".format(path, algo, seed), delimiter=",", names=True)
        table.append(data[metric])
    x = data["iter"]
    return x, np.array(table)    # table: (种子数, 评估次数)


# 读取数据
x, objective_table_1 = load("BF")
x, objective_table_2 = load("SF")
x, objective_table_3 = load("TF")

# 均值和标准差
regret_curve_1 = np.mean(objective_table_1, axis=0)
std_curve_1 = np.std(objective_table_1, axis=0)
regret_curve_2 = np.mean(objective_table_2, axis=0)
std_curve_2 = np.std(objective_table_2, axis=0)
regret_curve_3 = np.mean(objective_table_3, axis=0)
std_curve_3 = np.std(objective_table_3, axis=0)
print("BF_mean", regret_curve_1[-1], "BF_std", std_curve_1[-1])
print("SF_mean", regret_curve_2[-1], "SF_std", std_curve_2[-1])
print("TF_mean", regret_curve_3[-1], "TF_std", std_curve_3[-1])

# 最优值: 坚持 500 步, 每步 0.1 分
Optimal_curve = np.ones(len(x)) * 50.0

# 画图
plt.figure()
line1, = plt.plot(x, regret_curve_1, color="blue", linestyle='-', marker='o')
# plt.fill_between(x, regret_curve_1 - std_curve_1, regret_curve_1 + std_curve_1, color='blue', alpha=0.3)
#
line2, = plt.plot(x, regret_curve_2, color="purple", linestyle='-', marker='^')
# plt.fill_between(x, regret_curve_2 - std_curve_2, regret_curve_2 + std_curve_2, color='purple', alpha=0.3)
#
line3, = plt.plot(x, regret_curve_3, color="orange", linestyle='-', marker='p')
# plt.fill_between(x, regret_curve_3 - std_curve_3, regret_curve_3 + std_curve_3, color='orange', alpha=0.3)

############截断标准差
plt.fill_between(x, np.clip(regret_curve_1 - std_curve_1, 0, 50),
                    np.clip(regret_curve_1 + std_curve_1, 0, 50), color='blue', alpha=0.3)
plt.fill_between(x, np.clip(regret_curve_2 - std_curve_2, 0, 50),
                    np.clip(regret_curve_2 + std_curve_2, 0, 50), color='purple', alpha=0.3)
plt.fill_between(x, np.clip(regret_curve_3 - std_curve_3, 0, 50),
                    np.clip(regret_curve_3 + std_curve_3, 0, 50), color='orange', alpha=0.3)



line4, = plt.plot(x, Optimal_curve, color="red", linestyle='-')

plt.legend(handles=[line1, line2, line3, line4],
           labels=[r'ZOPO-BF (Algorithm 1)', r'ZOPO-SF (Algorithm 2)', r'ZOPO-TF', r'Optimal value'],
           loc="lower right", fontsize=12)
plt.xlabel("Iteration", fontsize=15)
plt.ylabel("Value of objective function", fontsize=15)
plt.grid(linestyle='--', linewidth=0.5)
plt.title("Performance comparison in CartPole", fontsize=15)
plt.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()
plt.savefig("./CartPole_Comparison_algorithms.png")
plt.savefig("./CartPole_Comparison_algorithms.pdf")
# plt.show()

# BF_mean 37.4828 BF_std 18.639753157163856
# SF_mean 44.650600000000004 SF_std 14.581490515033092
# TF_mean 49.922000000000004 TF_std 0.1315659530425726