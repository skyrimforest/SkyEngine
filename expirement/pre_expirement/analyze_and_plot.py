'''
@Project ：SkyEngine 
@File    ：analyze_and_plot.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from expirement.file_path import PRE_EXP_RESULTS_BASE, PRE_EXP_INSTANCES_BASE

df = pd.read_parquet(f"{PRE_EXP_RESULTS_BASE}/results.parquet")

# 1. 箱线图
plt.figure()
df.boxplot(column="makespan", by="method")
plt.title("Makespan Comparison")
plt.savefig(f"{PRE_EXP_RESULTS_BASE}/boxplot_methods.png")

# 2. σ-vs-improvement
pred = df[df.method == "predicted"].groupby("sigma").makespan.mean()
base = df[df.method == "baseline"].groupby("sigma").makespan.mean()

plt.figure()
plt.plot(pred.index, base.values - pred.values)
plt.xlabel("sigma")
plt.ylabel("Improvement (baseline - predicted)")
plt.savefig(f"{PRE_EXP_RESULTS_BASE}/sigma_curve.png")

# 3. 显著性检验
merged = df[df.method == "baseline"].merge(
    df[df.method == "predicted"], on=["instance_id", "seed", "sigma"],
    suffixes=("_base", "_pred")
)
stat, p = wilcoxon(merged.makespan_base, merged.makespan_pred)
print("Wilcoxon test p-value:", p)
