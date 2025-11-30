'''
@Project ：SkyEngine 
@File    ：collect_results.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
import pandas as pd
from expirement.file_path import PRE_EXP_RESULTS_BASE, PRE_EXP_INSTANCES_BASE

df = pd.read_parquet(f"{PRE_EXP_RESULTS_BASE}/results.parquet")
df.to_csv(f"{PRE_EXP_RESULTS_BASE}/results_final.csv", index=False)

print("Result summary:")
print(df.groupby(["method","sigma"]).makespan.describe())
