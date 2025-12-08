'''
@Project ：SkyEngine 
@File    ：run_experiment.py.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
import json
import numpy as np
import argparse
import os
import pandas as pd
from solver_ortools import build_and_solve
import tempfile
from experiment.file_path import PRE_EXP_RESULTS_BASE, PRE_EXP_INSTANCES_BASE

RESULT_DIR = PRE_EXP_RESULTS_BASE
RESULT_PATH = f"{PRE_EXP_RESULTS_BASE}/results.parquet"


def load_instance(id):
    with open(f"{PRE_EXP_INSTANCES_BASE}/inst_{id:03d}.json") as f:
        return json.load(f)


def create_predicted_transport(instance, method, sigma):
    true = instance["true_transport"]

    pred = {}
    for k, v in true.items():
        j, i = map(int, k.split("-"))
        if method == "oracle":
            pred[(j, i)] = v
        elif method == "baseline":
            pred[(j, i)] = 60  # 固定常数
        elif method == "predicted":
            pred[(j, i)] = max(0, int(np.random.normal(v, sigma)))
    return pred


def run_once(instance_id, seed, method, sigma):
    np.random.seed(seed)

    inst = load_instance(instance_id)
    predicted = create_predicted_transport(inst, method, sigma)

    res = build_and_solve(inst, predicted)

    row = {
        "instance_id": instance_id,
        "seed": seed,
        "method": method,
        "sigma": sigma,
        "makespan": res.get("makespan", None),
        "runtime": res.get("runtime", None),
        "status": int(res.get("status", 0)),
    }
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id",default=1, type=int)
    parser.add_argument("--seed", default=42,type=int)
    parser.add_argument("--method", type=str, default="predicted")
    parser.add_argument("--sigma", type=float, default=10)
    args = parser.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)

    row = run_once(args.id, args.seed, args.method, args.sigma)
    df = pd.DataFrame([row])

    # --- 安全追加写入 parquet（兼容所有 pandas/pyarrow 版本） ---
    # 写到临时文件然后原子替换（降低并发写入引发的损坏风险）
    if not os.path.exists(RESULT_PATH):
        # 直接写入
        df.to_parquet(RESULT_PATH, index=False)
        print("Created new results parquet:", RESULT_PATH)
    else:
        # 读取旧的，合并后写入临时文件，再替换
        try:
            old = pd.read_parquet(RESULT_PATH)
        except Exception as e:
            print("Warning: failed to read existing parquet, will overwrite. err:", e)
            old = pd.DataFrame()

        merged = pd.concat([old, df], ignore_index=True)

        # 写到临时文件，再原子替换
        dir_for_tmp = os.path.dirname(RESULT_PATH)
        fd, tmp_path = tempfile.mkstemp(suffix=".parquet", dir=dir_for_tmp)
        os.close(fd)
        try:
            merged.to_parquet(tmp_path, index=False)
            # 替换原文件（Windows 上用 os.replace 保证原子性）
            os.replace(tmp_path, RESULT_PATH)
            print("Appended result to:", RESULT_PATH)
        except Exception as e:
            print("Failed to write merged parquet:", e)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    print("Saved result:", row)


# 当前的运行结果如下：
# Saved result: {'instance_id': 1, 'seed': 42, 'method': 'oracle', 'sigma': 10, 'makespan': 3773, 'runtime': 0.0386659, 'status': 4}ORACLE
# Saved result: {'instance_id': 1, 'seed': 42, 'method': 'baseline', 'sigma': 10, 'makespan': 1135, 'runtime': 0.5147922, 'status': 4}BASELINE
# Saved result: {'instance_id': 1, 'seed': 42, 'method': 'predicted', 'sigma': 10, 'makespan': 3751, 'runtime': 0.033475500000000005, 'status': 4}PREDICTED
#
# 这里实际上有一个问题，就是我理解上BASELINE的运行结束后，应该会按照BASELINE的调度进行时间的收集。我的考虑是，考虑进路径本身后进行规划的makespan，应该会优于先规划，再运行的makespan，你感觉当前使用什么机制，可以帮我BASELINE添加路径规划相关的时间计算？
# 重要的地方就在于，BASELINE只考虑了一个固定的偏移值，没有考虑调度之后实际的makespan开销，也就是其当前求的makespan是不对的。
# todo 后续再处理吧。

