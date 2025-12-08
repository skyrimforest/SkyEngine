'''
@Project ：SkyEngine 
@File    ：gen_instances.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
import json
import os
import random
import numpy as np
from experiment.file_path import PRE_EXP_INSTANCES_BASE, PRE_EXP_RESULTS_BASE

SAVE_DIR = PRE_EXP_INSTANCES_BASE
os.makedirs(SAVE_DIR, exist_ok=True)


def gen_instance(instance_id, num_jobs=20, num_machines=5, ops_per_job=(6, 10)):
    """
    生成一个调度实例：
      - job 数量
      - 每个 job 的操作数量
      - 每个操作的处理时间
      - 真实运输时间 true_time(j,i→i+1)
    """
    inst = {
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "jobs": [],
        "true_transport": {},
    }

    for j in range(num_jobs):
        ops_n = random.randint(*ops_per_job)
        job = []
        for i in range(ops_n):
            job.append({
                "op_id": i,
                "machine": np.random.randint(0, num_machines),
                "proc_time": int(np.random.uniform(10, 50)),
            })
        inst["jobs"].append(job)

        # transport times (true)
        for i in range(ops_n - 1):
            inst["true_transport"][f"{j}-{i}"] = int(np.random.uniform(100, 500))

    # save
    save_path = os.path.join(SAVE_DIR, f"inst_{instance_id:03d}.json")
    with open(save_path, "w") as f:
        json.dump(inst, f, indent=2)
    print("Saved:", save_path)


if __name__ == "__main__":
    for i in range(1, 6):
        gen_instance(i)
