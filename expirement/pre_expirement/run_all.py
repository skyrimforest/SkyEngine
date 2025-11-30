'''
@Project ：SkyEngine 
@File    ：run_all.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 20:26
'''
# run_all.py
import subprocess

METHODS = ["baseline", "predicted", "oracle"]
SIGMAS = [0, 5, 10, 20, 30]
SEEDS = range(1, 11)
INSTANCES = range(1, 6)

def run():
    for inst in INSTANCES:
        for sigma in SIGMAS:
            for method in METHODS:
                for seed in SEEDS:
                    print(f"[RUN] inst={inst} method={method} sigma={sigma} seed={seed}")

                    cmd = [
                        "python",
                        "run_experiment.py",
                        "--id", str(inst),
                        "--method", method,
                        "--sigma", str(sigma),
                        "--seed", str(seed),
                    ]

                    subprocess.run(cmd)

if __name__ == "__main__":
    run()

