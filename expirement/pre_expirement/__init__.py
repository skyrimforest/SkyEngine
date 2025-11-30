'''
@Project ：SkyEngine 
@File    ：__init__.py.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
# experiments/
# │
# ├── data/
# │   ├── instances/           # 自动生成或存放真实调度案例
# │   │     ├── inst_001.json
# │   │     ├── inst_002.json
# │   │     └── ...
# │   ├── results/             # 运行后保存的 parquet 结果
# │   │     ├── results.parquet
# │   │     └── ...
# │   └── logs/                # 运行过程 log
# │
# ├── gen_instances.py         # 生成实验用 job/machine/transport 数据
# ├── solver_ortools.py        # OR-Tools 调度模型（兼容 Baseline / Predicted / Oracle）
# ├── run_experiment.py        # 单次运行：接受 instance + seed + method
# ├── batch_run.sh             # 批量运行脚本（Linux/Mac）
# │
# ├── collect_results.py       # 多文件合并 / 清洗 / 生成结果集
# ├── analyze_and_plot.py      # 分析+画图：箱线图 / 预测噪声曲线 / 显著性检验
# │
# └── README.md
