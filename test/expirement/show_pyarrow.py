#!/usr/bin/env python3
# parquet_arrow_benchmark.py
# 用法: python parquet_arrow_benchmark.py
# 修改 target_size_bytes 为 1*1024**3 即可生成 1GB 的示例文件（注意花费时间与磁盘空间）

import os
import time
import math
import string
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import pyarrow.parquet as pq
except Exception as e:
    raise RuntimeError(
        "pyarrow 未安装。请使用 `conda install -c conda-forge pyarrow` 或 `pip install pyarrow`"
    ) from e

# =========== 参数 ===========
target_size_bytes = 1 * 1024**3  # 1 GB；调试时可设为 200*1024**2（200MB）
sample_rows = 50000  # 用来估算和扩展的样本行数
sample_str_len = 64  # 字符串列长度（影响文件体积）
out_path = Path("parquet_demo.parquet")
n_runs = 3  # 每种方法重复次数
# ============================


def random_strings(n, length):
    rng = np.random.default_rng(42)
    choices = np.array(list(string.ascii_letters))
    idx = rng.integers(0, len(choices), size=(n, length))
    rows = ["".join(choices[row]) for row in idx]
    return rows


def make_sample(n_rows):
    df = pd.DataFrame(
        {
            "i64": np.arange(n_rows, dtype=np.int64),
            "f64": np.random.RandomState(0).randn(n_rows),
            "category": pd.Categorical(
                np.random.choice(["A", "B", "C", "D", "E"], size=n_rows)
            ),
            "text": random_strings(n_rows, sample_str_len),
            "ts": pd.date_range("2020-01-01", periods=n_rows, freq="s"),
        }
    )
    return df


# 1) 生成 sample 并写 parquet 来估算单份大小
print("生成样本 DataFrame（行数={}）用于估算文件体积...".format(sample_rows))
sample_df = make_sample(sample_rows)
sample_parquet = Path("sample.parquet")
sample_df.to_parquet(
    sample_parquet, engine="pyarrow", index=False, compression="snappy"
)
sample_size = sample_parquet.stat().st_size
print(f"样本 parquet 大小: {sample_size/1024/1024:.2f} MB")

multiplier = max(1, math.ceil(target_size_bytes / sample_size))
cap_multiplier = 300
if multiplier > cap_multiplier:
    print(
        f"估算得到 multiplier={multiplier}，过大，限制为 {cap_multiplier}，结果文件可能小于目标。"
    )
    multiplier = cap_multiplier

print(
    f"用 multiplier={multiplier} 构造最终数据（预计行数={sample_rows*multiplier}）..."
)

# 2) 构造最终 DataFrame（通过重复 sample）
final_df = pd.concat([sample_df] * multiplier, ignore_index=True)
print("最终 DataFrame 行数:", len(final_df))

# 3) 写入目标 parquet（使用 pyarrow + snappy 压缩）
print("写 Parquet 到：", out_path)
final_df.to_parquet(out_path, engine="pyarrow", index=False, compression="snappy")
file_size = out_path.stat().st_size
print(f"最终 parquet 文件大小: {file_size/1024/1024:.2f} MB")


# 4) 定义 benchmark 方法
def bench_pandas_read(path, n_runs=3):
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        df = pd.read_parquet(path, engine="pyarrow")
        t1 = time.perf_counter()
        times.append(t1 - t0)
        # 防止延迟加载或惰性评估
        _ = df.memory_usage(deep=True).sum()
    return times


def bench_arrow_read_then_to_pandas(path, n_runs=3):
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        table = pq.read_table(path)
        df = table.to_pandas()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        _ = df.memory_usage(deep=True).sum()
    return times


# 5) 预热以触发 OS 缓存
print("预热一次 pandas.read_parquet（有助于让 OS 缓存文件）...")
_ = pd.read_parquet(out_path, engine="pyarrow")

# 6) 运行 benchmark
print(f"开始 benchmark：每种方法运行 {n_runs} 次（注意：磁盘/OS 缓存会影响结果）")
p_times = bench_pandas_read(out_path, n_runs=n_runs)
a_times = bench_arrow_read_then_to_pandas(out_path, n_runs=n_runs)


def stats(arr):
    import numpy as _np

    return {
        "mean": _np.mean(arr),
        "std": _np.std(arr),
        "min": _np.min(arr),
        "max": _np.max(arr),
    }


print("\nPandas.read_parquet times (s):", p_times, stats(p_times))
print("pyarrow.read_table -> to_pandas times (s):", a_times, stats(a_times))

# 保存一个小样本用于查看
final_df.head(5).to_csv("parquet_demo_head.csv", index=False)
print("\n样本 head 已保存为 parquet_demo_head.csv")
print("实验结束。")
