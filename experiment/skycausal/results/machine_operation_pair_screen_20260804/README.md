# 机器故障工序-机器组合选择筛查结果

日期：2026-08-04

状态：`COVERAGE_GATE_PASSED`

## 对比动作

```text
physical_cost_single_operation_reassignment
  固定 planned start 最早工序，再按 v3 选机器

physical_cost_operation_machine_reassignment
  在全部 eligible operation-machine pairs 中最大化 v3 advantage
```

两个动作均只改派一个工序。

## 证据

实验 commit：

```text
80d1a9731bffa9ce23a8acb9e1dbe5dafa66fbf0
dirty=false
```

矩阵：

- `mfjs01/mk01/mfjs02/k2`；
- maze/random；
- seeds 0-4；
- low/medium/high；
- 40 independent clusters；
- 120 severity units。

## Gate

| 检查 | 结果 |
|---|---:|
| branch-point cases | 40/40 |
| paired eligibility units | 120/120 |
| runner errors | 0 |
| missing/ineligible pairs | 0 |
| multi-operation clusters | 17/40 |
| operation-disagreement clusters | 15/40 |
| disagreement instances | 2 |
| disagreement topologies | 2 |

预注册门槛：

```text
multi-operation clusters >= 15
operation-disagreement clusters >= 10
instances >= 2
topologies >= 2
```

全部通过。

## 分组

| Instance | Multi-operation | Operation disagreement |
|---|---:|---:|
| `mfjs01` | 0 | 0 |
| `mfjs02` | 1 | 0 |
| `mk01` | 9 | 8 |
| `k2` | 7 | 7 |

| Topology | Multi-operation | Operation disagreement |
|---|---:|---:|
| maze | 8 | 7 |
| random | 9 | 8 |

三个 severity 下共有 42 个 disagreement rows，对应 15 个 independent
clusters。平均 predicted pair gain 为 `33.21`；这只是在线估计，不是 terminal
makespan 结果。

## 决策

Coverage Gate 通过，进入冻结的 terminal 对比：

```text
wait_for_repair
physical_cost_single_operation_reassignment
physical_cost_operation_machine_reassignment
```

主 Value Gate 只看 operation-disagreement cohort。

## 哈希

```text
raw.json:
527b420bc84fc75d5994fa88f613fdaa89baccd7e04f4c913a94f6b2ff34a5b8

raw.json.gz:
2babb475f7e3b2b736983c3fb3b09c04db47d1d4e5bfb4a5b1b1b82ea5660b16

raw_manifest.json:
ba7f9254c060709aa46e51270433c880be28277b7356297e4e29858ac66ff48b

analysis.json:
788330db904518e0153157af0caf5e10a25423853e401e09274fc3c3b806eeff
```
