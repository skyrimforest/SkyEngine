# Phase 5A Trigger Generalization Audit

审计日期：2026-08-14

## 1. Scope and Freeze

Phase 5A 只研究：

```text
When is counterfactual search worth invoking?
```

冻结内容：

```text
RuleTrigger-v1:
  opportunity threshold = 0.4
  release threshold = 0.24
  cooldown = 20

monitor window = 10
decision interval = 10
oracle gain delta = 2
candidate recipes = 4 local deterministic recipes
```

未实现或使用：

```text
MCTS
UCT
deeper search
learned trigger
RL
external CP-SAT optimization labels
```

## 2. Benchmark Identity

三组独立 workload family：

| Workload | Scale | Jobs | Machines | AGVs | Split |
|---|---|---:|---:|---:|---|
| small sparse | small | 1 | 2 | 2 | calibration |
| medium balanced | medium | 3 | 2 | 2 | validation |
| corridor pilot | large pilot | 6 | 2 | 4 | test |

每组 workload 使用：

```text
no_failure
single_agv_early
```

故障 Tape 占一半，未主导 benchmark。每条记录同时绑定：

```text
workload hash
snapshot hash
runtime hash
Tape hash
feature hash
recipe hash
```

Formal fingerprint：

```text
d7b1c2c8acaf668fc4b6fc42dc94993b1da2a42ce6bce8dfe66667a0489ca2b3
```

Dataset hash：

```text
2a337062225d0c9fb912a8b2dcdbb3a4fd660c386da24c36b492264916bd0b2c
```

## 3. Oracle-Label Dataset

```text
records: 44
oracle gain >= 2: 13
oracle gain < 2: 31
```

RuleTrigger-v1 在固定 Never trajectory 上：

```text
recall: 1.000
precision: 0.325
triggered: 40 / 44
avoided-search ratio: 0.091
missed oracle gain: 0
```

这说明当前 detector 很少错过固定轨迹正例，但过度触发明显。

Hard cases：

```text
hard positives: 13 search-worthy states
fixed-trajectory false negatives: 0
hard negatives: 27 high-score states with gain < 2
```

Hard positive artifact 按以下顺序选择：

```text
false-negative first
then distance to frozen threshold
then oracle gain
```

`false_negative_count=0` 与“存在 13 个 hard-positive cases”不冲突：
前者是分类错误数，后者是需要解释和泛化验证的真实正例集合。

## 4. Frequency Sweep

六个 paired workload/Tape episodes：

| Method | Search calls | Rollouts | Mean makespan | Mean regret to Always |
|---|---:|---:|---:|---:|
| Never | 0 | 0 | 87.333 | 11.667 |
| Periodic-40 | 10 | 40 | 87.167 | 11.500 |
| Periodic-30 | 18 | 72 | 78.167 | 2.500 |
| Periodic-20 | 24 | 96 | 77.833 | 2.167 |
| RuleTrigger-v1 | 26 | 104 | 77.667 | 2.000 |
| Periodic-10 | 51 | 204 | 75.667 | 0.000 |
| Always | 51 | 204 | 75.667 | 0.000 |

RuleTrigger 相比 Always：

```text
calls saved: 25 / 51 = 49.0%
rollouts saved: 100 / 204 = 49.0%
mean makespan loss: 2.0
maximum paired loss: 10
zero-regret pairs: 4 / 6
```

Phase 4E 的 zero-regret 结论没有跨 workload 泛化。

## 5. Compute-Matched Periodic

最接近 RuleTrigger `26` calls 的固定频率策略为：

```text
Periodic-20: 24 calls
```

配对结果：

```text
RuleTrigger better: 1 / 6
tie: 5 / 6
Periodic better: 0 / 6

mean Trigger - Periodic makespan:
-0.167
```

唯一非平局：

```text
medium balanced / no failure:
RuleTrigger = 63
Periodic-20 = 64
```

但 RuleTrigger 总计多执行 2 次搜索。六个 pilot pair 不足以支持统计或普遍性结论。

正式回答：

> RuleTrigger-v1 未被证明优于 compute-matched Periodic Search。

## 6. Online Generalization Failure Cases

Large corridor pilot：

```text
no failure:
  Always = 82
  RuleTrigger = 92
  regret = 10

early AGV failure:
  Always = 86
  RuleTrigger = 88
  regret = 2
```

这两个案例证明：

```text
fixed-trajectory detector recall = 1
```

不等价于：

```text
closed-loop online policy has zero regret
```

原因是搜索与切换会改变后续 state visitation，cooldown/hysteresis 也会改变
实际 invocation timing。

## 7. Same-State Paired Route Experiment

固定：

```text
same physical snapshot
same tasks
same cold initialization boundary
same ExogenousTape
same FJSP solver
same assigner
```

只改变：

```text
Reservation A*
vs
Liveness Guard
```

比较基于 executed trajectory，不使用 planned path。

| Workload | Edge L1 | Jensen-Shannon | HHI delta: Liveness - Reservation |
|---|---:|---:|---:|
| small sparse | 1.000 | 0.347 | +0.3333 |
| medium balanced | 1.222 | 0.416 | +0.00327 |
| corridor pilot | 1.484 | 0.468 | +0.01205 |

每个 workload 的 no-failure 与 failure Tape：

```text
edge distance identical
HHI delta direction identical
```

允许的结论：

> 在这三个冻结状态族和 H_route=20 下，Reservation A* 与 Liveness
> 产生稳定不同的 executed route-use pattern；Liveness 的 edge HHI 更高。

不允许的结论：

> Liveness 永远更集中，或某个 solver 永远偏好固定通道。

Terminal winner 具有状态依赖：

```text
small: Reservation A* wins
medium: Liveness wins
large corridor: Reservation A* wins
```

因此更集中的 route use 不可直接解释为更差 makespan。

## 8. Terminal Makespan Boundary Fix

首轮正式 sweep 发现晚期 cold SWITCH 分支可能报告：

```text
job_done = true
completed_makespan telemetry = 0
physical timeline = 79
```

旧逻辑错误地把 `0` 当成真实 objective，导致 oracle gain 虚高。

修复：

```text
terminal state
and completed_makespan missing / non-finite / <= 0
→ use physical env_timeline
```

统一应用于：

```text
CounterfactualRolloutEvaluator
TransitionEngine
PairedBranchExecutor
```

修复后：

```text
Periodic-30 = 79
Periodic-40 = 89
```

不再出现 0 makespan。旧中间 artifact 已隔离到：

```text
phase5a_trigger_20260814_pre_terminal_makespan_fix
```

## 9. Determinism and Safety

Formal evidence：

```text
policy artifacts: 42
same-state route artifacts: 6
all roots unchanged: true
external solver used: false
MCTS used: false
terminal episodes: 42 / 42
```

Candidate branches继续满足：

```text
independent environment clone
independent runtime
shared ExogenousTape
canonical candidate ordering
process RNG preservation
```

Fresh workload identity 还显式固定：

```text
Python random seed = 42
NumPy global seed = 42
ExceptionInjector exogenous seed = 42
```

该边界是必要条件：`ExceptionInjector(random_seed=None)` 会从 OS entropy
初始化，即使 formal Tape 没有随机事件，其 RNG state 仍会进入 physical
snapshot identity。修复后，独立进程：

```text
PYTHONHASHSEED=11
PYTHONHASHSEED=29
```

生成相同的 large-routing env hash：

```text
ba411660d9b7488610477c245526b6bc300f7a1f88712ed3393f608465a6487f
```

以及相同 search-state hash：

```text
6ab4fe2cd44faa2dae837952a827e989e8a707feeb40086d7770d41d397b09f6
```

旧的、未显式固定该 RNG 边界的正式结果已隔离到：

```text
phase5a_trigger_20260814_pre_explicit_rng_seed
```

最终 artifact：

| Artifact | SHA256 |
|---|---|
| `phase5a_protocol.json` | `73bb0f4e40a111b9f2e67940d8865198ca367e3ad2fcd2c35e0b413b156341f3` |
| `phase5a_report.json` | `71f5e3ca7c3ea00ef406abae405369501620e2f27eadfda5d99a610e7a40cddb` |
| `phase5a_analysis.json` | `26e90604a2d8c6bdabe970b3b6bafcce7490ab918edd2360b2a0a554b5d06ccf` |
| `trigger_dataset.json` | `107e9b4a22f490e17efbb04afcd7eea2f4a4b99f211b19ec21869e01c9f5f7e4` |

正式重跑 wall-clock 为 `769.50 s`。Runtime telemetry 不参与 semantic
dataset identity。

## 10. Regression Evidence

最终代码上的验证：

```text
Phase 5 focused:
15 passed in 35.28s

SkyCausal full suite:
475 passed, 3 skipped in 101.34s

Live dynamic FJSP against frozen CP-SAT image:
3 passed in 7.80s

Execution kernel and config:
30 passed in 6.76s

Host Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77

Container snapshot plus Phase 5 focused:
18 passed in 31.91s

Container Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

Container 未挂载 host source。最终镜像：

```text
image: skyengine-online:phase5-research
digest/id:
sha256:fa5f5b25ce6083ae991bf51c60273662a33985c815a6d14125a95c210aea6469
architecture: linux/arm64
```

## 11. Phase 5A Verdict

Phase 5A 完成并冻结。

结论：

```text
1. RuleTrigger-v1 可节省约一半 Always Search 计算量。
2. 跨 workload 后不再保持 zero regret。
3. 当前主要问题是 precision 和 closed-loop timing，不是固定轨迹 recall。
4. RuleTrigger-v1 没有被证明优于 compute-matched Periodic-20。
5. Same-state executed-route preference 在三个状态族、两条 Tape 上稳定可见。
```

后续 Phase 5B 可以使用这些 paired route artifacts 作为 mechanism
explanation 证据，但不得继续调 trigger，也不得进入 MCTS。
