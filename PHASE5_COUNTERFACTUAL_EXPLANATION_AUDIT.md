# Phase 5B Counterfactual Scheduling Explanation Audit

审计日期：2026-08-14

## 1. Scope and Stop Boundary

Phase 5B 只回答受控模拟器中的对比问题：

```text
Why action A rather than legal alternative B,
under the same state and the same future exogenous events?
```

形式化对象：

```text
Y(a | S_t, U_t:T)
```

其中 `S_t` 是冻结 physical snapshot，`a` 是显式 scheduling
intervention，`U_t:T` 是所有 branch 共享的 `ExogenousTape`。

允许的表述：

```text
paired counterfactual intervention
contrastive scheduling explanation
mechanism trace
controlled exogenous replay
```

不允许的表述：

```text
ATE identification
observational causal inference
causal mediation effect
causal discovery
complete causal explanation
```

本阶段未实现或使用：

```text
MCTS
UCT
deeper tree search
learned search policy
RL
LLM-generated explanation
```

## 2. Explanation Contract

每个 actual branch 和 alternative branch 固定：

```text
same physical snapshot
same active runtime context
same ExogenousTape
same terminal evaluation semantics
```

只允许一次显式局部 intervention：

| Level | Actual | Legal alternative |
|---|---|---|
| solver | KEEP or selected SWITCH | admitted KEEP/SWITCH action |
| assignment | task assigned to actual AGV | same task reassigned to one idle healthy AGV |
| routing | active recipe route action | bounded explicit path for the same loaded task and AGV |

Assignment intervention 只改变：

```text
actual AGV assignment -> None
alternative AGV assignment -> target task
```

Route intervention只覆盖目标 AGV 的 `agent_actions` entry。Formal route
case 必须位于 pickup 之后：

```text
task.is_loaded == true
```

因此 intervention 期间 `current_goal` 始终是 destination，不跨越
source-to-destination 的运输语义边界。

## 3. Outcome Fidelity

调度目标为 makespan，越小越好：

```text
actual_advantage =
best_alternative_outcome - actual_outcome

decision_regret =
max(0, actual_outcome - best_alternative_outcome)
```

解释器不假设 actual action 正确。若合法 alternative 更优，必须报告正
regret，不得把 actual action 自动合理化。

Terminal telemetry 缺失、非有限或 `<= 0` 时，统一使用 physical
timeline。所有 10 个 formal cases 都有正的 terminal makespan。

## 4. Protocol Identity

Phase 5B fingerprint：

```text
879cad0ad3f9b9c78f88958d2320aaf435fbf10096a89fd8e760ad831886a93d
```

Explanation dataset semantic hash：

```text
916876f9e432075da9031b04f1c6f566c3d062151b4fe82116f7d7453bd8ac07
```

依赖的 Phase 5A fingerprint：

```text
d7b1c2c8acaf668fc4b6fc42dc94993b1da2a42ce6bce8dfe66667a0489ca2b3
```

Formal artifacts：

| Artifact | SHA256 |
|---|---|
| `phase5b_protocol.json` | `d324e008a6d027878e239b40b9d9600e1e067a82bb0fdeef2536c4fd9c52bdae` |
| `phase5b_report.json` | `11104b4be1952264923e233bc8223642b7696472106b1a75580002e1d4fe66db` |
| `explanation_dataset.json` | `1a72079ae3fc97617956192ce7a807a439b9604105f5b3ea63e0628a2fc1b08a` |

Raw file SHA 包含 wall-clock telemetry；semantic dataset hash 明确排除
`runtime_ms`、`wall_clock_ms` 和所有 `*_runtime_ms`。

## 5. Case Coverage

Formal dataset：

```text
records: 10
solver explanations: 4
assignment explanations: 2
routing explanations: 4
non-failure cases: 7
AGV failure or future-failure cases: 3
terminal comparisons: 10 / 10
```

另引用一条已冻结的 active-machine-failure solver-level safety evidence：

```text
source:
experiment/skycausal/results/phase4e_trigger_20260813/
  safety_machine_failure.json

source SHA256:
8e22c20b7cf1e768b28995ebcd7b7db7392859176364f30c602c7b1a1a6de35a

selected action:
SWITCH:recipe.online_nearest_resastar:24bf3caa04a8

terminal makespan:
137
```

该 supplemental record 不声称提供 assignment-level 或 routing-level
解释。

## 6. Terminal Results

| Case | Level | Actual | Best legal alternative | Advantage | Regret |
|---|---|---:|---:|---:|---:|
| solver-small-normal | solver | 78 | 78 | 0 | 0 |
| solver-medium-queue | solver | 64 | 116 | +52 | 0 |
| solver-large-congestion | solver | 117 | 143 | +26 | 0 |
| solver-large-agv-failure | solver | 97 | 131 | +34 | 0 |
| assignment-small-normal | assignment | 89 | 121 | +32 | 0 |
| assignment-small-future-failure | assignment | 89 | 121 | +32 | 0 |
| routing-small-normal | routing | 89 | 89 | 0 | 0 |
| routing-medium-balanced | routing | 64 | 64 | 0 | 0 |
| routing-large-congestion | routing | 117 | 98 | -19 | 19 |
| routing-large-agv-failure | routing | 97 | 97 | 0 | 0 |

Mean decision regret 为 `1.9`，来源仅为
`routing-large-congestion` 的 19-step regret。

## 7. Required Questions

### Q1. Why KEEP or SWITCH?

答案取决于冻结 state，而不是 solver 的全局排名。

```text
small normal:
  selected SWITCH to Hungarian + Reservation A*
  nearest competing SWITCH also terminates at 78
  explanation is a tie, not a superiority claim

medium queue:
  KEEP = 64
  best SWITCH = 116
  KEEP advantage = 52

large congestion:
  KEEP = 117
  best SWITCH = 143
  KEEP advantage = 26

large AGV failure:
  KEEP = 97
  best SWITCH = 131
  KEEP advantage = 34
```

在 medium/large cases 中，SWITCH branch 后续出现更高 remaining work、
transfer latency、replan/fallback 或 starvation evidence；但这些是 paired
mechanism traces，不是 observational mediation estimate。

### Q2. Why this AGV assignment?

两个 small cases 都比较：

```text
actual:
task 0 -> AGV 0

alternative:
task 0 -> idle healthy AGV 1
```

结果：

```text
actual makespan = 89
alternative makespan = 121
actual advantage = 32
first trajectory divergence = relative step 1
```

峰值 paired differences 包括：

```text
remaining work delta = +20
critical machine load delta = -12
transfer p95 delta = -11
alternative AGV wait ratio increase = 0.45
alternative fallback rate increase = 0.7
```

这些值说明 assignment intervention 改变了后续 transport timing、machine
starvation 和 solver fallback path。

### Q3. Why this route?

四个 routing cases 都在 loaded-task destination phase 比较 actual policy
与最多 3 条 bounded legal simple paths。

```text
small normal: tie at 89
medium balanced: tie at 64
large AGV failure: tie at 97
large congestion: actual 117, best alternative 98
```

因此 large-congestion case 的正确解释是：

> 实际 route 不是最优；AGV 0 对 task 2 的一条合法 alternative route
> 将 makespan 降低 19。

该 case 首步即分叉。相对 actual，best route 的 peak evidence 包括：

```text
transfer p95: 42 -> 17
AGV wait ratio: 0.55 -> 0.15
maximum edge share: 0.222 -> 0.071
edge HHI: 0.136 -> 0.048
fallback rate: 0.4 -> 0
```

### Q4. Which downstream variables changed?

Formal traces覆盖 17 个 deterministic metrics：

```text
production:
  completed operations per step
  critical machine load
  machine blocked ratio
  machine queue CV
  machine starvation ratio
  remaining work

transport:
  AGV wait ratio
  p95 transfer latency
  recent completion rate
  transfer backlog growth

traffic:
  edge HHI
  maximum edge share

solver:
  fallback rate
  planning failure count
  replan rate

progress:
  operation progress drop
  transport progress drop
```

总计：

```text
mechanism traces: 170
nonzero traces: 89
temporal paired checkpoints: 75
cases with explicit first trajectory divergence: 7 / 10
```

每个 metric 同时记录 first change 和 earliest maximum-absolute-difference
checkpoint。不会因两个 branch 最终都完成而只报告 terminal zero delta。

### Q5. How much does the nearest legal alternative change outcome?

在当前 bounded legal alternative set 中：

```text
solver: 0, +52, +26, +34 actual advantage
assignment: +32, +32 actual advantage
routing: 0, 0, -19, 0 actual advantage
```

“Nearest legal”只指显式枚举且通过 legality gate 的局部 alternative：

```text
solver: admitted KEEP/SWITCH action
assignment: one-task reassignment to idle healthy AGV
routing: same loaded task and AGV, bounded simple path
```

它不表示已穷举所有可能 schedule，也不支持全局最优声明。

## 8. Mechanism and Temporal Evidence

`first_divergence_step` 比较 executed positions、tasks、events、actions 和
semantic snapshot progression。`comparison_step` 则在共同 checkpoint
上选择最早出现的最大绝对 paired difference。

代表性 evidence：

```text
solver-medium-queue:
  replan rate delta +0.7 at step 10
  remaining work delta +4 at step 30
  transfer p95 delta +2 at step 40

solver-large-congestion:
  transfer p95 delta +35
  remaining work delta +17
  fallback rate delta +1

solver-large-agv-failure:
  remaining work delta +19
  transfer p95 delta +14

routing-large-congestion:
  transfer p95 delta -25
  AGV wait ratio delta -0.4
  edge HHI delta -0.087
```

## 9. Isolation and Legality

Formal evidence：

```text
branch rollouts: 36
simulated physical steps: 3236
mean alternatives per case: 2.6
all roots unchanged: true
same ExogenousTape in every case: true
```

Executor 每次：

```text
clones immutable root snapshot
restores independent RecipeRuntime
applies Tape once at root offset zero
validates intervention before execution
continues the same branch-local runtime
preserves process RNG
```

Assignment gate 验证 alternative AGV：

```text
healthy
idle
currently unassigned
different from actual AGV
```

Route gate 验证：

```text
active task and AGV match
path starts at current position
path ends at stable current goal
all cells are free
all consecutive cells are adjacent
executed AGV does not leave explicit path
```

## 10. Determinism

完整 formal benchmark 在三个独立运行中得到同一 semantic dataset hash：

```text
canonical:
916876f9e432075da9031b04f1c6f566c3d062151b4fe82116f7d7453bd8ac07

PYTHONHASHSEED=11:
916876f9e432075da9031b04f1c6f566c3d062151b4fe82116f7d7453bd8ac07

PYTHONHASHSEED=29:
916876f9e432075da9031b04f1c6f566c3d062151b4fe82116f7d7453bd8ac07
```

递归剔除 wall-clock telemetry 后，三份完整 JSON 的 SHA256 均为：

```text
fe407ce97f925a1de5fbf1e71112b9f218d49c1f5a1358dbbea45584550af916
```

Candidate alternatives 在 explainer 内按 ID canonical sort。专项测试把
solver alternatives 反序输入后验证：

```text
first.digest == reversed_order.digest
```

Assignment、routing replay、dataset round trip、root immutability 和 loaded
route phase boundary 也有独立测试。

## 11. Explanation Artifacts

每个 case 输出：

```text
cases/<case-id>.json
reports/<case-id>.md
```

Markdown 由固定 renderer 从结构化 result 生成，包含：

```text
Decision Context
Actual Action
Counterfactual Outcomes
First Divergence
Mechanism Trace
Evidence Provenance
Causal Scope Disclaimer
```

没有调用自然语言模型。Structured dataset round trip 会重新计算并验证
dataset hash。

## 12. Compute Accounting

Formal report：

```text
rollout count: 36
simulated physical steps: 3236
measured explanation runtime: 49.723 s
mean alternatives per case: 2.6
```

Runtime 是 telemetry，不进入 semantic identity。Deterministic work counts
保留在 provenance：

```text
rollout_count
transition_count
simulated_physical_steps
fallback_count
```

## 13. Regression Evidence

最终代码上的结果：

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

最终 self-contained image：

```text
image: skyengine-online:phase5-research
digest/id:
sha256:fa5f5b25ce6083ae991bf51c60273662a33985c815a6d14125a95c210aea6469
architecture: linux/arm64
```

Container tests 未挂载 host source。

## 14. Limits and Verdict

Remaining limits：

1. 只有 10 个 formal explanation cases，不能支持 population-level
   generalization。
2. Route alternatives 是 bounded deterministic simple paths，不是所有可行
   route 的穷举。
3. Assignment cases 当前只覆盖 small workload 的一个 target task。
4. Machine-failure evidence 只补充 solver-level safety explanation。
5. Mechanism trace 是 paired simulator evidence，不是 mediation
   decomposition。

Phase 5B 完成并冻结：

```text
[x] solver-level KEEP/SWITCH explanation
[x] assignment-level explicit intervention
[x] routing-level explicit intervention
[x] terminal outcome fidelity and regret
[x] first divergence and temporal mechanism traces
[x] deterministic JSON and Markdown
[x] cross-process/hash-seed replay
[x] root immutability and intervention isolation
[x] Host and container regression
[x] no LLM explanation
[x] no MCTS/UCT/deeper search
```

按 Phase 5 规范在此停止。Phase 5C / MCTS 未开始。
