# Phase 4 Sequential Counterfactual Solver Orchestration Audit

审计日期：2026-08-13

基线：

```text
branch: trae/skycausal-research
HEAD: 7ee6c46ccfa5985c21e26e4f8b7cfabafe23d32b
workspace: Phase 2/3/4 research changes are uncommitted
implemented scope: Phase 4A through Phase 4D
decision interval H*: 50 physical steps
search depth: 2
```

本阶段完成：

```text
stateful sequential intervention semantics
+
dynamic action-space coverage
+
multi-context horizon calibration
+
exhaustive Depth-2 counterfactual search
```

本阶段明确没有实现：

```text
MCTS / UCT
RL
learned value or policy
neural candidate pruning
solver synthesis
LLM planning
asynchronous production deployment
```

`experiment/skycausal/sequential/mcts.py` 不存在。

## 1. Gate Verdict

| Gate | Verdict | Primary evidence |
|---|---|---|
| Phase 4A sequential semantics | PASS | KEEP continuity, cold SWITCH equivalence, full search-state hash |
| Phase 4B dynamic coverage | PASS with explicit root boundary | live dynamic FJSP, machine failure/recovery, fail-closed unsafe roots |
| Phase 4C horizon calibration | PASS | 20 snapshots, 100 Tapes, 3850 records, frozen `H*=50` |
| Phase 4D Exact Depth-2 | PASS | 14 pairs, 974 exhaustive paths, stable cross-process replay |
| Phase 4E MCTS | NOT STARTED | stopped after 4A through 4D audit as required |

Phase 4E 的技术前置条件已形成，但本轮不把该结论解释为开始实现
MCTS 的授权。

## 2. Architecture

核心状态：

```text
S_t = (X_t, Z_t, R_t, tau_t)

X_t:
physical environment snapshot

Z_t:
FJSP + Assigner + MAPF private runtime snapshot

R_t:
active SolverRecipe

tau_t:
ExogenousTape offset
```

新增模块：

```text
experiment/skycausal/sequential/search_state.py
experiment/skycausal/sequential/orchestration_action.py
experiment/skycausal/sequential/transition.py
experiment/skycausal/sequential/sequential_admission.py
experiment/skycausal/sequential/dynamic_fjsp.py
experiment/skycausal/sequential/calibration_dataset.py
experiment/skycausal/sequential/horizon_calibration.py
experiment/skycausal/sequential/exact_depth2.py
```

正式实验入口：

```text
experiment/skycausal/run_phase4_calibration.py
experiment/skycausal/run_phase4_exact_depth2.py
```

正式 artifact：

```text
experiment/skycausal/results/phase4_calibration_20260813/
experiment/skycausal/results/phase4_exact_depth2_20260813/
```

## 3. Phase 4A: Sequential Intervention Semantics

### 3.1 SearchNodeState

`SearchNodeState` 保存：

```text
env_snapshot
active_recipe
runtime_snapshot
tape_hash
tape_offset
physical_step
search_depth
```

物理状态与 solver private state 分离。MCTS statistics 或 mutable env
对象没有进入 state artifact。

### 3.2 Action semantics

普通非 root 节点只有：

```text
KEEP
SWITCH(target_recipe)
```

离线 benchmark root 使用内部：

```text
INITIALIZE(recipe)
```

语义冻结为：

```text
KEEP:
restore the current runtime snapshot and continue it

SWITCH:
discard the old private runtime state
cold initialize the target recipe from current physical state

SWITCH(active recipe):
canonicalize to KEEP
```

KEEP 不会重新实例化 solver，不会清空 plan cursor、reservation、
cache 或 RNG state。SWITCH 不迁移旧 solver private state。

### 3.3 TransitionEngine

一条边执行：

```text
restore SearchNodeState
apply KEEP / SWITCH / root INITIALIZE
execute H physical steps or stop at terminal/failure
consume the matching Tape interval
capture physical snapshot and runtime snapshot
build the child SearchNodeState
```

Tape 只在 offset 0 安装。子节点满足：

```text
child.tape_offset = parent.tape_offset + executed_steps
```

### 3.4 KEEP and SWITCH invariants

已验证：

```text
KEEP(H) + KEEP(H) == continuous KEEP(2H)
```

比较项包括：

```text
actions
events
metrics
physical semantic hash
runtime semantic hash
search-state hash
```

也已验证：

```text
A for H
then SWITCH B for H

==

run A for H
capture physical state
cold initialize B
run B for H
```

### 3.5 Hash boundaries

Phase 4 显式区分：

```text
raw snapshot artifact SHA256
physical semantic snapshot hash
runtime semantic digest
full search-state hash
```

`search_state_hash` 包含：

```text
physical semantic hash
active recipe hash
runtime semantic digest
Tape hash and offset
physical step
```

因此：

```text
same physical state
+ different reservation/runtime state
!= same search state
```

Raw pickle hash 保留用于文件完整性审计，但不作为跨进程 semantic
identity。实际跨进程重放中 raw root pickle hash 可变化，而完整
`search_state_hash`、所有 child state hash 和 trajectory hash 保持一致。

为稳定 semantic hash，本阶段修复：

```text
dict/object state ordering
set and Pydantic __fields_set__ ordering
pickle restore shape normalization
volatile wall-clock runtime telemetry filtering
Reservation A* use of process-randomized Python hash()
```

Reservation A* obstacle signature 现在使用 SHA256。

## 4. Phase 4B: Dynamic Action Coverage

Phase 4 allowlist 是 Phase 3 的 8 个 local recipes，加：

```text
recipe.online_nearest_resastar

fjsp.online_fjsp
assigner.nearest
mapf.reservation_astar
```

Dynamic FJSP provenance：

```text
image:
skyengine-fjsp-best:two-stage-freeze-v0

digest:
sha256:56e8c4c529bc33e110e27b5d84b4b03246375355223dac2863a7ff12433e75c4

service:
http://localhost:18120
```

Live admission 验证：

```text
immutable artifact digest
request and session isolation
deterministic request namespace
explicit seed
hard deadline
structured failure
snapshot reconstruction
same-input replay
branch isolation
quiescent service snapshot
```

Action coverage tests 包含：

```text
normal
machine failure
AGV failure
active obstacle
transport congestion
machine recovery
```

运行中发生 machine failure 时，active online runtime 可通过 KEEP
继续，恢复后仍可扩展动作。Offline machine-failure benchmark roots
使用可安全初始化的 step-0 snapshots。

边界保持 fail-closed：

```text
offline mid-state
+ no active runtime
+ unresolved in-flight commitments
```

这类状态不伪造安全 cold takeover。`fjsp.online_fjsp` 返回结构化：

```text
status = INFEASIBLE
failure_type = unsafe_unresolved_commitments
```

而不是绕过 plan activation safety gate。

Transport task ID namespace 也已修复。Greedy 和 online FJSP 在
mid-state cold initialization 时都会扫描 live 与 historical tasks，
避免从 0 重用 task ID。

正式 calibration 中 active-machine strata 共 15 个 context/Tape
groups：

```text
14 terminal success
1 physical INFEASIBLE
```

唯一失败是叠加故障后没有 operational machine，不是空 action space
或基础设施失败。

## 5. Phase 4C: Horizon Calibration

### 5.1 Frozen dataset

规模：

```text
20 root snapshots
5 ExogenousTapes per snapshot
100 context/Tape groups
9 controlled recipes
H = 5, 10, 20, 50
terminal labels
3850 records
```

状态分层：

| State category | Snapshot count |
|---|---:|
| normal | 4 |
| high machine utilization | 3 |
| transport congestion | 3 |
| active AGV failure | 3 |
| active machine failure | 3 |
| post-failure recovery | 2 |
| late-stage workload | 2 |

Artifact identity：

```text
manifest hash:
42e666f38a600ccc90cf9f041b917c0decd517810d29b38c11d16a511ff91df2

dataset semantic hash:
3ab84440eaaaf92b2c42b1f9515ddcddbfe4edddaa21a8aa5df33622aac72d54

terminal label hash:
09c73abd6c01c68899d177346c8d68c31b5277c799e183a5bc324ca709fd6921
```

文件 SHA256：

```text
calibration_dataset.json:
c44744fb63996b246f4338b5a8e4b85d38201605a8b951db8b41e0dcd11e440f

calibration_report.json:
250114139b2f23bd9e1700284b49f3341f6a7f4e20494102737470f645c2ddf1

phase4_contexts_v1.json:
89d3adb7304f1de0553eb117e6b5c65f1cb66205d012f80a1cd3c3e8a2092b38
```

20 snapshot pickle artifacts 和 100 Tape JSON artifacts 均可从独立
进程加载并重新验证 raw file SHA、semantic snapshot hash 和 canonical
Tape hash。

### 5.2 Protocol safeguards

Dataset validator 拒绝：

```text
duplicate context/Tape/horizon/recipe rows
missing or unexpected context/Tape groups
snapshot, Tape or recipe identity drift
candidate-set drift across horizons
missing terminal labels
```

Checkpoint resume 要求 completed contexts 是 frozen manifest 的严格
前缀。Terminal labels 先冻结，未使用测试集 winner 手调 heuristic。

### 5.3 Calibration results

| H | Coverage-adjusted Spearman | Spearman coverage | Winner agreement | Recall@2 | Mean regret | Median regret | Mean runtime |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.1200 | 15.15% | 43.43% | 43.43% | 12.46 | 5.0 | 52.63 ms |
| 10 | 0.0648 | 31.31% | 43.43% | 43.43% | 12.46 | 5.0 | 76.10 ms |
| 20 | 0.1174 | 37.37% | 48.48% | 48.48% | 10.68 | 4.0 | 98.23 ms |
| 50 | 0.2490 | 84.85% | 54.55% | 62.63% | 9.41 | 0.0 | 193.64 ms |

旧规则只平均有定义的 Spearman，曾使 H=5 因仅 15/99 groups 可定义
而获得虚高均值 0.792。最终规则把 undefined correlation 按 0 计入
coverage-adjusted mean，再依次比较：

```text
Spearman coverage
defined-group mean Spearman
Winner Agreement
Recall@2
mean regret
runtime
H
```

最终冻结：

```text
H* = 50
```

该结果仍显示 short-horizon signal 偏弱。`H*=50` 是当前受控
benchmark 中的最优折中，不是跨 workload 的普适常数。

### 5.4 Solver specialization

Terminal winner 覆盖 5 个 recipe：

```text
recipe.greedy_adaptive_resastar
recipe.greedy_nearest_resastar
recipe.greedy_sjt_resastar
recipe.greedy_urgency_resastar
recipe.online_nearest_resastar
```

因此：

```text
winner_is_state_dependent = true
```

这支持 sequential orchestration 的研究动机，但多个 strata 的 terminal
tie rate 较高，后续论文分析必须同时报告 tie 和 fallback。

## 6. Phase 4D: Exact Depth-2 Search

### 6.1 Protocol

每条 path：

```text
decision 1
execute up to H*=50
decision 2
execute up to H*=50
KEEP current runtime until terminal
```

动作按 canonical ID 排序并 exhaustive enumeration。Terminal objective
是 makespan。Switch penalty 冻结为 0，但记录：

```text
switch_count
switch_runtime_ms
```

Formal comparison 选择 7 个 state categories 各一个 frozen context，
并使用：

```text
no_failure
combined_early
```

共 14 个 paired context/Tape items。

### 6.2 Aggregate execution

```text
context/Tape pairs:       14
exhaustive paths:         974
transition calls:         1663
simulated physical steps: 66067
admission checks:         1098
rejected actions:         16
terminal paths:           972
infeasible paths:         2
winner paths with SWITCH: 9
all roots unchanged:      true
```

Compute telemetry：

```text
search runtime:      822335.51 ms
solver runtime:       65748.34 ms
switch runtime:        4152.41 ms
fallback transitions: 546
wall-clock run:         839.20 s
```

大量 fallback 来自当前环境缺少 SciPy 时 Hungarian-family recipes 的
显式 internal greedy fallback。Fallback 被记录，没有冒充原生
Hungarian 成功。

### 6.3 Pair results

| State | Tape | Context-best fixed | Frozen H* Depth-1 | Exact Depth-2 | Winner switches |
|---|---|---:|---:|---:|---:|
| normal | no failure | 51 | 51 | 51 | 0 |
| normal | combined early | 81 | 90 | 71 | 1 |
| high machine utilization | no failure | 137 | 137 | 105 | 1 |
| high machine utilization | combined early | 127 | 142 | 105 | 1 |
| transport congestion | no failure | 137 | 137 | 105 | 1 |
| transport congestion | combined early | 132 | 136 | 105 | 1 |
| active AGV failure | no failure | 76 | 76 | 71 | 1 |
| active AGV failure | combined early | 80 | 80 | 71 | 1 |
| active machine failure | no failure | 81 | 81 | 81 | 0 |
| active machine failure | combined early | 81 | 81 | 81 | 0 |
| post-failure recovery | no failure | 137 | 137 | 105 | 1 |
| post-failure recovery | combined early | 132 | 136 | 105 | 1 |
| late-stage workload | no failure | 91 | 91 | 91 | 0 |
| late-stage workload | combined early | 91 | 91 | 91 | 0 |

Depth-2 严格优于 context-best fixed：

```text
9 / 14 pairs
```

Paired improvement，正值表示 Depth-2 makespan 更低：

```text
Depth-2 vs context-best fixed:
mean   = 14.0
median = 9.5
std    = 13.30
bootstrap 95% CI for mean = [7.14, 21.07]

Depth-2 vs frozen-H* Depth-1:
mean   = 16.29
median = 14.0
std    = 14.92
bootstrap 95% CI for mean = [8.57, 24.29]
```

9 个 improved winners 都包含一次真正 SWITCH，不是仅依赖更好的 root
initialization。

### 6.4 Fixed baseline boundary

`context-best fixed` 是每个 paired context 中可 admitted fixed recipes
的 terminal oracle。

不存在跨全部 14 pairs 都合法的 recipe：

```text
global_best_fixed_recipe_id = null
```

原因是动态状态下 admission capability 和 safe initialization 的交集
为空。正式报告将 global fixed baseline 记为不可定义，没有给不合法
recipe 伪造惩罚分，也没有用 context-best fixed 冒充一个全局固定
policy。

因此当前可以严格陈述：

```text
Exact Depth-2 beats the per-context admissible best fixed terminal
baseline on 9 of 14 frozen pairs.
```

不能陈述：

```text
one globally deployable adaptive policy has already beaten one globally
deployable fixed recipe across the full benchmark.
```

后一个命题需要定义跨状态都合法的 safety baseline 或统一 fixed
policy domain。

### 6.5 Artifact integrity

正式结果：

```text
experiment fingerprint:
5aa298746b6ddff7a67846762d86ad7f459b73910e907d07fca09bc91a8d968f

exact_depth2_summary.json SHA256:
d80c590859b25bbf9e839aa9b882c3db6cc4bc2dbd47da9cc481d4d3adbbb06b

summary_checkpoint.json SHA256:
8527258c102c7a3f3fc7f7829d140985a34c2476eb81f7706e1c4f488b806681
```

验证：

```text
14/14 context artifact SHA256 PASS
all implementation source hashes PASS
14/14 root immutability PASS
```

旧的 pre-stable-runtime-hash 结果已隔离在：

```text
experiment/skycausal/results/
  phase4_exact_depth2_20260813_pre_stable_runtime_hash/
```

正式 summary 不引用该目录。

### 6.6 Independent replay

独立运行：

```text
PYTHONHASHSEED=29
context-000-normal
combined_early
```

Formal 和 replay 都得到：

```text
winner:
INITIALIZE recipe.greedy_nearest_liveness
-> SWITCH recipe.online_nearest_resastar

score: 71
switch_count: 1
root_state_hash:
5ea831d8e4f12e902198979808187ee05912dfd0b79e732be217a7178e3a4cc6

first child state hash:
2951750469bdc8a288ac9ae50059dbedc89fe3114e5b162b27599c6963deea72

first trajectory hash:
4f60f8f828202b6bb8a98cd72507a50ac96e9f735623e31f59ecd85df8007e91

second child state hash:
d82b1dfab9f06984214fe9484ec953e41b7f8e3d2ca0881827bf6fdf207db55e

second trajectory hash:
30211aba8b0f135536ad2233509ffb6299bec3870f34927998f41b468ab998b2
```

去除 wall-clock telemetry 和 raw root pickle hash 后，完整 81-path
result 的 canonical SHA256 在两次进程中相同：

```text
4b32a481920f1b4482d0e3acea7ac3289fd67d2f51b42be013fcb51833c717b3
```

## 7. Defects Found and Fixed

| Defect | Impact | Fix |
|---|---|---|
| mid-state cold-init reused transport IDs | later repair violated global uniqueness | scan live and historical task namespace |
| Tape pickle digest depended on dict insertion order | JSON artifact replay drift | canonical JSON SHA256 |
| snapshot object attribute order drifted after pickle | semantic root hash changed | persistence-shape normalization and sorted object state |
| top-level cross-component alias topology changed | false physical hash mismatch | per-component semantic hashes, raw artifact kept separately |
| admission clone restored process RNG | root-side process RNG mutation | `preserve_process_rng()` around clone |
| undefined Spearman groups were dropped | H=5 received biased score | coverage-adjusted Spearman |
| old Depth-1 label used terminal oracle | terminal-label leakage | freeze H* truncated root selection separately |
| unsafe cold-init raised raw runtime error | experiment aborted | structured `ExpectedSolverFailure(INFEASIBLE)` |
| Python built-in hash in MAPF state | cross-process runtime hash drift | SHA256 obstacle signature |
| checkpoint lacked strict resume validation | partial run could silently mix inputs | fingerprint and strict prefix validation |

No safety check was relaxed to make an experiment pass.

## 8. Regression Evidence

Final host results:

```text
SkyCausal clean full suite:
443 passed, 3 skipped in 74.16s

Live dynamic FJSP:
3 passed in 4.22s

Execution kernel and config:
30 passed in 2.24s

PYTHONHASHSEED=11 search-state/transition:
10 passed in 3.00s

PYTHONHASHSEED=29 search-state/transition:
10 passed in 2.67s

Host Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

The three skipped tests in the clean suite are the live dynamic FJSP tests
when `PHASE4_FJSP_SERVICE_URL` is not set. They passed separately against
the frozen live service.

Final container results:

```text
Phase 1 snapshot/Tape tests:
3 passed in 3.17s

Docker Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

Docker Phase 0 smoke ran inside the image without host source mounts.

Final online image:

```text
image:
skyengine-online:phase4-research

digest/id:
sha256:f8fcd02f529d1796c3087bade5bee832e129400ad70a3bb4a37a6e016583df49

architecture:
linux/arm64
```

Host and image SHA256 match for:

```text
experiment/skycausal/sequential/search_state.py
reservation_astar_solver.py
snapshot.py
```

验证完成后，正式 `phase4-fjsp-cp` 容器和本轮临时 replay、test logs
均已清理；冻结镜像与正式结果 artifacts 保留。

## 9. Definition of Done

### Phase 4A

```text
[x] SearchNodeState defined
[x] physical and runtime state separated
[x] active recipe included
[x] Tape offset included
[x] KEEP preserves runtime
[x] SWITCH cold initializes
[x] same-recipe SWITCH canonicalizes to KEEP
[x] KEEP + KEEP equals continuous execution
[x] deterministic state replay passes
[x] full state hash includes runtime
[x] Phase 0 through 3 regression passes
```

### Phase 4B

```text
[x] one dynamic FJSP formally admitted
[x] safe active machine-failure states have actions
[x] machine recovery remains searchable
[x] dynamic FJSP snapshot replay passes
[x] branch isolation passes
[x] unsafe KEEP/cold-init fails closed
[x] external service provenance frozen
```

### Phase 4C

```text
[x] multi-snapshot benchmark
[x] multi-Tape benchmark
[x] H=5/10/20/50/terminal
[x] Spearman and coverage
[x] Winner Agreement
[x] Recall@2
[x] mean and median regret
[x] runtime versus rank quality
[x] H*=50 frozen
```

### Phase 4D

```text
[x] exhaustive Exact Depth-2
[x] KEEP and SWITCH searchable
[x] child runtime continuity
[x] Tape continuity
[x] candidate order invariance
[x] deterministic replay
[x] fixed baseline
[x] frozen-H* Depth-1 baseline
[x] adaptive Depth-2 result
[x] paired fixed versus adaptive conclusion
```

## 10. Research Conclusion

Current evidence supports:

```text
solver performance is state dependent
KEEP and SWITCH have reproducible operational semantics
safe dynamic states retain at least one admitted action
H=50 has the best measured short-to-terminal ranking tradeoff
exact sequential orchestration can outperform fixed continuation
Exact Depth-2 is now a reproducible search oracle
```

The main 4D result is positive:

```text
9/14 paired cases strictly beat context-best fixed
all 9 improved winners perform one real switch
mean paired gain = 14 makespan steps
```

The result is not yet a production policy claim. The benchmark is small,
switch penalty is zero, several nominal Hungarian recipes use explicit
fallback, short-horizon rank quality remains moderate, and a globally
admissible fixed recipe is currently undefined.

The next research step, if separately authorized, is to compare a budgeted
tree search against this frozen Exact Depth-2 oracle. MCTS should remain a
counterfactual rollout budget-allocation mechanism, not be presented as the
manufacturing contribution itself.

Phase 4 stops here after the 4A through 4D audit.
