# Phase 3 Counterfactual Candidate Evaluation Audit

审计日期：2026-08-13

基线：

```text
branch: trae/skycausal-research
Phase 2 base: uncommitted workspace delivered with SOLVER_CATALOG_AUDIT.md
search depth: 1
```

本阶段实现并验证：

```text
Same Root Snapshot
+ Same ExogenousTape
+ Different Solver Recipes
-> Independent Counterfactual Outcomes
-> Deterministic Root Winner
```

本阶段没有实现 MCTS、UCT、Depth-2、Racing、学习型策略、异步搜索或
freshness rebase。

## 1. Architecture

主链：

```text
Current GridFactoryEnv
        |
        v
env.export_snapshot() without legacy Coordinator state
        |
        v
SolverRecipe Research Allowlist
        |
        v
CandidateAdmissionPolicy
  - SolverCatalog lookup
  - runtime availability
  - capability requirements
  - root-state dynamic condition
  - external isolation gate
        |
        v
BranchCertifier
  - temporary independent env clone
  - independent solver adapters
  - adapter state round-trip
  - one decision probe
  - business decision legality
  - physical env hash unchanged
        |
        v
CounterfactualRolloutEvaluator
  - fresh clone per recipe
  - fresh solver instances per recipe
  - identical ExogenousTape
  - terminal or truncated rollout
  - explicit termination/failure
  - outcome score separate from compute cost
        |
        v
RootSearch
  - deterministic ranking
  - winner recipe only
  - root snapshot hash unchanged
  - APPLICABLE / STALE_ROOT check
```

核心实现：

```text
experiment/skycausal/solver_recipe.py
experiment/skycausal/candidate_admission.py
experiment/skycausal/counterfactual_evaluation.py
experiment/skycausal/root_search.py
```

真实实验入口：

```text
experiment/skycausal/run_phase3_counterfactual_demo.py
```

冻结实验输入与结果：

```text
experiment/skycausal/protocols/phase3_multi_factory_v0.json
experiment/skycausal/results/phase3_counterfactual_20260813/README.md
experiment/skycausal/results/phase3_counterfactual_20260813/phase3_counterfactual_demo.json
```

## 2. SolverRecipe

`SolverRecipe` 是 frozen dataclass，字段包括：

```text
recipe_id
fjsp_solver_id
assigner_solver_id
mapf_solver_id
fjsp_config
assigner_config
mapf_config
```

约束：

- config 只接受 JSON-compatible 数据。
- config 在构造时递归冻结，外部源 dict 后续修改不会影响 recipe。
- canonical JSON 使用 sorted keys、禁止 NaN。
- `recipe_hash` 是 canonical payload 的 SHA256。
- config 插入顺序不影响 equality/hash。
- identity 不包含 Python object address。
- `to_dict/to_json/from_dict` 可稳定往返。

Schema：

```text
skycausal.solver-recipe.v1
```

## 3. Research Candidate Allowlist

默认 allowlist 固定为 8 个 recipe，没有做 Solver 笛卡尔积：

| Recipe | FJSP | Assigner | MAPF | Controlled change | Admission reason |
|---|---|---|---|---|---|
| `recipe.greedy_nearest_resastar` | greedy SPT | nearest | Reservation A* | stable baseline | Phase 0 reference chain |
| `recipe.greedy_hungarian_resastar` | greedy SPT | Hungarian | Reservation A* | Assigner only | local, snapshot compatible; fallback observable |
| `recipe.greedy_adaptive_resastar` | greedy SPT | adaptive coupling | Reservation A* | Assigner only | local, snapshot compatible; fallback observable |
| `recipe.greedy_least_congestion_resastar` | greedy SPT | least congestion | Reservation A* | Assigner only | local, deterministic |
| `recipe.greedy_coupling_hungarian_resastar` | greedy SPT | coupling Hungarian | Reservation A* | Assigner only | local, snapshot compatible; fallback observable |
| `recipe.greedy_sjt_resastar` | greedy SPT | SJT | Reservation A* | Assigner only | local, deterministic |
| `recipe.greedy_urgency_resastar` | greedy SPT | urgency | Reservation A* | Assigner only | local, deterministic |
| `recipe.greedy_nearest_liveness` | greedy SPT | nearest | Liveness Guard | MAPF only | local, snapshot compatible, private RNG |

固定 hash：

```text
allowlist:
70c4470fc36ec872181e9b7ca482a59a23dbfb19d33d4ee5ac0a340952b963b1
```

当前环境没有 SciPy，因此三个 Hungarian-family recipe 在真实实验中
明确报告：

```text
fallback_used=True
fallback_solver=internal.greedy_match
```

它们没有被错误标记为原生 Hungarian 成功。

## 4. Admission Policy

`CandidateGenerator` 只遍历预定义 allowlist，并调用：

```python
CandidateAdmissionPolicy.check(
    recipe,
    state_context=...,
    rollout_config=...,
    catalog=...,
)
```

Generator 不实例化 solver、不 clone env、不执行 rollout。

每个 solver 必须：

```text
exist in SolverCatalog
domain matches recipe slot
runtime_available=True
online=True
snapshot_compatible=True
mutates_observation=False
uses_global_rng=False
```

如果 `uses_global_rng=True`，必须在 state context 中显式声明该 solver
使用 process-isolated worker。

当前 root 已存在动态状态时，还要求对应 domain：

```text
supports_dynamic_failure=True
```

动态 domain 映射：

```text
active machine failure -> FJSP + Assigner
active AGV failure     -> Assigner + MAPF
active obstacle        -> MAPF
```

外部 manifest 还必须提供完整 `ExternalSolverGate`：

```text
immutable artifact digest
request id
session id
explicit seed
hard deadline
structured failure
branch isolation
```

当前没有外部 solver 通过该 live gate，因此 CP-SAT、DE、PSO 和
classical MAPF 保持 shadow，不阻塞本地 Phase 3 主线。

## 5. Default Exclusion List

以下 solver 默认 fail-closed：

| Solver | Exclusion reason |
|---|---|
| `fjsp.http` | remote shared solver state，无 branch isolation |
| `mapf.http` | remote session/snapshot contract 不完整 |
| `assigner.nn` | Torch/model artifact/global RNG contract 不完整 |
| FJSP DRL | model/device/service snapshot 未准入 |
| MAPF-GPT | model artifact 与 remote session 未准入 |
| legacy Python LaCAM | 无 per-branch session isolation |
| legacy Python PIBT | 无 per-branch session isolation |
| utility SA | global RNG，无 lifecycle |
| utility GA | global RNG，无 lifecycle |
| utility local search | 无 snapshot/budget contract |

不安全 solver 不会自动替换成另一个 solver。

## 6. Runtime Capability Correction Found in Phase 3

Branch certification 发现：

```text
Liveness Guard primary A*
在当前已有 DOWN AGV 时可能为故障车输出非零动作。
```

同一静态审计也确认：

- plain A* 没有 AGV status context。
- rolling MAPF base client 对“有 task 但 DOWN”的 AGV 没有强制 hold。
- Reservation A* 显式将 DOWN AGV 的 goal 设为当前位置并设为 inactive。

Phase 3 对 Liveness wrapper 做了最小安全修复：无论 primary 还是
fallback 返回，都将 DOWN AGV 的动作显式置为 wait，并通过
`forced_down_wait_count` 暴露。修复后 capability 为：

```text
mapf.astar               supports_dynamic_failure=False
mapf.liveness_guard      supports_dynamic_failure=True
mapf.rolling_mapf_http   supports_dynamic_failure=False
mapf.reservation_astar   supports_dynamic_failure=True
```

没有改写 primary A*、rolling MAPF 或 Reservation A* 算法。

## 7. Branch Certification

每个 admitted recipe 使用临时 clone，执行：

```text
clone_from_snapshot(root_snapshot)
create three independent LegacySolverAdapters
export/import every adapter state
one FJSP/Assigner/MAPF decision probe
decision legality validation
compare env hash before/after probe
```

FJSP 检查：

- decision 是 mapping。
- transfer 引用已知 job/operation。
- candidate machine 存在。
- schedule audit machine assignment 属于 operation candidate set。
- planned start 不早于 predecessor finish。

Assigner 检查：

- assignments/pending shape 合法。
- AGV id 合法。
- task identity 合法。
- DOWN AGV 不得被分配 task。
- assigned + pending 与输入 task multiset 完全一致。
- 不得重复 task。

MAPF 检查：

- action count 等于 agent count。
- 每个 action 是 action space 内整数。
- 当前已 DOWN 的 AGV 必须输出 wait。
- adapter 报告 `NO_PATH` 时不得伪装成 primary success。

Certification 只做当前状态 safety/compatibility probe，不推进物理时间，
也不证明完整未来必然可行。

## 8. Clone、Tape 和 Branch Isolation

每个 candidate：

```python
branch = env.clone_from_snapshot(root_snapshot)
branch.apply_exogenous_tape(shared_tape)
runtime = RecipeRuntime(recipe, catalog=catalog)
```

不共享：

```text
env clone
solver adapter
solver object
private RNG
reservation path
plan cursor
cache
diagnostic counter
```

共享内容仅为：

```text
immutable recipe config
immutable root snapshot value
immutable ExogenousTape value
catalog metadata
```

Phase 1 snapshot 包含进程级 Python/NumPy RNG。因为 clone import 会恢复
这些全局状态，RootSearch 额外使用 process RNG guard，在搜索结束后
恢复进入搜索前的全局 RNG。否则物理 env 对象虽未修改，fresh
`env.export_snapshot()` 的 hash 仍会因全局 RNG 改变而不同。

自动测试验证：

- 两个 RecipeRuntime 不共享 adapter 或 solver instance。
- 两个 Reservation A* runtime 不共享 `_probe_rng`。
- RootSearch 前后 Python/NumPy RNG pickle 完全一致。
- RootSearch 前后 root snapshot hash 完全一致。

## 9. Shared Exogenous Future

真实实验 tape：

```text
machine breakdown:
  offset=8, machine=0, duration=4

AGV breakdown:
  offset=14, agv=1, duration=4

processing realizations:
  explicit (job_id, op_id, machine_id) values

strict_processing_times=True
```

Tape hash：

```text
f0cf045844e0669bfb8e81fe47c57ee776ad2588087e092b65d07738dcc727c1
```

所有 candidate 使用同一个 tape object/value，而不是仅传相同 seed。

## 10. Rollout Modes and Termination

### Terminal

```python
RolloutConfig.terminal(
    max_steps=180,
    deadlock_patience_steps=40,
)
```

完成时 score 为实际 `completed_makespan`。未完成、deadlock、no path、
timeout 等使用显式 `root_step + max_steps` cap，并保留 failure type。
`UNSUPPORTED/ERROR` 为 disqualified，score 为 `None`。

### Truncated

```python
RolloutConfig.truncated(horizon_steps=20)
```

Lower-is-better heuristic：

```text
100.0 * unfinished jobs
 10.0 * unfinished operations
  2.0 * pending transfers
  1.0 * active transfers
  1.0 * critical remaining job work
  0.1 * remaining transport distance
```

每个分量都写入 `diagnostics.score_components`。该 score 简单、确定性、
可解释，但尚未声称是无偏 value estimator。

显式 rollout status：

```text
TERMINAL_SUCCESS
HORIZON_REACHED
DEADLOCK
INFEASIBLE
NO_PATH
NO_ASSIGNMENT
TIMEOUT
UNSUPPORTED
ERROR
MAX_STEPS
```

生产 outcome 与 compute cost 分开记录：

```text
score / makespan / physical metrics
solver_runtime_ms
rollout_runtime_ms
```

运行时间不参与 winner ranking。

## 11. Root Search and Winner Commit Boundary

`RootSearch` 固定：

```text
search_depth=1
```

Ranking：

```text
rollout status class
score
frozen allowlist priority
recipe_id
```

最后两个字段只用于稳定 tie-break，不依赖 candidate evaluation order。

Winner 只包含：

```text
SolverRecipe
root snapshot hash
score
rollout status
```

它可以重新实例化独立 `RecipeRuntime`。

Freshness 仅实现最小边界：

```text
current hash == root hash -> APPLICABLE
current hash != root hash -> STALE_ROOT
```

不会把 branch environment 或 branch solver state覆盖回物理主环境。
没有实现 semantic rebase、异步 search 或 background commit。

## 12. Determinism and Failure Isolation Evidence

### Same Snapshot + Same Tape

两次完整 RootSearch 验证：

```text
candidate set identical
admission result identical
certification status/reasons identical
failure type identical
fallback identical
trajectory hash identical
physical metrics identical
score identical
winner identical
root hash identical
```

真实 demo：

```text
deterministic_repetition.identical=True
```

### Candidate Order Invariance

自动测试用带 machine/AGV events 的同一 tape 比较：

```text
A B C
C B A
```

逐 recipe `deterministic_signature()` 完全相等。

### Branch Failure Isolation

分别向一个 candidate 注入：

```text
NO_PATH
ERROR
TIMEOUT
INFEASIBLE
```

验证其他 candidate 正常 rollout、正常选 winner、root hash 不变。

### Root Environment Immutability

每次真实 demo 的：

```text
root_unchanged=True
```

## 13. Real Terminal Result

实例：

```text
experiment/skycausal/protocols/phase3_multi_factory_v0.json
3 jobs, 6 operations, 2 machines, 2 AGVs
```

所有 recipe 使用相同 root snapshot 和包含 machine/AGV failure 的 tape。

| Recipe | Certified | Status | Fallback | Makespan | Solver ms | Rollout ms |
|---|---:|---|---:|---:|---:|---:|
| nearest + Reservation A* | Y | TERMINAL_SUCCESS | N | 91 | 24.711 | 231.748 |
| Hungarian + Reservation A* | Y | TERMINAL_SUCCESS | Y | 91 | 22.247 | 244.220 |
| adaptive + Reservation A* | Y | TERMINAL_SUCCESS | Y | 91 | 20.235 | 206.303 |
| least congestion + Reservation A* | Y | TERMINAL_SUCCESS | N | 91 | 19.338 | 202.023 |
| coupling Hungarian + Reservation A* | Y | TERMINAL_SUCCESS | Y | 91 | 38.014 | 219.948 |
| SJT + Reservation A* | Y | TERMINAL_SUCCESS | N | 91 | 19.371 | 203.824 |
| urgency + Reservation A* | Y | TERMINAL_SUCCESS | N | 91 | 19.082 | 201.640 |
| nearest + Liveness Guard | Y | TERMINAL_SUCCESS | Y | 90 | 18.990 | 200.223 |

```text
Terminal winner:
recipe.greedy_nearest_liveness
```

这是本阶段真实观察：

- Assigner variants 在该实例上没有改变 terminal makespan。
- Liveness Guard 在故障后使用了显式 fallback，并将 makespan 从 91
  降到 90。
- 这是单实例机制验证，不是统计显著性结论。

## 14. Real Truncated Results

### Normal root, H=20

```text
baseline score: 373.1
liveness score: 363.5
winner: recipe.greedy_nearest_liveness
```

其余六个 Assigner variants 都是 `373.1`。

### Active machine failure root, H=20

```text
admitted candidate count: 0
winner: NONE
```

原因：

```text
fjsp.greedy supports_dynamic_failure=False
```

当前没有通过 live external gate 的 dynamic FJSP solver。该结果是
正确 fail-closed，不是实验崩溃。

### Active AGV failure root, H=20

```text
admitted candidate count: 8
seven Reservation A* scores: 354.6
Liveness Guard score: 373.4
winner: recipe.greedy_nearest_resastar
```

### Congested root, H=20

```text
all scores: 368.6
winner: recipe.greedy_nearest_resastar
```

该短 horizon 下候选没有形成可区分 outcome，baseline 通过冻结 allowlist
priority 赢得 tie。

### Winner by state

```text
terminal normal:       greedy_nearest_liveness
truncated normal:      greedy_nearest_liveness
active machine fault:  NONE
active AGV fault:      greedy_nearest_resastar
congested:             greedy_nearest_resastar
```

因此 winner 确实随 root state 变化；同时也暴露 active machine
failure candidate coverage 缺口。

## 15. Tests

Phase 3 新增九组测试文件：

```text
test_solver_recipe.py
test_candidate_admission.py
test_candidate_generator.py
test_branch_certification.py
test_counterfactual_rollout.py
test_candidate_order_invariance.py
test_branch_failure_isolation.py
test_root_search.py
test_root_environment_immutability.py
```

最终真实结果：

```text
Phase 3 focused:
21 passed in 2.80s

SkyCausal full suite:
415 passed in 12.49s

Phase 2 solver catalog:
11 passed in 2.30s

Execution kernel and config:
30 passed in 1.77s

Phase 1 snapshot tests in final container:
3 passed in 1.79s

Host Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77

Docker Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

最终 Docker artifact：

```text
image: skyengine-online:phase3-research
digest/id:
sha256:c5013c1fdfc5cf46ea40f5a91fdf01ef4c6df50f8cf752c93bac6c398138a4c6
```

Compose container/network 已清理，测试生成的 `sky_logs` 临时文件已删除。

## 16. Remaining Risks

1. **Dynamic FJSP coverage**：active machine failure 时没有 admitted
   candidate。进入多步搜索前至少需要一个通过隔离 gate 的 dynamic
   FJSP，或正式定义 `keep_current` intervention。
2. **Short-horizon bias**：H=20 在 congested/AGV failure root 上大量
   tie；当前 heuristic 需要 H=5/10/20/50 与 terminal 的 rank
   correlation 验证。
3. **Liveness dynamic contract**：当前验证的是 DOWN AGV 强制 wait 和
   物理恢复，不等于 failure-specific route repair 或全局最优重规划。
4. **Optional dependency fallback**：当前无 SciPy，Hungarian-family
   recipe 实际运行 internal greedy fallback。正式论文比较需安装并冻结
   SciPy artifact，或移除这些 nominal labels。
5. **External solvers**：CP-SAT/DE/PSO/classical MAPF 尚未完成 live
   image digest、session、deadline 和 branch isolation gate。
6. **Wall-clock nondeterminism**：compute runtime 仅记录、不参与
   deterministic signature 或 winner；远端 deadline solver 未来加入后
   需 process/session 级 paired evaluation。
7. **Staleness**：仅有 root hash equality，没有 semantic rebase。
8. **Multi-step intervention semantics**：当前 recipe 在 root 新建 solver。
   Depth-2 必须先定义 child node 是延续 solver state、重建 solver，还是
   切换 recipe，不能直接套用当前 root-only 语义。
9. **Statistical evidence**：当前结果是机制验证，不是大样本显著性结果。

## 17. Phase 4 Readiness

结论：

```text
Depth-1 counterfactual mechanism: READY
Unconditional Multi-step/MCTS admission: NOT YET
```

在开始 MCTS 前应先完成三个 gate：

1. 定义多步节点的 solver state continuity / recipe switch 语义。
2. 补齐 active machine failure 的安全 action coverage。
3. 完成 truncated score 对 terminal outcome 的 horizon calibration。

完成这些前置条件后，当前 clone/tape/admission/certification/evaluation
基础可以被 Phase 4 复用。本阶段不实现上述 Phase 4 功能。

## 18. Definition of Done

```text
[x] SolverRecipe 稳定序列化/hash
[x] CandidateGenerator 只基于 Allowlist + Catalog + AdmissionPolicy
[x] 默认 allowlist 为 8 个 controlled recipes
[x] unsafe solver 默认 fail-closed

[x] 每个 candidate 独立 solver instances
[x] 每个 candidate 独立 env clone
[x] 所有 candidate 使用同一 root snapshot
[x] 所有 candidate 使用同一 ExogenousTape

[x] Branch Certification
[x] Failure/fallback 显式记录
[x] Terminal rollout
[x] Truncated rollout

[x] Candidate order invariance PASS
[x] Branch failure isolation PASS
[x] Root environment immutability PASS
[x] Same snapshot/tape repetition PASS

[x] RootSearch score table 和 winner
[x] Winner 可重新实例化
[x] STALE_ROOT hash check

[x] Phase 0 regression PASS
[x] Phase 1 regression PASS
[x] Phase 2 regression PASS
[x] Phase 3 tests PASS
[x] Docker regression PASS
[x] PHASE3_COUNTERFACTUAL_AUDIT.md
```
