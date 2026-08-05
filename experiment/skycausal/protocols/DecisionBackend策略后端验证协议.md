# DecisionBackend 策略后端验证协议

日期：2026-08-04

状态：接口测试通过；端到端 Strategy Integrity Gate 待执行

## 一、目标

验证 fixed、priority 和 portfolio 后端满足统一决策契约，且策略配置真实改变
selected action，不出现“配置不同但被静默丢弃”的伪 treatment。

## 二、冻结契约

输入：

```text
DecisionState
legal DecisionAction list
SolverPortfolio
DecisionBudget
```

输出：

```text
selected legal action
backend type and full config
candidate scores / matched rules
solver profile
decision reason
```

执行顺序：

```text
eligibility -> backend -> optional profile activation -> physical handler
```

后端不允许接收或选择非法动作。带 solver profile 的动作若没有真实
`profile_activator` 必须失败。

## 三、首批策略

```text
wait_only
v1_positive_advantage
v3_physical_positive_advantage
global_projection_positive_advantage
```

这些策略是透明基础设施 treatment，不代表 estimator 已通过 Value Gate。

## 四、接口 Gate

- strict config 拒绝未知字段；
- fixed backend 只使用显式 fallback；
- priority backend 只对 legal actions 评分；
- 不同机器策略在受控正优势状态上产生不同动作；
- portfolio backend 过滤不满足 event/budget 的 profile；
- profile 未激活时禁止物理执行；
- decision audit 保存完整配置、候选和预算。

Docker 验证命令：

```bash
docker compose -f docker-compose.cpu.yaml run --rm --no-deps \
  -v "$PWD/test:/app/test:ro" \
  engine uv run python -m unittest -v \
  test.skycausal.test_decision_backend
```

当前结果：

- DecisionBackend 聚焦测试 9/9 通过；
- SkyCausal 全量 Docker 回归 106/106 通过。

## 五、端到端 Strategy Integrity Gate

在同一批 branch snapshot 上分别运行全部策略，记录：

```text
decision_config_hash
decision_state_hash
legal_action_hash
selected_action
selected_profile
physical_outcome_hash
terminal metrics
```

通过条件：

1. 100% selected action 合法；
2. 相同 state/config/seed 的 decision hash 可复现；
3. 至少一个受控 cohort 中策略产生不同 selected action；
4. 差异动作必须产生真实处理器调用或 profile activation 差异；
5. completion 和物理不变量全部通过。

若 selected action 不同但 physical outcome hash 始终相同，判定 treatment 未透传，
禁止进入 Headroom Gate。

## 六、Portfolio Headroom Gate

仅在真实 profile activator 完成后执行：

- 固定 MAPF，筛查 FJSP profiles；
- 固定 FJSP，筛查 MAPF profiles；
- 再构造 4-6 个联合 profiles；
- oracle portfolio 相对 best fixed 的 cluster-bootstrap 95% CI 下界必须大于 0。

未通过前不实现完整 MCTS、RL、BNN 或因果决策后端。
