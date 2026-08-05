# DecisionBackend 训练底座验证协议

日期：2026-08-05

状态：第一阶段通过；模型训练尚未准入

## 一、范围

本阶段只实现神经后端的离线数据和发布基础设施：

```text
event decision audit
  -> DecisionTransition
  -> cluster-safe DecisionDataset
  -> TrainingRecipe
  -> immutable ModelArtifact
```

不实现网络、optimizer、RL replay buffer 或在线参数更新。规则和纯 MCTS 后端不
依赖本协议。

## 二、冻结契约

实现目录：

```text
trainer/decision_backend/contracts.py
trainer/decision_backend/collection.py
trainer/decision_backend/dataset.py
trainer/decision_backend/artifact.py
trainer/decision_backend/cli.py
```

schema：

```text
skycausal.decision-transition.v1
skycausal.decision-split-manifest.v1
skycausal.decision-dataset-manifest.v1
skycausal.training-recipe.v1
skycausal.model-artifact.v1
```

所有 `from_dict()` 拒绝未知字段和不支持的 schema version。

## 三、Data Gate

冻结数据集必须满足：

1. selected action 位于 legal action mask；
2. 同一 counterfactual group 共享完全相同的 snapshot、state、cluster 和 legal
   action set；
3. 同组 action branch 不重复；
4. 同一 snapshot 只属于一个 cluster；
5. feature schema 和 action vocabulary 在数据集内唯一；
6. planning seed 与 execution seed 不同；
7. 所有物理不变量为 true；
8. split 只按 cluster 分配；
9. locked validation 至少包含一个独立 cluster；
10. 固化文件不可覆盖，篡改后 hash 校验失败。

现有 event audit 不包含 snapshot hash、behavior propensity、planning/execution
seed、duration、cumulative cost 和 terminal outcome。`collection.py` 要求调用方
显式提供，禁止默认填 0。

## 四、Artifact Gate

正式 artifact 必须包含：

```text
model.pt
feature_schema.json
action_schema.json
normalization.json
training_recipe.json
dataset_manifest.json
split_manifest.json
calibration.json
evaluation.json
model_card.md
artifact.json
```

`artifact.json` 绑定每个文件 SHA256，以及 feature/action schema、recipe、
dataset、split、代码 commit、容器 digest、随机种子和 fallback 配置。

promotion 顺序：

```text
candidate
  -> estimator_passed
  -> calibration_passed
  -> shadow_passed
  -> terminal_value_passed
  -> promoted
```

非 candidate 状态必须在 `evaluation.json` 中提供此前全部 Gate 的 true 证据。

## 五、Docker

入口：

```text
docker-compose.train.yaml
```

约束：

- 代码只读挂载；
- 原始数据只读挂载；
- dataset/artifact 输出单独可写；
- 根文件系统只读；
- 无网络；
- 契约测试不依赖 PyTorch。

命令：

```bash
docker compose -f docker-compose.train.yaml run --rm decision-contracts
```

## 六、验证结果

```text
DecisionBackend 训练契约聚焦测试：10/10
SkyCausal 全量 Docker 回归：116/116
```

覆盖：

- transition round-trip 与 strict field；
- 非法 selected action 拒绝；
- audit-to-transition 显式 provenance；
- counterfactual snapshot 混用拒绝；
- cluster-safe split；
- dataset 不可覆盖与篡改检测；
- recipe hash；
- artifact 交叉引用与篡改检测；
- promotion Gate 证据；
- `trainer` 惰性加载，不为契约工具提前导入 PyTorch。

## 七、下一准入点

真实 solver profile activator 与 Portfolio Headroom Gate 通过前：

- 不采集正式训练集；
- 不实现 action-value/ranking network；
- 不实现 BNN residual；
- 不启动 MCTS distillation、offline RL 或因果训练。
