# DecisionBackend 训练基础设施

当前阶段只实现训练数据、切分、Recipe 和 ModelArtifact 契约，不训练神经网络。
纯规则和纯 MCTS 后端不依赖本目录。

## 模块

```text
contracts.py  DecisionTransition、TrainingRecipe、ModelArtifactManifest
collection.py event decision audit 到完整 transition 的严格适配
dataset.py    cluster-safe split、冻结数据集、hash 与泄漏检查
artifact.py   artifact 构建、交叉引用与发布 Gate 校验
flat_root_teacher.py
              Flat Root Teacher 六分支 raw schema、adapter、label 与 Gate
cli.py        Docker 使用的离线命令入口
schemas/      冻结的 Flat Root feature/action schema
```

`DecisionBackend` 仍是 inference-only。该包不能向在线后端引入 optimizer、梯度更新
或 replay buffer。

## 数据约束

`DecisionTransition` 强制检查：

- selected action 必须在当时的 legal action mask 内；
- 同一 counterfactual group 的 snapshot、state、cluster 和 legal actions 完全一致；
- 同组 action branch 不重复；
- 同一 snapshot 只能属于一个 cluster；
- planning seed 与 execution seed 独立；
- 所有物理不变量通过；
- schema、配置和输入 artifact 使用 SHA256 固化。

`decision_transition_from_audit()` 只从现有 audit 读取 state、legal actions、
selected action 和 backend config。snapshot hash、behavior propensity、
planning/execution seed、duration、cost 和 terminal outcome 必须由调用方显式提供；
适配器不会猜测或填 0。

默认切分比例为 70% train、15% development、15% locked validation。切分单位是
cluster，不是记录行；每个 split 至少包含一个 cluster。

## Flat Root Teacher

Teacher v1 使用固定六动作词表：

```text
CP-SAT+EECBS
CP-SAT+LG-LaCAM
DE+EECBS
DE+LG-LaCAM
PSO+LG-LaCAM
PSO+MAPF-LNS2
```

`FlatRootTeacherBranch` 是权威 raw paired-cost 记录；`DecisionTransition` 只是完整
六分支组通过校验后的派生格式。adapter 强制检查：

- 六个 action 各有且只有一个 completed terminal branch；
- 同 snapshot、planning seed、state、legal mask 和 provenance；
- paired stratum 已原子 commit，partial/late backup 为零；
- rollout duration 和 terminal physical invariants 已由源 runner 显式记录；
- manifest 来自 clean worktree，镜像 digest 完整且没有 CLI digest override；
- 并发完成顺序不会改变冻结 action order。

当前 2026-08-05 development artifacts 缺少新 duration/physical audit，且 manifest
标记 dirty，因此会被 adapter 明确拒绝，不能直接转换为正式 Teacher 数据。

生成 Root MC 源 run 时必须设置：

```text
SKYENGINE_IMAGE_DIGEST
FJSP_IMAGE_DIGEST
MAPF_IMAGE_DIGEST
FJSP_CODE_COMMIT
MAPF_CODE_COMMIT
```

run manifest 与转换 CLI 声明的外部仓库 commit 必须完全一致。

## Docker 验证

运行训练契约测试：

```bash
docker compose -f docker-compose.train.yaml run --rm decision-contracts
```

该服务无网络、根文件系统只读，且不依赖 PyTorch。

## 冻结数据集

先准备宿主机目录：

```bash
mkdir -p /absolute/path/to/raw /absolute/path/to/datasets
```

原始 `transitions.jsonl` 的每一行必须符合 `DecisionTransition.to_dict()`。

创建冻结数据集：

```bash
DECISION_RAW_DATA_DIR=/absolute/path/to/raw \
DECISION_DATASET_DIR=/absolute/path/to/datasets \
docker compose --profile dataset -f docker-compose.train.yaml run --rm \
  decision-dataset-builder create-dataset \
  /training/raw/transitions.jsonl /training/datasets/run-v1 \
  --seed 20260805
```

重新校验：

```bash
DECISION_RAW_DATA_DIR=/absolute/path/to/raw \
DECISION_DATASET_DIR=/absolute/path/to/datasets \
docker compose --profile dataset -f docker-compose.train.yaml run --rm \
  decision-dataset-builder validate-dataset /training/datasets/run-v1
```

输出目录固定为：

```text
transitions.jsonl
split_manifest.json
dataset_manifest.json
```

已有文件不会被覆盖。

## 创建单个 Teacher Group

先准备只含一个 Root MC run 及其 manifest 的 raw 目录，并准备不可变输出目录：

```bash
mkdir -p /absolute/path/to/teacher-raw
mkdir -p /absolute/path/to/teacher-groups
```

从仓库和协议文件实时读取完整 hash，不手填缩写：

```bash
PROTOCOL_SHA256="$(
  shasum -a 256 \
    ../../research/20260806_FlatRootTeacher数据生成协议.md \
  | awk '{print $1}'
)"
MAPF_COMMIT="$(git -C ../SkyEngine-MAPF rev-parse HEAD)"
FJSP_COMMIT="$(git -C ../SkyEngine-FJSP rev-parse HEAD)"

DECISION_RAW_DATA_DIR=/absolute/path/to/teacher-raw \
DECISION_DATASET_DIR=/absolute/path/to/teacher-groups \
docker compose --profile dataset -f docker-compose.train.yaml run --rm \
  decision-dataset-builder create-teacher-group \
  /training/raw/maze_seed130.json \
  /training/raw/maze_seed130_manifest.json \
  /training/datasets/maze-seed130-planning \
  --protocol-sha256 "$PROTOCOL_SHA256" \
  --feature-schema \
    /app/trainer/decision_backend/schemas/flat_root_feature_schema_v1.json \
  --action-schema \
    /app/trainer/decision_backend/schemas/flat_root_action_schema_v1.json \
  --reserved-execution-seed 3010130 \
  --mapf-commit "$MAPF_COMMIT" \
  --fjsp-commit "$FJSP_COMMIT" \
  --num-jobs 10 \
  --num-machines 6 \
  --num-agv 4 \
  --total-operation-count 50 \
  --episode-cap 1000 \
  --seed-role teacher_planning
```

重新校验三层不可变输出：

```bash
DECISION_DATASET_DIR=/absolute/path/to/teacher-groups \
docker compose --profile dataset -f docker-compose.train.yaml run --rm \
  decision-dataset-builder validate-teacher-group \
  /training/datasets/maze-seed130-planning
```

输出：

```text
teacher_branches.jsonl
teacher_group.json
transitions.jsonl
```

## Teacher v2 完整组 Retry

v2 不修改一次 Root MC decision 的预算。离线 collection 层最多执行两个完整六分支
attempt；只有原子 hard-deadline 或 post-run quiescence failure 可以触发第二次。

生成 attempt bundle：

```bash
python -m experiment.skycausal.flat_root_teacher_retry \
  --protocol-sha256 <V2_PROTOCOL_SHA256> \
  --output-dir /training/raw/maze-seed130-planning-attempts \
  -- \
  <完整且冻结的 run_root_monte_carlo 参数，不含 --output>
```

orchestrator 强制：

```text
max attempts = 2
same snapshot bytes
same state/solver/rollout seed
same six-action order
same 12000/10000 ms budget
pre/post stable quiescence barrier
no partial backup
```

只有 bundle validator 选择的 accepted attempt 能转换为 Teacher group：

```bash
python -m experiment.skycausal.convert_flat_root_teacher_v2 create \
  /training/datasets/maze-seed130-planning \
  --attempt-bundle \
    /training/raw/maze-seed130-planning-attempts/attempt_bundle.json \
  --protocol-sha256 <V2_PROTOCOL_SHA256> \
  --feature-schema \
    /app/trainer/decision_backend/schemas/flat_root_feature_schema_v1.json \
  --action-schema \
    /app/trainer/decision_backend/schemas/flat_root_action_schema_v1.json \
  --reserved-execution-seed 3010130 \
  --mapf-commit <FULL_MAPF_COMMIT> \
  --fjsp-commit <FULL_FJSP_COMMIT> \
  --num-jobs 10 \
  --num-machines 6 \
  --num-agv 4 \
  --total-operation-count 50 \
  --episode-cap 1000 \
  --seed-role teacher_planning
```

v2 目录额外包含 `attempt_bundle_ref.json`，绑定 bundle、accepted index、run、
manifest 和 Teacher group hash。失败 attempt 不得删除或与 accepted attempt 混合。

## ModelArtifact

artifact 目录必须先包含：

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
```

创建 `artifact.json`：

```bash
DECISION_ARTIFACT_DIR=/absolute/path/to/artifacts \
docker compose --profile artifact -f docker-compose.train.yaml run --rm \
  decision-artifact-validator build-artifact-manifest \
  /training/artifacts/model-v1 \
  --code-commit <git-commit> \
  --container-digest <image-digest>
```

验证 artifact：

```bash
DECISION_ARTIFACT_DIR=/absolute/path/to/artifacts \
docker compose --profile artifact -f docker-compose.train.yaml run --rm \
  decision-artifact-validator validate-artifact \
  /training/artifacts/model-v1
```

`estimator_passed` 及之后的 promotion status 必须在 `evaluation.json` 中包含相应
Gate 的 `true` 证据。固化后的任一文件发生变化都会导致校验失败。

## 暂不执行

以下工作等待 clean provenance、Teacher smoke Data/Label Gate 通过：

- action-value/ranking network；
- BNN residual 与 calibration；
- MCTS policy/value distillation；
- offline RL 和因果修正。
