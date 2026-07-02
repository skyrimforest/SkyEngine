# 0701 `_diff_and_emit` 升级计划

> 范围：升级 `sim_server.py:302-371` 的 `_diff_and_emit` —— 从「内联两维 if-else」演进为「可扩展的 Rule 注册表」，事件信封对齐已定稿的 canonical schema。
>
> 关联：
> - **契约权威**：`/data1/home/wuhao/project/grouppro/skyengine/docs/explore/0701日志更新.md`（canonical schema 定稿，本文 §一/§四/§6.2 落实其 §1.3 stream 信封、§4.2 category 表、§6.2 Rule 模板）
> - 实现位置：`sim_server.py:302-371`（`_diff_and_emit`）、`sim_server.py:290-300`（`_emit_event`）、`sim_server.py:544-563`（`_build_frame`）、`sim_server.py:644`（episode 终止判定）
> - 契约背景：`explore/0627帧计算调研.md`（第三节 diff 机制现状、第四节纯跃迁原则、第 6.4 扩展点；已被 0701日志更新 §八 取代为定稿，本文仍引用其哲学论证）
> - 下游消费：前端 `monitor.pushSimEvent` → `monitor.eventQueue[]`（**lossy 映射**，见 §四注）
>
> 日期：2026-07-01（初稿）；2026-07-01 修订（对齐 0701日志更新定稿）

---

## 0. 一句话结论

`_diff_and_emit` 现在能跑，但**写死了两个维度、四种事件、无信封规范、无容错**，再加任何规则都要侵入这个函数。升级核心做两件事：

1. **结构**：把「按维度比对 → 产事件」拆成**独立的 Rule**，主函数退化为「调度器 + 信封封装器」。
2. **语义**：把现有 4 种事件升级到 canonical stream 信封（`step` / `category` / `type` / `level` / `title` / `message` / `payload`），并补齐 lifecycle / job / op / agv / risk 五类新事件，使容器化 engine 产出的事件 type 集合与 0701日志更新 §4.1 表对齐。

**升级原则**：纯跃迁判定优先（无阈值、无计数、无时序），`deadline_risk` 是唯一允许引入阈值规则的例外，单独成层、单独配置开关。

**与 0701日志更新的关系**：本文是 0701日志更新 §五「容器化 engine 侧升级方向」的**详细实现方案**。0701日志更新给出**契约**（事件 shape、category 词表、Rule 添加规范），本文给出**实现**（函数拆分、Rule 清单、Phase 拆分、测试验证）。两文档耦合阅读。

---

## 一、现状盘点

### 1.1 当前实现（`sim_server.py:302-371`）

```python
def _diff_and_emit(self, frame: dict):
    prev = self._prev_frame
    if prev is None:                       # 首帧建立基线
        self._prev_frame = frame
        return
    # 维度 1：机器 current_op 跃迁（3 条分支）
    prev_ops = {m["id"]: _op_key(m["current_op"]) for m in prev["machines"]}
    for m in frame["machines"]:
        # None→key / key→None / key≠key 三种跃迁
        ...
    # 维度 2：active_transfers.task_id 集合差（新/消失）
    prev_tasks = {t["task_id"] for t in prev["active_transfers"]}
    ...
    self._prev_frame = frame
```

产出事件类型：`machine_start_op` / `machine_idle` / `transfer_started` / `transfer_completed`。

另有 `sim_started` 在订阅时补发（`sim_server.py:254-259`），不走 diff。

### 1.2 问题清单

| # | 问题 | 影响 | 优先级 |
|---|------|------|--------|
| P1 | **维度写死在函数体**，加规则要改主流程 | 扩展成本高，违反 0701日志更新 §五「架构已铺好」意图 | 高 |
| P2 | **信封缺字段**：无 `category` / `title` / `payload` / `step` | 不符合 canonical stream 信封（0701 §1.3），前端无法按 category 聚合，归档时 RunData.events 字段残缺 | 高 |
| P3 | **零容错**：任一维度抛异常（frame 缺字段、`m["id"]` KeyError）整个 diff 中断，后续维度全部跳过 | 单点故障，事件流静默丢失 | 高 |
| P4 | **维度覆盖不足**：lifecycle（episode 完成/截断）、`job.is_completed` 跃迁、op 完成、AGV active/idle、deadline 风险都没有事件 | 与 0701日志更新 §4.1 type 集合不对齐，分析侧只能从 state 流自行重算关键节点 | 中 |
| P5 | **消息硬编码中文**，格式化散落在各分支 | 文案改一处改多处；i18n 无从下手 | 低 |
| P6 | **无去重/合批**：同一步多台机器同时开始 op → 连发 N 条 `machine_start_op`，事件面板被淹没 | 体验问题，非正确性问题 | 低 |
| P7 | **lifecycle 事件无统一出口**：`sim_started` 靠订阅补发，未来的 `episode_completed`/`episode_truncated` 散落在 `_run_loop` 里直接构造 | 生命周期事件绕过 `_emit_envelope`，信封 shape 无法保证一致 | 中 |

---

## 二、升级目标（验收标准）

1. **结构**：新增事件类型 = 新增一个 Rule 函数 + 注册一行，**主函数不再被修改**。
2. **信封**：所有事件（含 lifecycle）输出**统一** shape（见 §四），严格对齐 0701日志更新 §1.3 stream 信封。
3. **容错**：单条 Rule 抛异常被捕获并降级为一条 `system/diff_rule_error` warning 事件，不影响其他 Rule 与主循环。
4. **覆盖**：补齐 §五列出的全部 type，使容器化 engine 产出的 type 集合与 0701日志更新 §4.1 表**通路 B 列**逐项对齐：
   - `op_finished` / `job_completed` / `agv_state` 三类**纯跃迁**事件
   - `deadline_risk` 作为**阈值规则**单独引入并标注其特殊性
   - `episode_completed` / `episode_truncated` 作为 lifecycle 事件统一走 `_emit_envelope`
5. **性能**：单步 diff 耗时不显著上升（当前 frame 量级机器/AGV 各十以内，规则线性扫描可接受，不需要增量索引）。
6. **可观测**：diff 内部异常、规则命中数应可追踪（`print` 即可，与现有 `[sim_server]` 日志风格一致）。

**非目标**（与 0701日志更新 §7.2 排除项一致）：
- 不重写 `_build_frame`，frame schema 保持不变（Rule 只读 frame）
- 不改 SSE 传输机制（仍是 `("event", {...})` 元组广播）
- 不引入第三方规则引擎库
- **不在本次升级内做 episode 落盘**（RunData.events 累积是独立议题，见 0701日志更新 §7.1 item 4，本文 §九开放问题 2）

---

## 三、架构设计：Rule 注册表

### 3.1 抽象边界

把「比对什么 → 产什么事件」封装为 **DiffRule**，主函数只负责：

```python
def _diff_and_emit(self, frame):
    prev = self._prev_frame
    ctx = {"step": self.step, "timestamp": frame.get("timestamp", f"T+{self.step}s")}
    try:
        if prev is None:
            self._emit_envelope(_lifecycle_event("sim_started_step0", ...))  # 可选
            self._prev_frame = frame
            return
        for rule in self._diff_rules:
            try:
                for ev in rule(prev, frame, ctx):
                    self._emit_envelope(ev)
            except Exception as e:
                self._emit_envelope({
                    "category": "system", "type": "diff_rule_error",
                    "level": "warning", "title": "事件规则异常",
                    "message": f"{rule.__name__}: {e}",
                })
                print(f"[sim_server] diff rule {rule.__name__} 异常: {e}", flush=True)
    finally:
        self._prev_frame = frame   # 关键不变量：异常不污染基线滚动
```

每个 Rule 是一个**纯函数** `(prev_frame, cur_frame, ctx) -> Iterator[Event]`，无副作用、不直接广播。`ctx` 携带 `step` / `timestamp` 等上下文，避免 Rule 反复从 frame 里挖。

### 3.2 注册方式

**列表装配**（推荐，顺序可控）：

```python
self._diff_rules = [
    machine_op_rule,        # R1
    transfer_rule,          # R2
    op_finish_rule,         # R4
    job_completion_rule,    # R3
    agv_state_rule,         # R5
    deadline_risk_rule,     # R6（阈值，可选开关）
]
```

**规则求值顺序 = 列表顺序**，事件产出时序可预期（同一 step 内先发细粒度 op 完成，再发粗粒度 job 完成，符合因果时序），便于前端排序与归档去重。

> 注：lifecycle 事件（`sim_started` / `episode_completed` / `episode_truncated`）**不走 `_diff_rules` 列表**，因为它们的触发条件不是 frame 间 diff，而是订阅时机 / `_run_loop` 的 terminations。但它们**统一通过 `_emit_envelope` 出口**（见 §五 R7），保证信封 shape 一致 —— 这是 P7 的解法。

### 3.3 与 `_emit_event` 的关系

`_emit_event`（`sim_server.py:290-300`）升级为 `_emit_envelope`，承担三件事：
1. **信封归一化**：把 Rule 产出的「半成品事件」（至少含 `type` + `message`）补齐为 canonical stream 信封（缺省填 `step` / `timestamp` / `category` / `level` / `title`）。
2. **订阅广播**：保持现有 `self._broadcast(self._events_subs, ...)` 行为。
3. **空订阅短路**：`if not self._events_subs: return` 保留。

`_emit_envelope` 同时是 lifecycle 事件的出口（§五 R7），确保**所有**事件信封同形。

---

## 四、事件信封升级（落实 0701日志更新 §1.3）

### 4.1 Canonical stream 信封（定稿，逐字段对齐）

```jsonc
{
  "step": 42,
  "timestamp": "T+42s",
  "category": "machine_op",        // 必填：统一分类（0701 §4.2）
  "type": "machine_start_op",      // 必填：引擎相关业务名
  "level": "info",                 // 必填：info / success / warning / error
  "title": "M3 开始加工",           // 必填：≤20 字短标题
  "message": "M3 开始 Job2-Op1",   // 可选：详细描述
  "payload": {                     // 可选：结构化业务字段
    "machine_id": 3, "job_id": 2, "op_id": 1
  }
}
```

字段定义**严格服从** 0701日志更新 §1.3，本文不另立标准。如有歧义以 0701日志更新为准。

### 4.2 旧字段映射（向后兼容）

| 旧字段 | 新字段 | 说明 |
|--------|--------|------|
| `timestamp` | `timestamp` | 保留 |
| — | `step` | **新增**，从 `self.step` 取，不再从 timestamp 反解 |
| `type` | `type` | 保留，作为引擎相关细分类 |
| — | `category` | **新增**，按 §4.3 映射 |
| — | `title` | **新增**，从 message 抽短句 |
| `message` | `message` | 保留为详细描述 |
| `level` | `level` | 保留，补齐 warning / error 两档 |
| — | `payload` | **新增**，结构化业务字段 |

### 4.3 category 词汇表（服从 0701日志更新 §4.2）

| category | 覆盖的 type | level 默认值 |
|----------|-------------|--------------|
| `lifecycle` | `sim_started` / `episode_completed`（新）/ `episode_truncated`（新） | info / success / warning |
| `machine_op` | `machine_start_op` / `machine_idle` / `op_finished`（新） | info / success |
| `transfer` | `transfer_started` / `transfer_completed` | info / success |
| `job` | `job_completed`（新）/ `job_released`（候选） | success |
| `agv` | `agv_state`（新）/ `agv_assigned`（候选） | info |
| `risk` | `deadline_risk`（新，阈值类） | warning |
| `system` | `diff_rule_error`（新，规则异常降级） | warning |
| `narrative` | `narrative` | —（StaticFactory 专用，**容器化不产**） |

> `narrative` 是 StaticFactory 剧本的兜底分类，容器化 engine 永不产出（0701日志更新 §6.3 对齐原则：容器化不应有叙事事件）。本表列出仅为完整性。

### 4.4 前端 lossy 映射（重要约束）

前端 `monitor.pushSimEvent` 后存入 `eventQueue[]` 的内部表示是**有损映射**（0701日志更新 §1.3）：

```jsonc
{ "id": <number>, "timestamp": "..", "idx": 42, "type": "..", "level": "..", "message": ".." }
```

**`category` / `title` / `payload` 在前端目前被丢弃**。含义：
- engine 侧升级**必须**产出完整信封（含 category/title/payload），否则归档与未来前端聚合都缺数据
- 但前端短期内**不会**消费这些字段，只是兜底存住
- 当容器化升级落地、前端需要按 category 聚合时，再扩 `pushSimEvent` 字段（0701日志更新 §4.2 明确「前端滞后」）

**结论**：engine 侧**不能**因为前端目前丢字段就不发完整信封。信封是契约，前端丢弃是前端的暂时简化。

---

## 五、规则清单（现有 + 新增）

### 5.1 现有规则（迁移，行为不变）

#### R1 `machine_op_rule` — 机器 op 状态机
- **比对字段**：`machines[].current_op` 经 `_op_key` 归约为 `(job_id, op_id)`（保留现有「忽略 step_done 等动态字段」的逻辑，这是**正确**的设计，不能丢）。
- **事件**：
  - `None → (j,o)`：`machine_start_op`（"M{id} 开始 Job{j}-Op{o}"）
  - `(j,o) → None`：`machine_idle`（"M{id} 完成加工，进入空闲"）
  - `(j,o) → (j',o')` 且不同：`machine_start_op`（"M{id} 切换至 Job{j'}-Op{o'}"）
- **category**：`machine_op`
- **payload**：`{machine_id, job_id, op_id, prev_job_id?, prev_op_id?}`

#### R2 `transfer_rule` — transfer 集合差
- **比对字段**：`active_transfers[].task_id` 对称差。
- **事件**：
  - 新增 task_id：`transfer_started`（level=info）
  - 消失 task_id：`transfer_completed`（level=success）
- **category**：`transfer`
- **payload**：`{task_id, job_id, op_id, source?, destination?}`

### 5.2 新增规则（按 0701日志更新 §4.2 扩展点）

#### R3 `job_completion_rule` — Job 完成跃迁 ⭐
- **比对字段**：`jobs[].is_completed`（bool）。
- **事件**：`False → True` 产 `job_completed`（"Job{j} 全部 Op 完成"，level=success）。
- **category**：`job`
- **payload**：`{job_id, completion_time, op_count}`
- **依据**：frame 已含 `jobs[].is_completed` / `completion_time`（`sim_server.py:538-539`），无需 engine 改造。
- **注意**：与 R1 的 `machine_idle` 可能同一步并发（最后一道 op 完成触发两个事件），**这是正确的**，前端按 category 聚合即可区分。

#### R4 `op_finish_rule` — 单道 Op 完成跃迁
- **比对字段**：`jobs[].ops[].status`，关注 `PROCESSING/ASSIGNED → FINISHED` 跃迁。
- **事件**：`op_finished`（"Job{j}-Op{o} 完成"，level=success）。
- **category**：`machine_op`
- **payload**：`{job_id, op_id, machine_id, finish_process_at}`
- **与 R1 的关系**：R1 关注机器视角（机器空闲下来），R4 关注工件视角（这道工序做完了）。两者视角不同，**都保留**。如果担心冗余，可在前端做去重，但 engine 侧两个事件都发。
- **复杂度提示**：op 列表每个 job 可能十几道，全量比对 O(Σops)。当前规模可接受；若 frame 变大，可缓存 `prev_ops_status: {(job_id,op_id): status}` 增量比对。

#### R5 `agv_state_rule` — AGV 活动状态跃迁
- **比对字段**：`grid_state.is_active[]`（bool）。
- **事件**：
  - `False → True`：`agv_state`（"AGV-{i} 开始执行任务"，level=info）
  - `True → False`：`agv_state`（"AGV-{i} 进入空闲"，level=info）
- **category**：`agv`
- **payload**：`{agv_index, from_active, to_active}`
- **依据**：`is_active` 在 frame 已有（`sim_server.py:549`），无需 engine 改造。
- **注意**：`is_active` 来自 `agv.current_task is not None`，**位置移动但无任务** 不会触发（这是正确的语义，避免 AGV 移动过程中狂发事件）。

#### R6 `deadline_risk_rule` — 交期风险预警 ⚠️（唯一阈值规则）
- **比对字段**：`jobs[].due`（int，步数）vs `self.step`。
- **事件**：当某 job **未完成** 且 `step >= due * α`（α 建议取 0.8）时产 `deadline_risk`（"Job{j} 接近交期，剩余 {due-step} 步"，level=warning）。
- **category**：`risk`
- **payload**：`{job_id, due, step, remaining, risk_ratio}`
- **特殊性**（必须单独标注）：
  1. 这是**首个非纯跃迁**的判定 —— 不依赖 prev/cur 的 diff，只看 cur 与阈值。
  2. **去重必需**：同一 job 不能每步都发，需维护 `self._risk_emitted: set[job_id]`，每个 job 在一个 episode 内只发一次。
  3. **降级路径**：job 在风险触发前完成，则从 `_risk_emitted` 移除（允许下个 episode 复用，但 episode 间要 reset）。
- **设计权衡**：是否引入 R6 是本次升级的**唯一争议点**。建议**作为可选规则**（配置开关 `enable_deadline_risk`），默认开，但允许 close。理由：0627 §4 / 0701日志更新 §五强调「events 流是无损语义跃迁的有损压缩」，R6 破坏了这条 purity，但其业务价值（预警）明确。引入它意味着 events 流从此**不再是纯跃迁**，需在文档中明确这一让步（0701日志更新 §6.2「新增任何阈值规则需在文档登记」）。

### 5.3 Lifecycle 事件（R7，非 diff 规则，统一走 `_emit_envelope`）

lifecycle 事件**不走 `_diff_rules` 列表**（触发条件不是 frame diff），但**统一通过 `_emit_envelope` 出口**保证信封 shape 一致。

| type | 触发条件 | level | category | 当前实现位置 | 升级后 |
|------|----------|-------|----------|--------------|--------|
| `sim_started` | 订阅时补发（`sim_server.py:254-259`） | info | `lifecycle` | 订阅逻辑内直接构造 dict | 改为调 `_emit_envelope` |
| `episode_completed` | `_run_loop` 检测 `terminations.get("job_done")`（`sim_server.py:644`） | success | `lifecycle` | **未实现** | `_run_loop` 终止分支调 `_emit_envelope` |
| `episode_truncated` | `_run_loop` 检测 `self.step >= self.max_steps` 且非 job_done | warning | `lifecycle` | **未实现** | 同上 |

**实现要点**：在 `_run_loop` 的终止分支（`sim_server.py:644`）拆出两个子分支：
```python
if terminations.get("job_done"):
    self._emit_envelope({category:"lifecycle", type:"episode_completed", level:"success", ...})
elif self.step >= self.max_steps:
    self._emit_envelope({category:"lifecycle", type:"episode_truncated", level:"warning", ...})
```

> 这是本文对 0701日志更新 §4.1 lifecycle 三类事件的**完整落地**。`sim_started` 保持订阅补发，不进 diff。

### 5.4 暂不实现的规则（留作扩展位）

| 候选 | 依赖 | category | 备注 |
|------|------|----------|------|
| `machine_fail` | engine 暴露机器故障态 | `machine_op` | 当前 status 只有 WORKING/IDLE，需 engine 侧先加状态 |
| `agv_block` | engine 暴露 AGV 阻塞/死锁检测 | `agv` | 需 mapf 侧上报 |
| `queue_overflow` | 阈值规则 | `risk` | 机器 queue_length 超阈值，与 R6 同类，先看 R6 落地效果再决定 |
| `job_released` | `jobs[].release` 步到达 | `job` | 纯跃迁（按 step 比对 release），低优先级 |
| `agv_assigned` | AGV 分配任务 | `agv` | 与 R5 可能重叠，需评估 |

---

## 六、Rule 添加规范（落实 0701日志更新 §6.2）

### 6.1 Rule 模板（canonical）

新增 Rule 按此模板：

```python
def <name>_rule(prev, cur, ctx):
    # 1. .get() 容忍字段缺失
    prev_X = { ... for x in prev.get("<field>", []) }
    for x in cur.get("<field>", []):
        # 2. 跃迁判定（纯状态机/集合差）
        if <transition>:
            # 3. yield 半成品事件（信封由 _emit_envelope 补齐）
            yield {
                "category": "<cat>",
                "type": "<业务名>",
                "level": "<info|success|warning|error>",
                "title": "<≤20字>",
                "message": "<详细>",
                "payload": { ... },  # 可选
            }

# 注册（列表装配，顺序即求值顺序）
self._diff_rules = [..., <name>_rule]
```

### 6.2 约束清单（服从 0701日志更新 §6.2）

| # | 约束 | 说明 |
|---|------|------|
| C1 | **纯跃迁优先** | 能写成 prev/cur diff 的，绝不引入阈值/计数/时序 |
| C2 | **阈值规则单独标注** | 若必须引入阈值（如 R6），需配置开关 + 去重机制 + 在 0701日志更新 §4.2 category 表登记 |
| C3 | **绝不直接广播** | Rule 只 yield，`_emit_envelope` 统一发 |
| C4 | **字段缺失容忍** | 用 `.get()`，不假设 frame 完整 |
| C5 | **绝不污染 `_prev_frame` 滚动** | 异常会被调度器捕获，基线滚动放 `finally` |
| C6 | **payload 字段不强统一** | 按 category+type 解析，允许 Rule 特化 |
| C7 | **type 同步登记** | 新增 type 同步登记到 0701日志更新 §4.2 category 表 + StaticFactory 侧 `eventIconMap`（通路 A↔B 对齐原则见 0701 §6.3） |
| C8 | **信封完整** | 即使前端目前 lossy 丢弃 category/title/payload，engine 也必须产出完整信封（§4.4） |

---

## 七、健壮性与性能

### 7.1 容错（解决 P3）

```python
for rule in self._diff_rules:
    try:
        for ev in rule(prev, cur, ctx):
            self._emit_envelope(ev)
    except Exception as e:
        self._emit_envelope({
            "category": "system", "type": "diff_rule_error",
            "level": "warning", "title": "事件规则异常",
            "message": f"{rule.__name__}: {e}",
        })
        print(f"[sim_server] diff rule {rule.__name__} 异常: {e}", flush=True)
```

关键：**规则异常绝不污染 `_prev_frame` 滚动**（见 §7.3）。

### 7.2 字段缺失容忍

每个 Rule 内部用 `.get()` + 默认值，不假设 frame 完整。例如 `prev.get("machines", [])` 而非 `prev["machines"]`。这已经在现有代码里部分做到（`prev.get("machines", [])`），升级时统一规范。

### 7.3 `_prev_frame` 滚动时机（关键不变量）

**无论规则是否抛异常，`self._prev_frame = frame` 必须执行。** 实现方式：把滚动放在 `finally`（§3.1 已示）。否则下一步会用「未成功处理过的 prev」做 diff，可能误触发或漏触发。

### 7.4 性能

- 当前 frame 量级：机器 ≤ 10、AGV ≤ 10、jobs ≤ 几十、ops/job ≤ 十几。所有规则线性扫描，单步 diff 总成本可忽略（相比 `coordinator.decide` 的网络往返 0.x 秒）。
- **不需要**增量索引、不需要缓存 op 状态字典。如果未来 frame 量级上千，再考虑给 R4 加 `{(job_id,op_id): status}` 增量缓存。
- **不要**过早优化：当前每步 diff 耗时估计 < 1ms，远低于 0.5s 的步间隔。

### 7.5 去重与合批（解决 P6，低优先级）

- **R6 deadline_risk** 必须去重（§5.2 R6 已述），用 `self._risk_emitted` 集合。
- **R1 多机同时开始 op**：当前每台各发一条，**暂不合批**。若前端反馈噪声大，再加「同 step 同 category 合并为一条 summary 事件」的逻辑（属于 `_emit_envelope` 的后处理层，不污染 Rule）。
- 合批的边界：合批会破坏「一条事件 = 一个语义跃迁」的不变量，**默认关闭**，作为前端体验优化项。

---

## 八、实施分阶段

每个 Phase 独立可验证、独立可回滚。

### Phase 1：结构重构（行为不变）
**目标**：拆 Rule、引入 ctx、保持产出的事件类型和数量与现状逐字节一致。

1. 新增 ctx（dict）：`{step, timestamp}`。
2. 把 R1（machine_op）、R2（transfer）从函数体抽成两个独立函数，签名 `(prev, cur, ctx) -> Iterator[dict]`。
3. 主函数改为「列表装配 + 循环调用 + try/except 降级」。
4. `_prev_frame` 滚动放 `finally`。
5. **验证**：跑一个完整 episode，对比升级前后 events 流，要求**完全一致**（含时序、message 文本、level）。
6. 此阶段**不改信封**（仍产出 `{timestamp, type, message, level}`），隔离变量。

### Phase 2：信封升级（向前兼容增量）
**目标**：事件加 `step` / `category` / `title` / `payload` 字段，旧字段保留。

1. 实现 `_emit_envelope`，承担信封归一化。
2. 给 R1/R2 的每条事件补 `category` / `title` / `payload`。
3. 把订阅补发的 `sim_started` 改为调 `_emit_envelope`（信封补齐 category=lifecycle）。
4. **验证**：旧前端（只读 message/level/type）行为不变；新字段可用但暂不强制消费。

### Phase 3：新增纯跃迁规则（R3/R4/R5）+ lifecycle（R7 部分）
**目标**：补齐 job/op/agv 三类跃迁事件 + episode 终止 lifecycle 事件。

1. 新增 `job_completion_rule`（R3）、`op_finish_rule`（R4）、`agv_state_rule`（R5）。
2. 加入规则列表，**顺序**：machine_op → transfer → op_finish → job_completion → agv_state。
3. 在 `_run_loop` 终止分支（`sim_server.py:644`）拆 job_done vs step 上限，分别发 `episode_completed` / `episode_truncated`，统一走 `_emit_envelope`。
4. **验证**：每类事件至少在测试 episode 中触发一次；检查与 R1/R2 的并发是否如预期；lifecycle 事件信封 shape 与 diff 事件一致。

### Phase 4：阈值规则（R6，可选）
**目标**：引入 `deadline_risk_rule` 作为唯一阈值规则。

1. 加配置开关 `enable_deadline_risk`（默认 True）。
2. 实现 `self._risk_emitted` 去重集合，episode reset 时清空。
3. **文档**：在 0701日志更新 §4.2 category 表确认 `risk/deadline_risk` 已登记。
4. **验证**：构造接近交期的 episode，确认只发一次；job 提前完成后重置可复触发。

### Phase 5：健壮性收尾
1. 给所有规则加 `.get()` 默认值（§7.2）。
2. 规则异常降级为 `system/diff_rule_error` 事件（§7.1）。
3. 确认 `_prev_frame` 滚动在 `finally`（§7.3）。

**Phase 1-2 必做，Phase 3 强烈建议，Phase 4-5 视前端反馈。** 与 0701日志更新 §5.5 一致。

---

## 九、测试验证

### 9.1 单元层（Rule 级）
每个 Rule 写一个测试函数，输入 `prev` / `cur` 两个 frame dict，断言产出的事件列表。重点用例：
- R1：None→key / key→None / key→key(同) / key→key(异) / current_op 缺字段
- R2：新 task / 消失 task / 同步多新多消失 / task_id 重复（异常容错）
- R3：单 job 完成 / 同步多 job 完成 / 已完成 job 不重复触发
- R4：单 op 完成 / 末 op 完成（应同时触发 R3）
- R5：AGV 激活 / AGV 空闲 / 位置变但 active 不变（不发）
- R6：跨 0.8 阈值发一次 / 完成后清空可复触发 / 已发过的不重发
- R7：job_done 触发 `episode_completed` / step 上限触发 `episode_truncated` / 两者互斥

### 9.2 集成层（episode 级）
- 跑完整 episode，dump 全量 events 流，人工核对关键节点（首 op、各 job 完成、episode 终止）是否齐全且无噪声。
- 对比升级前后 events 总数：Phase 1 应完全相等；Phase 3 应多于现状（多了 R3/R4/R5 + lifecycle）。
- 注入异常（手动让某 Rule 抛异常），确认主循环不中断、`_prev_frame` 仍滚动、降级 `system/diff_rule_error` 事件已发。

### 9.3 性能层
- 单步 diff 耗时打点（`time.perf_counter()` 包住 `_diff_and_emit`），确认 < 1ms 量级。

### 9.4 契约对齐层（与 0701日志更新 §1.3 校验）
- dump 出的 events 流逐条校验：必填字段（step / timestamp / category / type / level / title）齐全。
- category 值是否都在 §4.3 词表内。
- 每条事件能否被前端 `pushSimEvent` lossy 映射后存入 `eventQueue[]`（即至少 `type/level/message/step` 字段在）。

---

## 十、风险与开放问题

### 10.1 风险

| 风险 | 缓解 |
|------|------|
| Phase 1 重构引入行为偏差（事件时序/文案变化） | Phase 1 必须做 events 流 diff 对比，逐字节校验 |
| R4 op_finish 与 R1 machine_idle 信息冗余，前端困惑 | 文档明确「机器视角 vs 工件视角」，前端按 category 分流；必要时前端做关联去重 |
| R6 破坏纯跃迁原则，后续阈值规则 proliferate | R6 单独标注、单独配置开关；新增任何阈值规则需在 0701日志更新 §4.2 登记（C2），防止 events 流退化为阈值告警流 |
| payload schema 未严格定义，各 Rule 自由发挥 | §四给出建议字段，但允许 Rule 特化；前端按 category + type 解析，不强求 payload 统一（C6） |
| 前端 lossy 映射丢失 category/title/payload，engine 升级后短期看不到效果 | 这是 0701日志更新明确的前端滞后策略（§4.2、§4.4），engine 仍必须发完整信封（C8），为前端后续升级铺路 |

### 10.2 开放问题（待定）

1. ~~生命周期事件归口~~ —— **已收敛**：lifecycle 事件不走 diff 规则，但统一走 `_emit_envelope`（§5.3 R7）。`sim_started` 保持订阅补发；`episode_completed`/`episode_truncated` 在 `_run_loop` 终止分支产出。
2. ~~事件归档衔接~~ —— **明确不在本次范围**：RunData.events 累积落盘是独立议题（0701日志更新 §7.1 item 4），本次只保证信封 shape 可被未来归档直接塞入 RunData.events。容器化通路 episode 结束落盘留作后续 issue。
3. **StaticFactory 对齐**：0701日志更新 §6.3 已定原则 —— 通路 A↔B 共享 shape 不共享 type 集合。容器化新增的 R3/R5 type（`job_completed`/`agv_state`）**不强制** StaticFactory 同步。StaticFactory 的 `eventIconMap` 是否补这些 type 的图标，由前端自行决定。
4. **`_risk_emitted` 的 episode 边界**：reset 时清空已明确，但 pause/resume 期间是否清空？倾向：pause 不清空（episode 未结束），reset 清空。

---

## 十一、速查：关键改动位置

| 改动 | 文件:行 | 说明 |
|------|---------|------|
| 主函数重构 | `sim_server.py:302-371` | 拆为「调度器 + 规则列表 + finally 滚动」 |
| 信封封装 | `sim_server.py:290-300` | `_emit_event` → `_emit_envelope`，补 step/category/title/payload |
| 新增规则函数 | `sim_server.py`（同文件，紧邻主函数） | R3/R4/R5/R6 四个函数 |
| lifecycle 事件出口 | `sim_server.py:254-259`（订阅）、`sim_server.py:644`（终止） | 改为统一调 `_emit_envelope` |
| 规则列表装配 | `sim_server.__init__` 或首次 diff 前 | `self._diff_rules = [...]` |
| `_risk_emitted` 状态 | `sim_server.reset()` | episode 间清空 |
| `_prev_frame` 滚动 | `_diff_and_emit` 末尾 | 放 `finally` |
| 配置开关 | `create(config)` | `enable_deadline_risk` 透传 |

---

## 附：与上游文档的对应关系

| 上游章节 | 本文档落实处 |
|----------|--------------|
| 0701日志更新 §1.3 stream 信封 | §四 信封升级（逐字段对齐） |
| 0701日志更新 §4.1 type 词表 | §五 规则清单（R1-R7 完整覆盖通路 B 列） |
| 0701日志更新 §4.2 category 词表 | §4.3 category 表（服从） |
| 0701日志更新 §五 升级方向 | 本文全文（详细实现方案） |
| 0701日志更新 §6.2 Rule 添加规范 | §六 Rule 模板 + C1-C8 约束清单 |
| 0701日志更新 §6.3 通路 A↔B 对齐原则 | §10.2 开放问题 3 |
| 0701日志更新 §7.1 item 4 归档 | §10.2 开放问题 2（明确不在本次范围） |
| 0627帧计算调研 §3.1 现状 | §一 现状盘点 |
| 0627帧计算调研 §4 纯跃迁哲学 | §0 升级原则、§5.2 R6 让步标注 |
| 0627帧计算调研 §6.4 扩展点 | §5.2 R3-R6 |

> 0627 系列设计已被 0701日志更新 §八 取代为定稿。本文引用 0627 仅作哲学论证（纯跃迁原则），契约层以 0701日志更新为准。
