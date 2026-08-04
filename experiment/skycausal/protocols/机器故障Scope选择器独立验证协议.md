# 机器故障 Scope 选择器独立验证协议

状态：已执行，Infrastructure Gate 通过，Value Gate 未通过

日期：2026-08-03

## 一、研究问题

仅使用机器故障发生时可见的 `repair_scope_size`，能否在等待维修和单工序改派
之间做出具有正端到端价值的选择？

## 二、开发集与冻结规则

开发集：

- Fattahi `mfjs01`；
- Brandimarte `mk01`；
- maze、random；
- seeds 0-4；
- 60 severity units。

开发集 leave-one-seed-out 显示，scope 单变量线性校准约为：

```text
predicted reassignment improvement
= -46.7528 + 2.70786 * repair_scope_size
```

零点为 `17.27`。为避免使用小数边界，冻结规则为：

```text
if single_reassignment_eligible and repair_scope_size >= 18:
    single_operation_reassignment
else:
    wait_for_repair
```

阈值冻结后不得根据验证结果修改。

## 三、独立验证集

验证实例：

- Fattahi `mfjs02`；
- Kacem `k2`。

其它配置保持：

- topology：maze、random；
- seeds：0-4；
- severity：low、medium、high；
- 预计 20 cases、60 units；
- AGV：4；
- episode cap：1500；
- CP-SAT 单 worker、固定 seed；
- nearest assigner；
- liveness-guard MAPF；
- 同 unit 使用共同外生随机数。

`mfjs01` 和 `mk01` 不得进入验证结果。

### 基础设施修订记录

最初预注册的第二个实例为 Brandimarte `mk02`。正式 outcome rollout 开始前的
eligibility-only 检查发现：

```text
mk02 / maze / seed-2
clean reference @ 1500 steps: incomplete
clean reference @ 3000 steps: incomplete
```

该检查未运行或查看 treatment terminal outcome。`mk02` 因 clean baseline
不满足 completion 前提被整体排除，不允许只删除失败 seed。

候选替换仅按 clean/eligibility 基础设施筛选。Kacem `k2` 在原 1500-step cap
下通过：

```text
2 topologies x 5 seeds = 10/10 clean references complete
10/10 cases found branch point
60/60 eligibility rows generated
```

因此第二个验证实例在 terminal rollout 前修订并重新冻结为 `k2`。阈值 18、
拓扑、seed、severity、AGV 数量和 episode cap 均未改变。

## 四、动作与 fallback

只运行：

1. `wait_for_repair`；
2. `single_operation_reassignment`。

如果改单工序改派不 eligible，选择器必须回退等待，并记录
`fallback_to_wait_due_to_ineligibility`。不得生成空操作改派。

## 五、特征与泄漏边界

策略唯一输入：

- `repair_scope_size`；
- `single_reassignment_eligible`。

禁止输入：

- family 名称；
- topology；
- seed；
- severity 文本；
- terminal makespan；
- no-event outcome；
- clean critical path；
- oracle 动作；
- 任何验证集 outcome。

severity 只通过事件产生的 scope 和 eligibility 间接影响决策，不直接作为策略
字段。

## 六、Infrastructure Gate

必须全部满足：

1. 20/20 cases 找到 branch point；
2. runner errors 为 0；
3. 所有 selected outcome completion 为 100%；
4. 所有即时物理和终局运输不变量通过；
5. 不含开发实例；
6. manifest `dirty=false`；
7. action selection 与冻结规则逐行一致。

## 七、Value Gate

主比较：

```text
scope selector
vs
wait_for_repair
```

cluster 为 `(family, topology, seed)`，三个 severity 同组 bootstrap，
20,000 次，seed `20260803`。

通过条件：

1. mean paired capped-makespan improvement `> 0`；
2. cluster-bootstrap 95% CI 下界 `> 0`；
3. selector completion 不低于等待；
4. 不能依赖单一 family 才为正；
5. 至少 20% units 实际选择改单工序改派。

## 八、停止条件

出现以下任一情况即停止，不扩展模型：

- 独立验证 CI 跨 0；
- 仅一个 family 获益，另一个稳定恶化；
- eligibility 覆盖不足；
- scope 规则退化为全等待或全改派；
- 发现开发实例混入。

未通过时不得用验证集重新调阈值。下一步应重新审查 branch point、动作定义或
成本特征，并使用第三组未见实例验证新规则。

## 九、验证结果

正式实验 commit：

```text
b8a4b7a074477ec68bf1d2eecd61c0bf641015a0
dirty=false
```

基础设施：

```text
20/20 cases found branch point
0 runner errors
60/60 selected outcomes complete
60/60 selected invariants passed
```

验证 scope：

```text
mfjs02: 4-5
k2:     2-10
```

冻结阈值 18 未覆盖任何验证 unit，选择器 60/60 回退为等待：

```text
mean improvement: 0.00
95% CI: [0.00, 0.00]
intervention rate: 0%
Value Gate: NOT_PASSED
```

固定改单工序诊断为：

```text
mean improvement: +7.03
95% CI: [-7.82, 22.43]
33 win / 4 tie / 23 loss
```

结论：scope-only 关系没有跨实例外推，且规则退化为全等待。按停止条件终止该
路线，不在 `mfjs02/k2` 上调阈值。固定动作仍有异质价值，后续估计器必须转向
等待阻塞传播、完整机器承诺、运输拥堵和计划变更成本，并使用第三组实例验证。
