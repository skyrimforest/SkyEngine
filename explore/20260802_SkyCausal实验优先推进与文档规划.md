# SkyCausal 实验优先推进与文档规划

> 状态：执行依据
> 核心原则：先验证核心研究命题，再完善论文叙事和公式。
> 适用范围：SkyEngine、SkyEngine-FJSP、SkyEngine-MAPF 及论文项目目录。

> 2026-08-03 更新：动态恢复主线已改为“异质动态事件 + 事件专属动作”。本文
> 第 19 节和
> `explore/20260803_异质动态事件与专属干预动作_设计文档.md`
> 是当前执行依据；前文与通用恢复等级冲突的内容仅保留为历史演进记录。

## 1. 当前判断

当前项目处于“系统预验证完成，核心论文命题尚未验证”的阶段。

2026-08-02 checkpoint：Gate 0 的两段 pickup/delivery 语义和决策审计已
完成；B0 zero-transfer 与 B1 static BFS-aware 的 63-pair multiscale
comparison 得到稳定正结果。该结果支持 static coupling value，但尚未验证
B3 executed route-feedback repair，因此核心 SkyCausal 命题仍未通过。

已经完成：

- 修复坐标、碰撞语义、共享 dock、终止性和 probe 隔离问题；
- 接入 Rolling LaCAM、Adaptive LaCAM 和 PIBT；
- 完成单一 FJSP 实例、10 张地图、3 个 seed 的路由预验证；
- 建立 PyTorch 干预预测和 counterfactual probe 数据管线；
- 生成首轮实验图和预验证报告。

尚未完成：

- 证明路径执行反馈会改变机器选择或工序排序；
- 证明这种跨层反馈能稳定降低真实终端 makespan；
- 证明 learned query gate 在线优于固定阈值；
- 识别终端 makespan 上的因果干预效应；
- 验证多 FJSP、不同 AGV 数量、OOD 和动态扰动；
- 验证 CBQ-IQL、CVaR 或其他 RL 方法的必要性和收益。

因此，当前论文源码只能视为研究设计草稿。除明确标注的 prevalidation 外，不得把计划中的方法写成已经验证的贡献。

本文取代 `research/20260802_下一阶段推进计划.md` 作为后续执行顺序和实验门禁的主依据。旧计划保留为历史设计记录，其中已经完成的系统修复和路由预验证不重复执行。

## 2. 不可违反的推进原则

### 2.1 效果优先

先回答以下问题，再投入公式推导：

1. FJSP 与 MAPF 的闭环反馈是否真实存在优化价值？
2. 何种状态下昂贵路径查询值得执行？
3. learned policy 是否比简单阈值更好？
4. 因果建模是否比普通预测带来额外收益？
5. 序列预算是否复杂到必须使用 RL？

如果前一问题没有正面证据，不自动进入后一阶段。

### 2.2 反证优先

每个核心假设必须同时设计支持实验和反证条件。不能只选择容易显示提升的地图、seed 或 baseline。

### 2.3 强基线优先

任何 learned method 必须先超过对应的简单策略：

- learned routing 必须比较 A*、PIBT、LaCAM、LaCAM* 和高质量 oracle；
- learned query gate 必须比较 never、always、periodic 和固定阈值；
- causal estimator 必须比较 outcome regression、IPW 和 DR；
- RL 必须比较 myopic utility、knapsack 和监督策略。

### 2.4 终端指标优先

主要结论使用真实终端 makespan 和完成率。轨迹长度、局部 transport delay 和 classifier accuracy 只能作为中间诊断指标。

### 2.5 失败结果保留

超时、无解、未完成 episode、负收益 query 和失败 seed 必须保留在结果中，不得静默删除。

## 3. 证据成熟度分级

| 等级 | 含义 | 可进入的文档 |
|---|---|---|
| E0 | 设想或文献启发，无实现 | 调研、规划 |
| E1 | 已实现，只有静态检查 | 演进记录 |
| E2 | smoke test 或单 case 通过 | 演进记录、调试报告 |
| E3 | 固定小规模预验证，有原始日志 | 预验证报告、论文 appendix 草稿 |
| E4 | 多实例、多 seed、强基线完成 | 论文结果候选 |
| E5 | 统计检验、消融、OOD 和复现完成 | 论文主结果 |
| E6 | 独立复跑或外部复现 | 最终投稿证据 |

写作规则：

- Introduction 中的事实性动机至少需要 E3；
- Results 中的主结论至少需要 E4；
- Abstract、Contribution 和 Conclusion 的定量宣称至少需要 E5；
- E0 至 E2 的内容必须使用 proposed、planned 或 preliminary 等限定语。

## 4. 文档体系与职责

### 4.1 工程演进记录

文件：

- `explore/20260802_SkyCausal演进记录.md`

职责：

- 记录错误修正、行为变化和新增能力；
- 记录关键测试、实验和 commit；
- 说明兼容性、指标口径和遗留问题；
- 不承担方法论论证。

更新时机：

- 每次改变环境语义、solver 行为或数据格式后；
- 每次完成可复现实验后；
- 每次里程碑 commit 后。

### 4.2 实验优先主规划

文件：

- `explore/20260802_SkyCausal实验优先推进与文档规划.md`

职责：

- 定义阶段门禁、停止条件和优先级；
- 管理论文允许宣称的边界；
- 维护下一阶段的执行顺序；
- 当核心假设改变时更新。

### 4.3 实验复现说明

文件：

- `experiment/skycausal/README.md`

职责：

- 给出环境、镜像、数据目录和运行命令；
- 说明输入、输出和随机 seed；
- 记录 checkpoint 和 figure 的生成方法；
- 不讨论研究结论。

### 4.4 单项实验协议

建议目录：

```text
experiment/skycausal/protocols/
  G1_coupling_value.md
  G2_online_query_gate.md
  G3_causal_identification.md
  G4_budgeted_policy.md
  G5_robustness_ood.md
```

每份协议必须在运行实验前冻结，至少包含：

- 研究问题和可证伪假设；
- 数据集、地图、seed 和资源预算；
- baseline 和 ablation；
- 主指标和次指标；
- 失败 episode 处理；
- 统计检验；
- Gate 通过和失败条件；
- 预期输出文件。

### 4.5 单项实验报告

项目级报告放在：

- `research/`

命名：

```text
YYYYMMDD_<Gate编号>_<主题>实验报告.md
```

报告必须包含：

- 协议版本和代码 commit；
- 环境与镜像 digest；
- 原始数据路径；
- 完成和失败样本数量；
- 主表、图、统计检验；
- 支持和不支持的结论；
- 异常、偏差和下一步。

### 4.6 Claim-Evidence Matrix

计划文件：

- `research/SkyCausal_Claim_Evidence_Matrix.md`

每条论文 claim 维护：

| Claim ID | 论文主张 | 证据等级 | 实验 | 指标 | 结果文件 | 状态 |
|---|---|---:|---|---|---|---|

状态只允许：

- `PLANNED`
- `RUNNING`
- `SUPPORTED`
- `REFUTED`
- `INCONCLUSIVE`

论文中的每个主要定量结论必须能映射到一个 `SUPPORTED` Claim ID。

### 4.7 论文源码

文件：

- `论文/article_skycausal_v2.tex`

当前定位：

- 研究问题和实验协议草稿；
- 路由 prevalidation 的临时承载；
- 不是完成论文。

更新门禁：

- Gate 1 通过后，才能确定 Introduction 的核心问题；
- Gate 2 通过后，才能写 learned query policy 的结果；
- Gate 3 通过后，才能把 causal 写为实证贡献；
- Gate 4 通过后，才能把 RL 写为方法贡献；
- Gate 5 通过后，才能定稿 Abstract、Contribution 和 Conclusion。

## 5. Gate 0：系统正确性与可复现性

### 目标

保证后续差异来自算法，而不是坐标、碰撞、随机 seed、超时或指标错误。

### 当前状态

运输语义和指标口径已修正；run manifest、image digest 和 deterministic
replay 尚未完全冻结。

### 剩余任务

1. [done] 修复负 transport 指标并拆分 empty/loaded 时间；
2. [done] 结构化 solver timeout、无解、执行偏差和系统异常；
3. [partial] 固化 FJSP、MAPF 和日志数据 schema；
4. [pending] 为每个正式 run 输出完整 manifest 和 image digest；
5. [done] 顺序同 seed 重跑的决策、运输 audit、最终 metrics 和路径统计一致；
   wall-clock/runtime 排除在确定性比较外。

### 必须新增的 run manifest

```json
{
  "experiment_id": "G1_coupling_v1",
  "git_commits": {
    "SkyEngine": "...",
    "SkyEngine-FJSP": "...",
    "SkyEngine-MAPF": "..."
  },
  "docker_images": {},
  "fjsp_instance": "...",
  "map_instance": "...",
  "seed": 42,
  "solver_config": {},
  "metric_schema_version": "v1"
}
```

### 通过条件

- 核心生命周期测试全部通过；
- 关键 case 同 seed 重跑结果一致；
- 所有失败都有结构化状态码；
- 主指标能从 event log 重新计算；
- 不再依赖负值 transport 指标解释结果。

### 允许写入论文的内容

只允许写 simulator、solver interface 和 reproducibility setup，不允许写算法优越性。

## 6. Gate 1：核心耦合价值反证实验

这是下一阶段最高优先级。它决定 SkyCausal 是否值得继续作为 FJSP-MAPF 联合优化论文。

### 核心问题

路径执行反馈是否会改变机器选择、工序顺序或车辆分配，并最终降低真实 makespan？

### 可证伪假设

`H1`：在存在瓶颈和路径竞争时，基于静态距离形成的生产决策不是最优；引入已执行或预测的 MAPF 成本后，调度器会选择不同的机器或工序顺序，并降低终端 makespan。

### 方法组

| ID | 方法 | 路径模型 | 是否允许生产重调度 |
|---|---|---|---|
| B0 | Zero-Transfer FJSP | 生产层忽略运输，执行层显式 MAPF | 否 |
| B1 | Static BFS-Aware FJSP | 静态 BFS + 显式 MAPF | 初始调度时允许 |
| B2 | Conflict-Aware FJSP | 历史/预测运输时间 | 初始调度时允许 |
| B3 | Route-Feedback Repair | MAPF 执行反馈 | 仅修复未开始工序 |
| B4 | Joint Rolling Repair | MAPF 执行反馈 | 机器、顺序、AGV 联合修复 |
| O1 | High-Budget Oracle | 高预算 MAPF + CP-SAT/LNS | 允许 |

### 必做 ablation

- 只修改 AGV assignment；
- 只修改 operation sequence；
- 只修改 machine assignment；
- 同时修改三者；
- 使用静态距离替代冲突感知距离；
- 移除 dock congestion 特征。

### 第一轮实例矩阵

- FJSP：至少 3 个 family；
- 规模：小、中、大至少各 1 档；
- 地图：open、single bottleneck、maze 各至少 3 张；
- AGV：2、4、8；
- 任务波次：低、中、高同步；
- 每个 condition：至少 10 paired seeds。

第一轮可以从小矩阵开始，但最终 Gate 1 报告不得只使用 `J10P5M6`。

### 主指标

- terminal makespan；
- episode completion rate；
- 改变 machine assignment 的工序比例；
- 改变 operation order 的机器比例；
- 改变 AGV assignment 的任务比例；
- machine starvation time；
- MAPF query wall-clock；
- timeout 和 infeasible rate。

### 机制诊断

- 路径冲突是否造成材料晚到；
- 材料晚到是否造成机器 starvation；
- starvation 是否落在生产 critical path；
- 调度变化是否真正避开上述机制。

### 统计方案

- 同一 FJSP、地图、seed 做 paired comparison；
- 报告 mean、median、P90、P95；
- paired bootstrap 95% CI；
- Wilcoxon 或 paired permutation test；
- 同时报告 effect size；
- 未完成 episode 保留并使用预注册 cap。

### Gate 1 通过条件

以下条件应同时满足：

1. B3 或 B4 相对最强 fixed-schedule baseline 有稳定正收益；
2. paired makespan 改善的 95% CI 不跨 0；
3. median makespan 至少改善 5%，或在相同 makespan 下显著减少失败；
4. 至少两个 FJSP family 和两类地图上方向一致；
5. 至少 10% 的 paired cases 发生生产层决策变化；
6. 改善能通过 starvation 或 critical-path 机制解释。

### Gate 1 失败处理

如果路径反馈不改变生产决策，或变化不改善终端 makespan：

- 停止把“联合 FJSP-MAPF 调度”作为核心贡献；
- 将工作收缩为预算化 MAPF 查询或工厂路由系统论文；
- 不继续投入因果 FJSP 重调度和 CBQ-IQL。

### 交付物

- `protocols/G1_coupling_value.md`
- 多实例原始 logs 和 paired result table；
- machine/sequence change heatmap；
- starvation mediation 图；
- `research/YYYYMMDD_G1_耦合价值实验报告.md`
- Claim-Evidence Matrix 更新。

## 7. Gate 2：在线 Learned Query Gate

### 前置条件

Gate 1 已证明高质量 MAPF 查询或 repair 能改变终端结果。

### 核心问题

能否减少昂贵查询，同时保持完成率和 makespan？

### 当前模型问题

现有 MLP 仅预测轨迹 refinement outcome：

- validation accuracy 80.0%；
- 多数类基线约 77%；
- recall 37.5%；
- 尚未预测终端 makespan 收益；
- 尚未在线执行。

该结果不足以支撑 learned policy claim。

### Baseline

- Never query；
- Always query；
- Periodic query；
- 40-step threshold；
- uncertainty threshold；
- myopic expected benefit / cost；
- outcome oracle；
- learned gate。

### Learned gate 第一版

决策输入：

- 当前路由和生产状态；
- 预测 benefit probability；
- benefit P10/P50/P90；
- query cost；
- remaining budget；
- OOD uncertainty。

保守执行规则：

1. P10 benefit 大于 0；
2. P50 benefit / cost 超过阈值；
3. remaining budget 足够；
4. OOD 时回退固定 threshold。

### 在线评估

每个策略必须在真实环境中执行，而不是只比较 classification metrics。

主指标：

- terminal makespan；
- completion rate；
- query count；
- query wall-clock；
- 每次 query 的 terminal value；
- budget violation；
- P90/P95 decision latency。

### Gate 2 通过条件

Learned gate 至少满足一个非支配条件：

- completion 和 makespan 不劣于 40-step threshold，同时 query time 降低至少 30%；
- query budget 相同时，makespan 显著优于固定 threshold；
- 在多个 budget 下形成稳定更优 Pareto frontier。

同时要求：

- calibration 和 selective risk 可解释；
- OOD fallback 有效；
- 结果在未见 FJSP 和地图上成立。

### Gate 2 失败处理

- 保留固定阈值作为系统方法；
- 分析预测目标是否应从轨迹长度改为 terminal value；
- 在没有在线收益前，不升级到 RL。

## 8. Gate 3：因果识别

### 前置条件

Gate 2 已形成清晰的干预动作和终端 outcome。

### 核心问题

因果效应估计是否比普通预测更准确地选择有价值干预？

### 干预单位

完整系统状态，而不是独立 AGV 或 job。

### 数据设计

- 在学生访问状态上随机化 query/repair；
- 记录已知 propensity；
- 对关键 checkpoint 保存完整 simulator snapshot；
- 使用 common random numbers 执行 paired counterfactual；
- outcome 使用 terminal makespan、completion 和 starvation；
- 轨迹缩短量只作为 mediator。

### 方法对比

- Naive outcome regression；
- propensity weighting；
- AIPW/DR learner；
- causal forest；
- Bayesian causal model；
- 无 causal graph 的同容量 predictor。

### 指标

- ATE bias；
- CATE/PEHE；
- effect-sign accuracy；
- interval coverage；
- calibration；
- effective sample size；
- downstream policy value。

### Gate 3 通过条件

- DR 或 Bayesian causal model 在 paired ground truth 上显著降低 effect error；
- effect interval 覆盖率合理；
- causal ranking 带来的在线 policy value 高于普通 predictor；
- overlap 和 positivity 诊断通过。

### Gate 3 失败处理

- 删除 causal 作为方法贡献；
- 保留随机化实验设计和预测门控；
- 论文题目不再使用 Causal。

## 9. Gate 4：是否需要 RL

### 触发条件

只有同时满足以下条件才进入 RL：

1. query budget 跨多个 decision epoch 分配；
2. 当前 query 会明显改变未来状态分布；
3. myopic benefit/cost 或 knapsack 策略存在系统性后悔；
4. 有足够覆盖度的离线 transition 数据。

### 先做的非 RL baseline

- myopic expected utility；
- dynamic threshold；
- finite-horizon knapsack；
- model predictive budget allocation；
- beam search over intervention candidates。

### RL 候选

- IQL；
- constraint-conditioned IQL；
- quantile IQL/IQN；
- conservative distributional critic；
- 最终才考虑 CBQ-IQL。

### RL 评估

- 与相同 encoder 的监督策略比较；
- 与相同 budget 的 myopic/knapsack 比较；
- 检查 OOD actions、Q overestimation 和 budget violation；
- 报告 mean、P90/P95 和 CVaR makespan。

### Gate 4 通过条件

- 在至少三个 budget 水平上形成非支配改进；
- 尾部风险改善不是由均值大幅退化换取；
- offline evaluation 与 online rollout 方向一致；
- 多 seed 训练方差可接受。

### Gate 4 失败处理

不为了论文术语保留 RL。使用更简单且证据更强的监督或优化策略。

## 10. Gate 5：鲁棒性、OOD 与动态扰动

### 维度

- 未见 FJSP family 和规模；
- 未见地图 topology；
- AGV 数量变化；
- bottleneck 强度变化；
- 动态障碍；
- 机器故障；
- 插单；
- 随机加工时间；
- MAPF solver 替换；
- compute budget shift。

### 主问题

- 方法是否只记住某类迷宫？
- learned trigger 是否在 congestion mechanism 改变时失效？
- causal structure是否真的提供机制泛化？
- safe fallback 是否能控制失败率？

### Gate 5 通过条件

- 主结论在主要 OOD 维度上方向一致；
- 失败率和 budget violation 不显著恶化；
- 提供 calibration/OOD detection 和 fallback；
- 至少两个 MAPF backend 验证 solver dependence。

## 11. Gate 6：论文成稿

### 前置条件

至少 Gate 1、Gate 2 和 Gate 5 通过。是否保留 Causal 和 RL 取决于 Gate 3、Gate 4。

### 论文结构按证据倒推

1. 先冻结主结果表和 Claim-Evidence Matrix；
2. 根据真实胜出的方法确定题目；
3. 根据 ablation 确定贡献点；
4. 根据机制分析写 Introduction；
5. 根据最终实现补方法和公式；
6. 最后写 Abstract、Conclusion 和 Related Work positioning。

### 公式推进规则

公式不是当前主任务。只有以下内容稳定后再推导：

- state、action 和 budget 定义不再变化；
- online policy 已验证；
- causal estimator 确实保留；
- risk objective 确实带来收益。

未实现或未验证的公式不得为了完整性留在最终稿。

### 主论文最小结果包

表格：

- 多实例主结果；
- budget Pareto；
- causal estimation；
- OOD/robustness；
- ablation；
- runtime 和失败率。

图片：

- 方法框架；
- compute-quality Pareto；
- paired makespan 分布；
- intervention benefit calibration；
- starvation/critical-path mechanism；
- OOD degradation；
- tail-risk curve；
- case study。

## 12. 标准实验目录

后续新实验按以下结构保存：

```text
experiment/skycausal/runs/<experiment_id>/
  protocol_snapshot.md
  manifest.json
  config.yaml
  episodes.csv
  queries.jsonl
  events.jsonl
  summary.json
  statistical_tests.json
  figures/
  README.md
```

要求：

- 原始结果只追加，不人工编辑；
- summary 和 figure 必须由脚本生成；
- 报告引用相对路径和 experiment ID；
- 重跑使用新 experiment ID，不覆盖旧 evidence；
- 大文件如不能入 Git，必须记录 checksum 和存储位置。

## 13. 每轮执行与文档更新流程

### 实验前

1. 创建 experiment ID；
2. 冻结 protocol；
3. 写明 hypothesis 和 falsification condition；
4. 固定 baseline、seed、budget 和 metrics；
5. 提交 protocol commit。

### 实验中

1. 原始日志持续落盘；
2. 失败状态结构化记录；
3. 不根据中途结果修改主指标；
4. 若发现系统 bug，停止该批实验；
5. 修复后使用新 experiment ID 重跑。

### 实验后

1. 运行统一分析脚本；
2. 核对 episode 数和失败分母；
3. 生成统计检验和图；
4. 更新单项实验报告；
5. 更新 Claim-Evidence Matrix；
6. 更新 `SkyCausal演进记录.md`；
7. 只有 Gate 通过后才更新论文 claim；
8. 提交 results/docs commit。

## 14. Commit 约定

推荐拆分：

- `fix:` 环境或语义错误；
- `feat:` 新求解器、网络或数据能力；
- `test:` 回归与复现实验；
- `exp:` 冻结实验配置和结果；
- `docs:` 报告、演进记录和 Claim-Evidence 更新。

每个里程碑 commit 应在演进记录中写明：

- commit hash；
- 行为变化；
- 验证命令；
- 实验是否需要重跑；
- 旧结果是否失效。

未经验证的代码可提交，但不能与验证结果放在同一 claim 中。

## 15. 当前 Claim-Evidence 初始表

| Claim | 当前证据 | 等级 | 状态 | 下一步 |
|---|---|---:|---|---|
| Local A* 在当前迷宫中存在活锁 | 10 maps × 3 seeds | E3 | SUPPORTED | 扩展其他地图 |
| Joint LaCAM 提高路由执行完成率 | 30 paired episodes | E3 | SUPPORTED | 多 FJSP/AGV |
| Adaptive refinement 存在成本收益 trade-off | 103 queries | E3 | SUPPORTED | budget ablation |
| 静态运输代价会改变生产决策并改善 makespan | 63 paired episodes，两拓扑、两规模 | E4 candidate | SUPPORTED | 独立 FJSP family |
| 路径反馈会改变生产决策 | 无直接实验 | E0 | PLANNED | Gate 1 |
| Learned gate 在线优于阈值 | 只有离线预测 | E1 | PLANNED | Gate 2 |
| Causal estimator 优于预测模型 | 无终端效应实验 | E0 | PLANNED | Gate 3 |
| RL 优于 myopic budget policy | 未实现 | E0 | PLANNED | Gate 4 |
| 方法可跨机制泛化 | 无系统 OOD | E0 | PLANNED | Gate 5 |

## 16. 立即执行顺序

### P0：停止扩写未经验证的论文结论

- 保留论文作为设计草稿；
- 未通过 Gate 的方法统一标记为 proposed；
- 不继续润色 Abstract 和 Conclusion。

### P1：完成 Gate 0 剩余项

- 加入 run manifest 和 metric schema version；
- 做 deterministic replay 检查。

### P2：实现 Gate 1 route-feedback 闭环

- [done] B0/B1 fixed-schedule static coupling；
- 增加 B2 conflict prediction 与 B3 route-feedback repair；
- [done] 记录 initial machine、sequence、AGV decision change；
- 记录每次 repair 的 decision diff；
- 建立 starvation 和 critical-path event；
- 使用独立 FJSP family、4/8 AGV 做小矩阵反证；
- 小矩阵有正信号后再扩展完整实验。

### P3：根据 Gate 1 决策

- 通过：进入 online query gate；
- 部分通过：缩小 claim 和适用场景；
- 失败：转向预算 MAPF 系统，不继续 causal FJSP 主线。

## 17. 最终完成定义

项目可以进入正式投稿写作，仅当：

- 每个主 claim 有 Claim ID 和 E4 以上证据；
- 主实验可由 manifest 一键复跑；
- 失败 episode、timeout 和负结果完整；
- 至少一个强 optimization baseline 和一个强 learning baseline；
- learned method 有在线端到端收益；
- OOD、消融和统计检验完成；
- 论文数字全部由脚本从 immutable logs 生成；
- 题目、方法名和贡献点与真实胜出的方法一致。

在此之前，所有论文内容都属于研究草稿，而不是已成立结论。

## 18. 柔性制造痛点调研后的路线修订提案

> 状态：`历史提案，已由第 19 节的事件专属动作路线取代`
> 依据：`research/20260802_柔性制造实际问题与SkyCausal科研机会调研.md`
> 约束：本节在用户审核前只作为 TODO，不启动大规模实现，不修改论文题目和
> Contribution。

### 18.1 对当前路线的新判断

当前 63-pair 结果已经证明：

- 生产层忽略运输成本会产生显著损失；
- static BFS-aware machine assignment 在两类拓扑、两个规模上稳定改善
  terminal makespan；
- 生产、AGV 和路径执行之间存在值得研究的真实耦合。

但它也提出一个反证：

> 如果简单 static BFS 已能获得约 30% 改善，那么“是否追加一次昂贵 MAPF
> query”未必足以单独支撑主论文；必须证明动态扰动、执行偏差或尾部风险下，
> 不同恢复范围之间存在 static policy 无法解决的状态依赖 trade-off。

因此建议不放弃 B3，而是调整其学术角色：

- B3 不再被视为最终主线本身；
- B3 route repair 是分层恢复动作中的最低一层；
- 主问题从“何时查询 MAPF”升级为“何时干预、干预哪一层、干预多大范围”；
- SkyCausal 暂不改名，只有扰动级联验证和恢复策略价值验证通过后才评估是否升级为
  `SkyCausal-R`。

### 18.2 候选主问题

候选问题定义：

> 在机器、AGV、路网和加工时长等扰动下，系统应选择不干预、路径修复、
> AGV 重分配、局部排程修复还是联合重调度，才能在有限计算和计划调整预算下
> 改善交付、尾部风险和恢复稳定性？

候选恢复等级：

后续面向人的文档统一写“恢复等级 0-4”。历史结果中的 `U0-U3` 只作为兼容
标签，不进入新报告标题和正文。

完整规则见 `explore/20260802_科研阶段与恢复动作命名规范.md`。

| 恢复等级 | 动作 | 前沿对应术语 | 当前基础 | 需要补齐 |
|---|---|---|---|---|
| 0 | 不追加恢复 | no-response / neglect | 已有 | 标准化事件后自然恢复 |
| 1 | MAPF 路径修复 | route repair / replanning | 已有 rolling client | 冻结作用域和计算成本 |
| 2 | AGV 重分配 | transport reassignment | 已有 assigner | 只改车辆、不改生产的 repair API |
| 3 | 局部排程修复 | schedule repair / partial rescheduling | 部分已有 | 剩余问题、冻结已执行决策 |
| 4 | 联合完全重调度 | full / joint rescheduling | 急单路径中部分已有 | 在线 FJSP 计划修订链与通用接口 |

研究重点不是让 learned policy 直接选择动作，而是先反证：

1. 恢复等级 0-4 是否在不同状态各有优势；
2. 是否存在一个简单固定动作支配所有状态；
3. 恢复收益是否超过 compute cost 和 schedule nervousness；
4. 跨层恢复是否确实阻断了可观测的级联路径。

### 18.3 范围控制

第一阶段只使用当前系统已支持、机制清晰的三类扰动：

1. machine breakdown；
2. AGV breakdown；
3. temporary road blockage。

暂不同时并入：

- rush-order admission 和 due-date quotation；
- machine degradation / maintenance；
- quality rework；
- energy、人员和供应链。

加工时间随机性只用于尾部风险和 paired exogenous replay，不与前三类事件在首轮
全组合。急单、维护和质量保留为独立扩展课题。

### 18.4 新 Gate 与 TODO

#### 基础正确性验收

优先级：`P0`

- [x] 将 tardiness、TWT、OTD 纳入非 legacy 主指标；
- [x] 增加 resource/performance time-to-recover 和 cumulative loss；
- [x] 定义 schedule nervousness：
  changed operations、machine changes、start-time shift；
- [x] snapshot 包含 Python/NumPy RNG、事件队列、异常注入器和 solver cache；
- [x] 实现 `fork(state, intervention, exogenous_seed)` API；
- [x] 验证同状态、同外生事件、同动作的双分支严格一致；
- [x] 为正式 run 生成 commit、image digest、命令和 metric schema manifest。

通过条件：

- 无干预 twin rollout 的决策、事件、终端指标完全一致；
- 所有 recovery outcome 可由 event log 重算；
- 计划变化成本不再用单一 changed-count 近似。

验收结果：

- J10 maze、J10 random、J20 maze 三组 local A* twin replay 全部 exact；
- J10 maze + LG-LaCAM HTTP 的真实远端 cache rebuild/seek exact；
- 每组 action/event/terminal/full-trace hash 均逐对相同；
- resource outage area 均能由 event log 重算；
- 协议见
  `experiment/skycausal/protocols/R0_counterfactual_correctness.md`。

#### 扰动级联验证

优先级：`P0`

- [x] 为三类扰动定义 low/medium/high 强度；
- [x] 冻结事件时刻、持续时间和 paired exogenous seeds；
- [x] 绘制
  `disturbance -> resource/path delay -> material lateness -> starvation
  -> critical path -> tardiness/makespan` 事件链；
- [x] 比较恢复等级 0、1、2 和 3，不先加入 learning；
- [x] 分离直接损失、级联损失和恢复动作副作用；
- [x] 在 maze、random 两类拓扑复验；
- [x] 引入 Brandimarte 与 Fattahi 两个独立 FJSP benchmark family。

通过条件：

- 至少一种扰动下存在可重复的跨层级联；
- 单层路径修复不能解释全部终端损失；
- 恢复等级 2/3 至少一种相对恢复等级 1 有 CI 不跨 0 的终端收益。

停止条件：

- 若所有损失都能被恢复等级 1 的路径修复消除，则主线收缩为 resilient MAPF；
- 若生产层变化不能改善 terminal outcome，则不进入因果恢复策略。

验收结果：未通过

- 17 个有效主 case、540 个完成 episode；两组 LG-LaCAM 复核后共 564 个；
- machine、AGV、road 三类均观察到可审计级联；
- Road 等级 1-0：`+0.43` step，95% CI `[0.30, 0.57]`；
- AGV 等级 2-1：`-1.59` step，95% CI `[-3.05, -0.50]`；
- Machine 等级 3-2：`-8.89` step，95% CI `[-14.21, -4.08]`；
- Brandimarte/maze 有 3 个 reservation A* prioritized-plan failure；
- Fattahi 有 3 个 case 在冻结窗口找不到 loaded transport target；
- LG-LaCAM 复核方向一致：道路路径修复为正，运输重分配和局部排程修复为负。

结论：扰动级联成立，但当前“固定扩大恢复范围”假设被否定。恢复策略价值验证
不启动；先重新
设计有选择的恢复等级 2/3 proposal，并单独验证 adjustment cost、machine queue
congestion 和 material handoff 的收益条件。

路由存活性与兜底验证：`已通过基础设施验收`

- [x] 区分 local A* episode-cap 活锁与 reservation 显式 planning failure；
- [x] 修复 local A* 随机探索不包含动作 4；
- [x] reservation failure 后切 PIBT-style priority inheritance；
- [x] 目标/路网不变时保持 fallback，避免重复失败搜索；
- [x] local A* 无进展 12 步后由 liveness guard 接管；
- [x] 修复 task observation AGV 坐标慢一帧；
- [x] snapshot/restore 覆盖 guard 和 fallback 状态；
- [x] 原失败 seeds 1/2/4 及 36 个扰动分支均 terminal completion；
- [x] 验证 55/55 pickup/delivery、0 vertex conflict、0 edge swap。

该修订消除已知 solver error，但不改变恢复等级 2/3 的 paired 负收益，也不解除
恢复策略价值验证的门禁。协议见
`experiment/skycausal/protocols/R1A_routing_liveness.md`。

在线 FJSP 反事实前置项：动态激活基础设施已通过

- [x] 术语冻结为恢复等级 0-4；
- [x] 明确在线 FJSP 使用“初始计划、第 1 次修订、第 2 次修订……”；
- [x] 实现 `PlanRevision` 与 `ResidualFJSPProblem` schema；
- [x] 实现统一 `OnlineFJSPGateway`；
- [x] 用 CP-SAT 验证任意时刻 residual rescheduling 和 fork replay；
- [x] 真实镜像 10/10 检查通过，初始计划 terminal completion；
- [x] 实现 buffered/assigned transport 的原子替换和 loaded transport 冻结；
- [x] 恢复等级 3 真实 CP-SAT 动态激活 23/23 检查通过；
- [x] 60 个 paired units 验证固定恢复等级 3 的 terminal value；
- [ ] 恢复等级 4 和 DE/PSO/DRL 扩展保持阻塞。

审批计划见
`explore/20260802_在线FJSP反事实架构_实施计划.md`。

#### 恢复策略价值验证

优先级：`P0`

- [x] 比较 no-response、always-route-repair 和 always-partial-repair；
- [ ] always-joint-rescheduling 因前一级价值 Gate 失败而阻塞；
- [ ] 增加 periodic、single-threshold 和 event-type rule；
- [ ] 实现可审计 multi-trigger baseline；
- [ ] 绘制 quality-compute-stability 三目标 Pareto；
- [ ] 检查是否存在简单策略支配全部状态；
- [ ] 报告 P50/P90/P95、CVaR、OTD 和 worst-group performance。

固定局部修复预验证：`已执行，未通过`

- 20 cases、60 paired units、240 disturbed episodes；
- activation、物料不变量和 completion 均为 100%；
- always-partial-repair 对 always-route-repair：
  `18W/6T/36L`；
- mean improvement `-15.78`，95% CI `[-32.38,0.68]`；
- Fattahi 和 low-severity 子组显著为负；
- 后验 realized-critical-path 子组方向为正但 CI 跨 0，不能作为在线规则。

因此恢复策略价值验证尚未通过。下一项仅允许比较故障持续时间、计划 slack、
影响范围和改派成本等简单在线阈值，不进入 uncertainty、causal 或 RL。

通过条件：

- 至少两个动作在不同状态区域分别占优；
- multi-trigger 优于 always-full 和 single-threshold；
- 收益在加入 nervousness 和 compute cost 后仍为正。

停止条件：

- 若固定阈值或 event-type rule 已达到相同 policy value，则不进入复杂模型。

#### 不确定性方法价值验证

优先级：`P1`，仅在恢复策略价值验证通过后启动。

- [ ] point MLP；
- [ ] quantile model；
- [ ] deep ensemble；
- [ ] MC Dropout；
- [ ] lightweight BNN；
- [ ] held-out FJSP、topology、AGV count 和 disturbance intensity；
- [ ] 比较 NLL、Brier、ECE、coverage、interval width 和在线 policy value。

保留 BNN 的条件：

- 校准和 OOD 至少一项稳定优于 ensemble；
- 保守回退能改善 terminal policy value；
- 收益不是单纯来自参数量增加。

#### 因果方法价值验证

优先级：`P1`，仅在恢复策略价值验证通过且 paired fork API 稳定后启动。

- [ ] 在决策状态随机化恢复等级 0-4，记录已知 propensity；
- [ ] 用同外生随机数 fork 得到 individual treatment effect ground truth；
- [ ] 比较 OR、IPW、AIPW/DR、causal forest 与普通 predictive gate；
- [ ] treatment unit 固定为完整系统决策时刻，不把 AGV/job 当独立样本；
- [ ] 检查 overlap、interference、delayed effect 和 censoring；
- [ ] 在 selection bias 和 OOD 下比较 CATE bias、PEHE 与 policy value。

保留 causal claim 的条件：

- DR/CATE 相对 outcome regression 有稳定增益；
- 估计收益能映射到真实 terminal outcome，而非只改善局部 delay；
- 改善机制可由 starvation 或 critical-path event 链解释。

#### 长期决策方法价值验证

优先级：`P2`，仅在因果方法价值验证通过后启动。

- [ ] fixed threshold；
- [ ] causal myopic utility；
- [ ] knapsack / dynamic programming；
- [ ] contextual bandit；
- [ ] conservative distributional offline RL；
- [ ] 固定动作集、训练数据和 compute/adjustment budget 比较。

进入 RL 的必要条件：

- 当前动作显著改变未来状态分布；
- 预算存在跨时刻机会成本；
- myopic 和 knapsack 无法达到 oracle policy value；
- offline support 足以覆盖关键动作。

不满足时停止 CBQ-IQL/Offline RL 主张。

### 18.5 与历史门禁的映射

| 历史门禁 | 当前名称 | 状态 |
|---|---|---|
| Gate 0 | 基础正确性验收 | passed |
| Gate 1 B0/B1 | 无扰动 static coupling sanity check | supported |
| Gate 1 B3 | 路径修复/局部排程修复 | tested, not passed |
| Gate 2 query gate | 恢复策略价值验证 | always-partial tested, not passed |
| Gate 3 causal | 因果方法价值验证 | blocked |
| Gate 4 RL | 长期决策方法价值验证 | blocked |
| Gate 5 OOD | 后续方法的共同要求 | pending |

当前优先顺序调整为：

1. 基础正确性验收：保证反事实 fork 和工业指标正确；
2. 扰动级联验证：已证明多源扰动存在级联，但固定恢复等级 2/3 有负收益；
3. 已实现保守恢复等级 3 并完成 fixed-action value Gate，结果未通过；
4. 只验证简单在线 trigger baseline，稳定正收益前不扩大动作范围；
5. 再决定是否保留 uncertainty、causal 和 RL。

### 18.6 审核时需要确认的决策

- [x] 是否同意把候选主问题从 MAPF query 升级为分层恢复动作选择；
- [x] 是否同意 B3 保留为路径修复/局部排程修复组件，而不再单独承担主论文全部创新；
- [x] 是否同意首轮只做 machine/AGV/road 三类扰动；
- [x] 是否同意把 tardiness、OTD、recovery 和 nervousness 提升为主指标；
- [x] 是否同意恢复策略价值验证未通过时停止 BNN、因果方法和强化学习；
- [ ] 是否需要在路线确认后再调整题目为 `SkyCausal-R`。

## 19. 四类动态事件主实验路线

> 状态：当前执行依据
>
> 完整动作、物理承诺和数据契约见
> `explore/20260803_异质动态事件与专属干预动作_设计文档.md`。

### 19.1 当前研究问题

研究对象不再是跨事件共享的恢复等级，而是：

> 面对机器故障、AGV 故障、道路阻塞和紧急订单，系统能否依据事件强度、
> 物理承诺和实时影响范围，选择事件专属动作及局部修复范围，从而改善真实终局
> 结果并控制计划变更成本？

统一维度：

1. 动态事件类型；
2. 事件强度或订单紧迫度；
3. 物理状态与不可撤销承诺；
4. 是否干预；
5. 事件专属动作；
6. 修复范围；
7. terminal outcome、nervousness 和 compute cost。

不得再把“路径修复、运输重分配、局部排程修复”机械地应用到每一种事件。

### 19.2 四类事件

| 事件 | 首轮专属动作 |
|---|---|
| 机器故障 | 等待维修；未取料物料源头等待；单工序改派；受影响 Job 局部重调度 |
| AGV 故障 | 原地等待；重分配未取料任务；安全位置载货交接；受影响运输邻域重排 |
| 道路阻塞 | 等待解除；单车局部绕行；多车协同重路由；受影响运输重分配 |
| 紧急订单 | 原计划尾部追加；利用 slack 保守插入；竞争资源局部插入；受影响 Job 联合局部重调度 |

动作编号只允许在同一事件内部排序。分析、图表和论文必须使用事件名和动作全称。

### 19.3 当前证据的重新归位

机器故障固定局部重调度预验证：

- 20 cases、60 paired units、240 个历史兼容分支 episode；
- 历史 level 0、1、2 的物理结果 60/60 完全一致；
- 有效论文 treatment 只有“等待维修并继续原计划”和“始终局部重调度”；
- 始终局部重调度为 18 胜、6 平、36 负；
- mean improvement `-15.78`，95% CI `[-32.38,0.68]`；
- 结论是固定局部重调度有害，不是“通用等级 3 无效”。

该结果支持“更大修复范围不一定更好”，但不支持任何自适应选择器已经有效。

### 19.4 紧急订单定位

紧急订单是需求侧动态事件，不是异常注入器中的物理故障。它与三类故障并列进入
主实验。

已有工程能力：

- 运行时批量插单接口；
- release、due、priority 和 request id；
- PSO + nearest 重规划；
- 插单阶段事件、优先级运输和工业指标；
- 可选的高优先级加工暂停。

进入 SkyCausal 主实验前仍需：

- 修复在线循环遗留的 `_drain_pending_inserts()` 调用；
- 将插单接入 CP-SAT `PlanRevision`，不限定为 PSO；
- 让 snapshot/fork 覆盖动态 Job、请求阶段和计划修订；
- 拆分尾部追加、slack 插入、局部插入和联合局部重调度；
- 默认关闭加工抢占，保持加工中工序不可撤销；
- 记录紧急订单 TWT/OTD 和普通订单受扰代价。

### 19.5 当前实施顺序

第一步：事件专属动作契约。

- 增加 `event_type`、`event_intensity`、`physical_state`；
- 增加 `response_action`、`response_scope` 和 eligibility mask；
- 保留旧 `recovery_level` 兼容读取；
- 分析器改按 `event_type + response_action` 分组。

第二步：机器故障最小价值闭环。

- 实现未取料物料留在源头等待；
- 实现单工序原子改派，并记录等待/改派在线成本；
- 复用现有等待维修和 CP-SAT 局部重调度；
- 在既有 branch points 上运行新的有效 action set。

第三步：紧急订单反事实闭环。

- 修复在线插单调用和非抢占默认语义；
- 接入 CP-SAT、计划修订账本和 snapshot/fork；
- 对四种插入动作完成端到端 smoke 和 paired replay。

第四步：AGV 和道路事件动作补齐。

- 对未取料、已载货和不可交接状态建立 eligibility；
- 分开单车绕行、多车协同重路由和运输重分配；
- 禁止不适用动作静默退化为空操作。

第五步：四类事件的固定动作与简单规则实验。

- 先分别运行单事件低/中/高强度矩阵；
- 比较固定动作、单阈值和可审计多触发规则；
- 不做四类事件的全组合；
- 不启动 learned selector。

### 19.6 新 Gate

基础设施 Gate：

- 每个事件有独立 action registry；
- 每个动作记录 eligibility 和不适用原因；
- 物理承诺 100% 通过；
- 同源 twin replay 一致；
- 每个动作至少一个真实 terminal smoke。

固定动作价值 Gate：

- 不存在作为论文 baseline 的纯空操作；
- 至少两个动作在不同状态区域分别占优；
- 终局收益和错误动作代价都可复算。

简单选择规则 Gate：

- 多触发规则优于最强固定动作；
- paired CI 不依赖单一 family 或 topology；
- 加入 nervousness 和 compute cost 后仍有正价值。

任一前置 Gate 未通过时，不进入 Causal、BNN、Offline RL、DE/PSO/DRL 扩展或
联合完全重调度。

### 19.7 近期交付物

1. 事件专属动作 schema 与 compatibility tests；
2. 机器故障四动作协议和小规模结果；
3. 紧急订单反事实基础设施验收协议；
4. 四类事件—动作兼容矩阵；
5. 物理承诺表；
6. 四类单事件主实验矩阵。
