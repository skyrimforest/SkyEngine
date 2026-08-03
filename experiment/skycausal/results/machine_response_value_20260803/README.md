# 机器故障事件专属动作首轮价值验证

状态：基础设施 Gate 通过；固定动作价值 Gate 未通过。

## 实验定义

- FJSP：Fattahi `mfjs01`、Brandimarte `mk01`；
- MAPF：maze、random；
- 5 seeds、low/medium/high 三档维修时长；
- 20 cases、60 paired units；
- 动作：等待维修、未取料物料源头等待、单工序改派、受影响 Job 局部重调度；
- 同一 branch point 使用共同外生随机数；
- 每个动作使用独立 env/coordinator 后恢复同一 snapshot；
- cluster bootstrap：`(family, topology, seed)`，20,000 次。

## Eligibility 与基础设施

| 动作 | Eligible | Completion |
|---|---:|---:|
| 等待维修 | 60/60 | 60/60 |
| 未取料物料源头等待 | 36/60 | 36/36 |
| 单工序改派 | 60/60 | 60/60 |
| 受影响 Job 局部重调度 | 60/60 | 60/60 |

- 四动作共同 eligible：36/60；
- 单工序改派与局部重调度共同 eligible：60/60；
- eligible outcome：216；
- 即时物理和终局运输不变量：216/216；
- runner errors：0；
- 所有 eligible 动作 completion：100%。

因此本轮基础设施 Gate 为 `PASSED`。

## 固定动作结果

正值表示表中前一个动作优于后一个动作。

| 比较 | Paired | Win/Tie/Loss | Mean improvement | Cluster bootstrap 95% CI |
|---|---:|---:|---:|---:|
| 源头等待 vs 等待维修 | 36 | 13/12/11 | -1.56 | [-11.16, 6.86] |
| 单工序改派 vs 等待维修 | 60 | 21/0/39 | -14.80 | [-34.82, 4.45] |
| 局部重调度 vs 等待维修 | 60 | 20/6/34 | -11.80 | [-27.30, 3.92] |
| 单工序改派 vs 局部重调度 | 60 | 26/16/18 | -3.00 | [-25.95, 18.33] |

没有固定非等待动作达到“均值为正且 CI 下界大于 0”，因此固定动作价值 Gate
为 `NOT_PASSED`。

## 事后上界

在每个 unit 事后选择 capped makespan 最小的 eligible 动作：

- 60 units 中，等待 32、源头等待 1、单工序改派 17、局部重调度 10；
- 28 win / 32 tie / 0 loss；
- mean improvement `+18.43` steps；
- cluster bootstrap 95% CI `[9.27, 28.57]`。

该 oracle 使用 terminal outcome，只表示动作异质性的上界，不能作为在线方法结果
或论文贡献。

## 解释边界

- 单工序改派在 Brandimarte 的描述性均值为 `+13.33`，在 Fattahi 为 `-42.93`；
- 局部重调度在 Brandimarte 为 `+1.90`，在 Fattahi 为 `-25.50`；
- 正向 subgroup 的 CI 仍跨 0。

因此下一步只验证基于 branch point 在线可见特征的简单选择规则，例如维修时长、
slack、影响范围、等待/改派估计差和计划变更成本。Causal、BNN、Offline RL 和
联合完全重调度继续阻塞。

## 复现信息

- SkyEngine commit：`a1ec96b7ed6899c8c5667a3fd461559059a44591`；
- manifest：`dirty=false`；
- FJSP image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`；
- raw SHA256：
  `d49fe8680bb99547afdfe4b244fc4f35157994ceca71a51b18f85da5c7705ceb`；
- deterministic gzip SHA256：
  `61abc2bc3a07ae4373beca088ed44b327ba2dd0d31fbacba7237bfc92232311e`；
- analysis SHA256：
  `d3b059f279148c9efdede5a09db0360cfedd52497ef1bffc5591e160c9197525`。

图：

- `figures/machine_response_value_screen.{png,pdf}`；
- `figures/machine_response_family_effects.{png,pdf}`。
