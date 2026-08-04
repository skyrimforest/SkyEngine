# 机器故障 Scope 选择器独立验证

日期：2026-08-03

状态：

- Infrastructure Gate：`PASSED`；
- Value Gate：`NOT_PASSED`；
- scope-only 路线：停止；
- 不允许使用本验证集重调阈值。

## 冻结规则

开发集：Fattahi `mfjs01`、Brandimarte `mk01`。

```text
if single_reassignment_eligible and repair_scope_size >= 18:
    single_operation_reassignment
else:
    wait_for_repair
```

验证集：Fattahi `mfjs02`、Kacem `k2`，maze/random，seeds 0-4，
low/medium/high，共 20 cases、60 units。

Brandimarte `mk02` 曾被预注册，但在任何 treatment terminal outcome 运行前，
因 `maze/seed-2` 的 clean baseline 在 1500 和 3000 steps 均不能完成而整体排除。
替换过程和理由见验证协议。

## Infrastructure Gate

| 检查 | 结果 |
|---|---:|
| branch point | 20/20 cases |
| runner errors | 0 |
| selected completion | 60/60 |
| wait completion | 60/60 |
| selected invariants | 60/60 |
| 开发实例混入 | 0 |
| manifest dirty | false |

实验 commit：

```text
b8a4b7a074477ec68bf1d2eecd61c0bf641015a0
```

## 主结果

验证集 scope 范围：

```text
Fattahi mfjs02: 4-5
Kacem k2:      2-10
frozen threshold: 18
```

因此规则在 60/60 units 全部选择等待：

| 指标 | 结果 |
|---|---:|
| 单工序改派选择数 | 0 |
| 等待选择数 | 60 |
| Mean improvement | 0.00 |
| 95% cluster-bootstrap CI | [0.00, 0.00] |
| Win / Tie / Loss | 0 / 60 / 0 |

Value Gate 因以下条件失败：

- mean improvement 不大于 0；
- CI 下界不大于 0；
- intervention rate 为 0，低于 20%。

## 固定改派诊断

该诊断不用于重调选择器，只用于区分“动作无价值”和“scope 规则外推失败”。

| 比较 | Mean | 95% CI | Win / Tie / Loss |
|---|---:|---:|---:|
| 固定改单工序 vs 等待 | +7.03 | [-7.82, 22.43] | 33 / 4 / 23 |
| Fattahi | +4.27 | [-18.13, 29.00] | 17 / 0 / 13 |
| Kacem | +9.80 | [-9.10, 28.73] | 16 / 4 / 10 |
| low duration | +15.60 | [-0.90, 32.70] | 14 / 2 / 4 |
| medium duration | +9.05 | [-8.40, 27.40] | 11 / 1 / 8 |
| high duration | -3.55 | [-23.90, 16.80] | 8 / 1 / 11 |

固定改派仍有异质收益，但任何 CI 都未稳定大于 0。开发集上 scope 与收益的正
相关关系没有外推到新实例；scope 更可能是实例规模代理，不是可靠的端到端成本
特征。

## 图

- `figures/machine_scope_selector_validation.png`
- `figures/machine_scope_selector_validation.pdf`

左图显示全部验证 scope 位于阈值 18 以下；右图显示冻结选择器和固定改派诊断
效应。

## 证据哈希

```text
raw.json:
3e944fd55156e8b3f3d91b83e845c0464d4f1486d7db01084dfde2e8ae821ba9

raw.json.gz:
594cbdf8b24578a6b79643e60a9ae0293c3c139f3df13cd0e064ef00d36e7f91

raw_manifest.json:
3a5c944dc5dd0e90793060c5a2f6caaec29ded5b46cc55e00683ce5cabda925d

analysis.json:
e4f9c377099bdf5abaa9d4d3c1295d32d17528da43eb5572ce8a5f8a778de613
```

## 结论

这次独立验证否定的是：

> `repair_scope_size >= 18` 可以跨 FJSP 实例稳定选择改单工序动作。

它没有否定单工序改派动作本身。下一步回到具有物理含义的在线成本分解：

- 等待造成的阻塞传播；
- 候选机器完整未来承诺；
- AGV empty/loaded travel 与拥堵；
- 多后继 delay propagation；
- plan change 和 transport rebuild 成本。

新估计器不得在 `mfjs02/k2` 上调参与自证，必须保留第三组未见实例。
