# PosteriorExtractor 问题清单

> PosteriorExtractor 包含 pairwise 交叉特征 [n_idle, n_task, 8] 和 extra_features 透传。
> pairwise 是「工程化的评分表」，供规则式 Assigner 使用。

---

## ~~问题 1：normalize 是 batch-relative 的 min-max~~（已修复）

删除了 `normalize` 方法，`compute_pairwise` 直接返回 raw。`pair_features` 和 `raw_features` 指向同一个数组。`compute_cost_matrix` 内部也去掉了 normalize，直接对 raw 做加权求和（inf 用有限最大值替代）。

---

## ~~问题 2：compute_pairwise 复杂度 O(n_idle × n_task × n_agv)~~（已修复）

congestion 改为 task 级预计算。先遍历每个 task 统计目的地附近所有 AGV 数量（O(n_task × n_agv)），然后在内层循环直接查表赋值，排除自身。复杂度降为 O(n_task × n_agv + n_idle × n_task)。

---

## ~~问题 3：congestion 用 manhattan，competition 用 _distance~~（已修复）

congestion 预计算也改为 `self._distance()`，和 competition 口径一致。bfs 模式下两者都走 bfs 路径。

---

## 问题 4：starvation 只有 3 个值（暂不修）

区分度低（{0, 1.0, 1.5}），后续可考虑用更连续的表达。

---

## 问题 5：extract_posterior 空壳（暂不修）

Phase 2-3 扩展点，当前只透传 extra_features（永远为 None）。

---

## 问题 6：inf → depot 任务排最后（暂不修）

`compute_cost_matrix` 中 inf 用有限最大值替代，depot 任务代价最高但不会被屏蔽。
