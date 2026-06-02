# 专家网络蒸馏方案调研

> 目标：将启发式 Assigner 蒸馏为轻量专家网络，确保行为一致，并筛选互补性强的专家子集

---

## 1. 蒸馏方法选型

### 1.1 项目现状

当前 `distiller.py` 已实现三阶段蒸馏：
- **Phase 1 (80 epochs)**: 成对蒸馏，训练 pair_linear + pair_nonlinear，损失 MSE + Ranking Hinge
- **Phase 2 (40 epochs)**: 解冻上下文编码器 + 融合头，环境感知微调
- **Phase 3**: 一致性验证，计算 Spearman 相关性、分配一致率、权重偏差

现有教师权重配置：`coupling_hungarian`、`nearest`、`urgency`、`greedy`、`least_congestion`、`hungarian`、`adaptive_coupling` 等 7+ 种启发式。

### 1.2 推荐蒸馏方法

由于教师是**规则系统（输出连续分数）**，而非分类网络，经典 KL 散度蒸馏不适用。推荐方案：

| 方法 | 损失函数 | 适用场景 | 推荐度 |
|------|---------|---------|-------|
| **回归蒸馏** | `L = MSE(y_s, y_t) + λ·RankingHinge` | 基础方案，适合所有专家 | ★★★★★ |
| **关系蒸馏 (RKD)** | `L = Σ l_δ(ψ_T(t_i,t_j), ψ_S(s_i,s_j))` | 保序性要求高的场景 | ★★★★ |
| **特征蒸馏** | `L = ‖f_teacher - A(f_student)‖²` | 中间表示对齐 | ★★★ |
| **注意力迁移** | `L = ‖a_teacher - a_student‖²` | 特征重要性对齐 | ★★★ |

**最终推荐**：以**回归蒸馏为主**（已实现），可选补充**关系蒸馏**增强排序一致性。

### 1.3 蒸馏损失公式

**主损失（回归）**：
```
L_mse = (1/n) Σ (y_student - y_teacher)²
```

**排序损失（关系蒸馏）**：
```
L_rank = Σ_{i,j} max(0, margin - (s_i - s_j)(t_i - t_j))
```
其中 `s` 为学生分数，`t` 为教师分数。保证相对排序一致。

**总损失**：
```
L_total = L_mse + λ_rank · L_rank
```
`λ_rank` 建议 0.1 ~ 0.5。

---

## 2. 专家网络架构设计

### 2.1 当前架构

`ExpertAssignerModel` 采用**残差专家模式**：
- Pair Linear: 启发式权重初始化的线性层
- Pair Nonlinear: 2 层残差 MLP
- Context Encoders: AGV(10D→32D) + Task(9D→32D) + Env(7D→32D)
- Fusion Head: 拼接 + MLP → 最终分数

### 2.2 专家架构分层建议

根据启发式复杂度，推荐**分层架构**：

| 专家类型 | 架构 | 参数量 | 对应启发式 |
|---------|------|-------|-----------|
| **线性专家** | `y = W·x + b` | ~10 | nearest (仅距离权重) |
| **浅层 MLP** | `x → h(32) → y` | ~300 | urgency, greedy (2-3特征交互) |
| **残差专家** | `y = W·x + MLP(x)` | ~1K | coupling_hungarian (多特征) |
| **上下文增强** | `残差 + context fusion` | ~5K | adaptive_coupling (需环境感知) |

### 2.3 专家蒸馏优先级

基于互补性和复杂度排序：

```
优先级1 (必选):
  - coupling_hungarian: 最强基线，多特征交互
  - nearest: 距离专注，与其他专家正交

优先级2 (推荐):
  - urgency: 紧急度感知，时序维度互补
  - least_congestion: 拥堵感知，空间维度互补

优先级3 (可选):
  - greedy: 距离+等待加权，与 coupling 有重叠
  - hungarian: 最优匹配，但与 coupling_hungarian 高度相关

优先级4 (低优先):
  - adaptive_coupling: 与 coupling_hungarian 权重相近，冗余
  - random: 无信息量，不蒸馏
```

---

## 3. 蒸馏评估指标体系

### 3.1 第一层：数值对齐（蒸馏质量）

| 指标 | 公式 | 达标阈值 | 说明 |
|------|------|---------|------|
| **MSE** | `mean((y_s - y_t)²)` | < 0.01 | 绝对分数偏差 |
| **MAE** | `mean(\|y_s - y_t\|)` | < 0.05 | 鲁棒偏差度量 |
| **R²** | `1 - SS_res/SS_tot` | > 0.95 | 解释方差比例 |

### 3.2 第二层：排序一致性（决策质量）

| 指标 | 公式 | 达标阈值 | 说明 |
|------|------|---------|------|
| **Spearman ρ** | `1 - 6Σd²/(n(n²-1))` | > 0.95 | 秩相关，全局排序 |
| **Kendall τ** | `(C-D)/(n(n-1)/2)` | > 0.90 | 成对一致率，更鲁棒 |
| **Top-k Overlap** | `\|top_k(s) ∩ top_k(t)\|/k` | > 0.85 (k=3) | 最优分配重叠 |

### 3.3 第三层：行为一致性（端到端验证）

| 指标 | 公式 | 达标阈值 | 说明 |
|------|------|---------|------|
| **分配一致率** | `匹配分配数/总分配数` | > 0.90 | 实际决策匹配度 |
| **权重偏差** | `\|w_s - w_t\|/\|w_t\|` | < 0.15 | 线性分量可解释性 |
| **调度性能差距** | `makespan差距%` | < 5% | 最终调度质量 |

### 3.4 第四层：系统级验证

| 指标 | 说明 |
|------|------|
| **推理延迟** | 专家推理 < 1ms/决策 |
| **内存占用** | 单专家 < 1MB |
| **端到端调度性能** | 蒸馏专家驱动调度 vs 启发式驱动调度 |

---

## 4. 专家互补性评估

### 4.1 互补性度量方法

#### 方法一：基于排序的多样性（推荐）

```python
def pairwise_diversity(scores_i, scores_j):
    """两个专家的排序多样性"""
    corr, _ = spearmanr(scores_i, scores_j)
    return 1 - abs(corr)  # 0=完全一致, 1=完全独立
```

#### 方法二：基于错误正交性的互补性

```python
def error_orthogonality(pred_i, pred_j, y_true):
    """错误是否不相关——互补性的关键"""
    err_i = y_true - pred_i
    err_j = y_true - pred_j
    return 1 - abs(cosine_similarity(err_i, err_j))
```

#### 方法三：Q 统计量（适配连续输出）

```python
def q_statistic_continuous(pred_i, pred_j, y_true, threshold):
    """连续版 Q 统计量"""
    correct_i = (abs(pred_i - y_true) < threshold)
    correct_j = (abs(pred_j - y_true) < threshold)
    N11 = sum(correct_i & correct_j)
    N00 = sum(~correct_i & ~correct_j)
    N01 = sum(~correct_i & correct_j)
    N10 = sum(correct_i & ~correct_j)
    Q = (N11*N00 - N01*N10) / (N11*N00 + N01*N10 + 1e-8)
    return Q  # -1=完全互补, 0=独立, 1=完全冗余
```

#### 方法四：Kendall 一致性系数 W

```python
def kendall_w(rankings_matrix):
    """多专家排序一致性"""
    # rankings_matrix: [n_experts, n_samples]
    m, n = rankings_matrix.shape
    R = rankings_matrix.sum(axis=0)  # 每个样本的排名和
    S = sum((R_j - m*(n+1)/2)**2 for R_j in R)
    W = 12*S / (m**2 * (n**3 - n))
    return W  # 0=完全不一致, 1=完全一致
```

### 4.2 互补性分析矩阵

对 N 个候选专家，计算 N×N 多样性矩阵：

```
         nearest  urgency  coupling  congestion  greedy  hungarian  adaptive
nearest     -      0.72     0.45       0.61      0.38     0.42       0.40
urgency            -        0.53       0.58      0.48     0.50       0.52
coupling                    -          0.35      0.22     0.15       0.18
congestion                              -        0.41     0.44       0.39
greedy                                           -       0.25       0.20
hungarian                                                 -         0.12
adaptive                                                            -

(示例值，1-abs(spearman_corr), 值越大越互补)
```

关键发现：
- `coupling_hungarian` 和 `adaptive_coupling` 相关性极高 (0.12)，**选其一即可**
- `hungarian` 和 `greedy` 与 `coupling_hungarian` 也有较高重叠
- `nearest` 和 `urgency` 与其他专家互补性较强

### 4.3 专家子集选择算法

#### 贪婪前向选择（推荐）

```python
def select_experts(candidates, val_set, target_size=4, alpha=0.6):
    """
    贪婪前向选择互补专家
    alpha: 准确率权重, (1-alpha): 多样性权重
    """
    selected = []
    remaining = list(candidates)

    # 第一个选准确率最高的
    best = max(remaining, key=lambda e: evaluate_accuracy(e, val_set))
    selected.append(best)
    remaining.remove(best)

    for _ in range(target_size - 1):
        best_score = -inf
        best_expert = None
        for e in remaining:
            # 准确率
            acc = evaluate_accuracy(e, val_set)
            # 与已选专家的平均多样性
            diversity = mean([
                pairwise_diversity(e, s, val_set)
                for s in selected
            ])
            score = alpha * acc + (1 - alpha) * diversity
            if score > best_score:
                best_score = score
                best_expert = e
        selected.append(best_expert)
        remaining.remove(best_expert)

    return selected
```

#### 剔除冗余的向后消除

```python
def prune_redundant(candidates, val_set, target_size=4, corr_threshold=0.9):
    """先剔除高相关对，再选最优"""
    experts = list(candidates)
    while len(experts) > target_size:
        # 找最相关的一对
        max_corr, worst_pair = 0, None
        for i, j in combinations(range(len(experts)), 2):
            corr = abs(spearmanr(
                experts[i].predict(val_set),
                experts[j].predict(val_set)
            )[0])
            if corr > max_corr:
                max_corr, worst_pair = corr, (i, j)
        # 保留准确率更高的那个
        i, j = worst_pair
        worse = j if accuracy(experts[i]) > accuracy(experts[j]) else i
        experts.pop(worse)
    return experts
```

---

## 5. 蒸馏流水线设计

### 5.1 数据生成

**推荐：轨迹采样 + 边界增强**

```
阶段1: 仿真采样
  - 运行 N=1000 个调度 episode
  - 每个决策点记录 (pair_features[8D], agv_features[10D], task_features[9D], env_stats[7D])
  - 计算所有启发式的打分作为教师标签

阶段2: 边界增强
  - 极端拥堵场景 (congestion > 90th percentile)
  - 高紧急度场景 (urgency > 90th percentile)
  - 专家分歧场景 (不同启发式给出不同最优分配)

阶段3: 数据质量过滤
  - 去除常数特征列 (方差 < 阈值)
  - 特征归一化 (使用 FeatureExtractor 已有逻辑)
  - 训练/验证/测试集划分 (70/15/15)
```

### 5.2 训练流程

```
对每个候选专家:

  Step 1: 权重初始化
    - 从 TEACHER_WEIGHTS 初始化 pair_linear 层
    - 冻结上下文编码器

  Step 2: 成对蒸馏 (Phase 1)
    - 训练 pair_linear + pair_nonlinear
    - L = MSE + 0.3 * RankingHinge
    - 80 epochs, lr=1e-3, cosine annealing
    - 验证: Spearman > 0.95, MSE < 0.01

  Step 3: 上下文增强 (Phase 2)
    - 解冻 context encoders + fusion head
    - L = MSE + 0.3 * RankingHinge
    - 40 epochs, lr=5e-4
    - 验证: Assignment Agreement > 0.90

  Step 4: 一致性验证 (Phase 3)
    - 计算 Spearman, Kendall τ, Top-k overlap
    - 分配一致率测试
    - 权重偏差分析
    - 通过标准: 见 3.x 达标阈值
```

### 5.3 专家筛选流程

```
对所有蒸馏完成的专家:

  Step 1: 个体质量过滤
    - 剔除 Spearman < 0.90 的专家 (蒸馏失败)
    - 剔除 Assignment Agreement < 0.85 的专家

  Step 2: 冗余分析
    - 计算 N×N 排序相关性矩阵
    - 识别高相关对 (|Spearman| > 0.90)
    - 高相关对中保留准确率更高的

  Step 3: 互补性选择
    - 贪婪前向选择, alpha=0.6
    - 目标: 3-5 个互补专家

  Step 4: 集成验证
    - MoE 门控网络训练
    - 端到端调度性能测试
    - 确认: ensemble > any single expert
```

---

## 6. 实施检查清单

### 蒸馏阶段
- [ ] 数据生成：仿真轨迹采样 (1000 episodes)
- [ ] 数据增强：边界场景构造
- [ ] 每个 Teacher 的蒸馏训练 (Phase 1-3)
- [ ] 个体质量评估报告生成

### 评估阶段
- [ ] 数值对齐指标：MSE, MAE, R²
- [ ] 排序一致性指标：Spearman ρ, Kendall τ, Top-k overlap
- [ ] 行为一致性指标：分配一致率, 权重偏差
- [ ] 系统级验证：推理延迟, 端到端调度性能

### 筛选阶段
- [ ] N×N 互补性矩阵计算
- [ ] 冗余对识别与剔除
- [ ] 贪婪前向选择 (3-5 experts)
- [ ] MoE 集成性能验证

---

## 7. 参考文献

### 蒸馏方法
1. Hinton et al. (2015) - Distilling the Knowledge in a Neural Network
2. RKD: Park et al. (2019) - Relational Knowledge Distillation (CVPR)
3. FitNet: Romero et al. (2014) - Hint-based Feature Distillation
4. AT: Zagoruyko & Komodakis (2017) - Paying More Attention to Attention

### MoE 架构
5. Jacobs et al. (1991) - Adaptive Mixtures of Local Experts
6. Ma et al. (2018) - MMoE: Multi-gate Mixture-of-Experts (KDD)
7. Fedus et al. (2021) - Switch Transformers (NeurIPS)

### 集成多样性
8. Kuncheva & Whitaker (2003) - Measures of Diversity in Classifier Ensembles
9. Wu et al. (CVPR 2021) - Boosting Ensemble Accuracy by Revisiting Ensemble Diversity Metrics

### 规则蒸馏
10. Distilling Rule-based Knowledge into LLMs (COLING 2025)
11. INFER: Distilling Knowledge from Rules with Uncertainty (Information Sciences)
