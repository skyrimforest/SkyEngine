"""
专家网络 — 残差结构的小型神经网络

每个专家: output = linear(x) + nonlinear(x)
  - linear: 权重初始化为规则系数，忠实现初始策略
  - nonlinear: 初始输出≈0，训练中可偏离规则、发现新策略

输入: x ∈ R^5 (distance, congestion, starvation, urgency, wait_time)
输出: scalar score (越大越优先匹配)
"""

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# 规则初始化配置: [distance, congestion, starvation, urgency, wait_time]
# 正值 = 偏好 (score高→优先选), 负值 = 代价 (score低→不选)
EXPERT_RULE_INIT = {
    "nearest":    [-1.0,  0.0,  0.0,  0.0,  0.0],   # 纯距离优先
    "congestion": [ 0.0, -1.0,  0.0,  0.0,  0.0],   # 拥塞回避
    "urgency":    [ 0.0,  0.0,  0.0,  1.0,  0.0],   # MWKR 优先
    "wait":       [ 0.0,  0.0,  0.0,  0.0,  1.0],   # 等待优先
    "starvation": [ 0.0,  0.0,  1.0,  0.0,  0.0],   # 机器饥饿优先
    # CouplingHungarianAssigner: 距离代价取负, 拥塞代价取负, 饥饿奖励取正, 紧急度取正, 等待取正
    "coupling":   [-1.0, -2.0,  3.0,  2.0,  1.5],   # 耦合融合 (默认权重)
}


if HAS_TORCH:

    class Expert(nn.Module):
        """
        单个专家网络: 输入5维特征 → 输出标量 score

        残差结构: output = linear(x) + nonlinear(x)
        """

        def __init__(self, feature_dim: int = 5, hidden_dim: int = 16):
            super().__init__()
            self.feature_dim = feature_dim
            self.hidden_dim = hidden_dim

            # 线性路径: 初始化为规则系数
            self.linear = nn.Linear(feature_dim, 1, bias=True)
            # 默认初始化 (会被 init_from_rule 覆盖)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

            # 非线性路径: 小型 MLP，初始输出≈0
            self.nonlinear = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            # 关键: 最后一层初始化为很小的值，使初始时 output ≈ linear(x)
            nn.init.normal_(self.nonlinear[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.nonlinear[-1].bias, 0.0)

        def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
            """
            x: [..., 5] 特征
            return: [...] 标量得分
            """
            return (self.linear(x) + self.nonlinear(x)).squeeze(-1)

    def init_expert_from_rule(expert: Expert, rule_name: str):
        """
        将专家的 linear 层初始化为已知规则系数。

        Args:
            expert: Expert 网络实例
            rule_name: 规则名称 (见 EXPERT_RULE_INIT)
        """
        if rule_name not in EXPERT_RULE_INIT:
            raise ValueError(f"未知规则 '{rule_name}', 可选: {list(EXPERT_RULE_INIT.keys())}")

        weights = EXPERT_RULE_INIT[rule_name]
        with torch.no_grad():
            expert.linear.weight.copy_(
                torch.tensor([weights], dtype=torch.float32)
            )
            expert.linear.bias.fill_(0.0)

    def init_expert_random(expert: Expert):
        """随机初始化专家的 linear 层 (用于自由探索的专家)"""
        with torch.no_grad():
            nn.init.normal_(expert.linear.weight, mean=0.0, std=0.5)
            expert.linear.bias.fill_(0.0)

    def create_expert_pool(expert_configs: list = None) -> list:
        """
        创建专家池。

        Args:
            expert_configs: 配置列表, 每项为 ("rule_name", hidden_dim) 或 "rule_name"
                          默认创建 6 个专家: nearest, congestion, urgency, wait, starvation, coupling

        Returns:
            List[Expert]
        """
        if expert_configs is None:
            expert_configs = ["nearest", "congestion", "urgency", "wait", "starvation", "coupling"]

        experts = []
        for config in expert_configs:
            if isinstance(config, str):
                rule_name = config
                hidden_dim = 16
            elif isinstance(config, (list, tuple)):
                rule_name = config[0]
                hidden_dim = config[1] if len(config) > 1 else 16
            else:
                raise ValueError(f"无效的专家配置: {config}")

            expert = Expert(feature_dim=5, hidden_dim=hidden_dim)

            if rule_name == "random":
                init_expert_random(expert)
            else:
                init_expert_from_rule(expert, rule_name)

            experts.append(expert)

        return experts

    def experts_parameters(experts: list):
        """获取所有专家的参数列表 (用于优化器)"""
        params = []
        for e in experts:
            params.extend(e.parameters())
        return params
