"""
专家网络 — 残差结构的小型神经网络 (与 moe_grpo 共享设计)

每个专家: output = linear(x) + nonlinear(x)
  - linear: 权重初始化为规则系数，忠实现初始策略
  - nonlinear: 初始输出≈0，训练中可偏离规则、发现新策略

输入: x ∈ R^8 (distance, congestion, starvation, urgency, wait_time,
               competition, machine_ready_time, agv_workload)
输出: scalar score (越大越优先匹配)
"""

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

FEATURE_DIM = 8

# 规则初始化配置
EXPERT_RULE_INIT = {
    "nearest":    [-1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "congestion": [ 0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "urgency":    [ 0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    "wait":       [ 0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
    "starvation": [ 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "coupling":   [-1.0, -2.0,  3.0,  2.0,  1.5,  0.0,  0.0,  0.0],
    "balanced":   [-0.4, -0.2,  0.2,  0.1,  0.1, -0.2, -0.3, -0.2],
}


if HAS_TORCH:

    class Expert(nn.Module):
        """
        单个专家网络: 输入特征 → 输出标量 score

        残差结构: output = linear(x) + nonlinear(x)
        """

        def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 32):
            super().__init__()
            self.feature_dim = feature_dim
            self.hidden_dim = hidden_dim

            # 线性路径: 初始化为规则系数
            self.linear = nn.Linear(feature_dim, 1, bias=True)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

            # 非线性路径: 小型 MLP，初始输出≈0
            self.nonlinear = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.normal_(self.nonlinear[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.nonlinear[-1].bias, 0.0)

        def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
            """
            x: [..., feature_dim] 特征
            return: [...] 标量得分
            """
            return (self.linear(x) + self.nonlinear(x)).squeeze(-1)

    def init_expert_from_rule(expert: Expert, rule_name: str):
        """将专家的 linear 层初始化为已知规则系数。"""
        if rule_name not in EXPERT_RULE_INIT:
            raise ValueError(f"未知规则 '{rule_name}', 可选: {list(EXPERT_RULE_INIT.keys())}")

        weights = EXPERT_RULE_INIT[rule_name]
        with torch.no_grad():
            expert.linear.weight.copy_(
                torch.tensor([weights], dtype=torch.float32)
            )
            expert.linear.bias.fill_(0.0)

    def init_expert_random(expert: Expert):
        """随机初始化专家的 linear 层"""
        with torch.no_grad():
            nn.init.normal_(expert.linear.weight, mean=0.0, std=0.5)
            expert.linear.bias.fill_(0.0)

    def create_expert_pool(expert_configs: list = None) -> list:
        """创建专家池。"""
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

            expert = Expert(feature_dim=FEATURE_DIM, hidden_dim=hidden_dim)

            if rule_name == "random":
                init_expert_random(expert)
            else:
                init_expert_from_rule(expert, rule_name)

            experts.append(expert)

        return experts

    def experts_parameters(experts: list):
        """获取所有专家的参数列表"""
        params = []
        for e in experts:
            params.extend(e.parameters())
        return params
