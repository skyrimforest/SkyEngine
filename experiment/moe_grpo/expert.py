"""
专家网络 — 残差结构的小型神经网络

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

# 与 FeatureExtractor.FEATURE_DIM 对齐
FEATURE_DIM = 8

# 规则初始化配置: [distance, congestion, starvation, urgency, wait_time,
#                  competition, machine_ready_time, agv_workload]
# 正值 = 偏好 (score高→优先选), 负值 = 代价 (score低→不选)
# 前 5 维保持原有语义，新增 3 维默认 0（让训练自己发现价值）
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
        单个专家网络: 输入5维特征 → 输出标量 score

        残差结构: output = linear(x) + nonlinear(x)
        """

        def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 32):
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

            expert = Expert(feature_dim=FEATURE_DIM, hidden_dim=hidden_dim)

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

    def create_expert_pool_from_distilled(
        distilled_dir: str = "experiment/distill_expert_to_nn/checkpoints",
        expert_names: list = None,
    ) -> list:
        """
        从蒸馏模型加载专家池。

        如果蒸馏模型存在则加载，否则回退到手拍系数初始化。

        Args:
            distilled_dir: 蒸馏模型目录
            expert_names: 要加载的专家名列表

        Returns:
            List[Expert 或 AdaptiveExpert]
        """
        import json as _json
        from pathlib import Path as _Path

        if expert_names is None:
            expert_names = ["nearest", "urgency", "coupling_hungarian",
                            "adaptive_coupling", "greedy", "least_congestion"]

        # 延迟导入，避免循环依赖
        from experiment.distill_expert_to_nn.target_network import (
            StaticExpert, AdaptiveExpert,
        )

        experts = []
        loaded_distilled = []
        fallback = []

        for name in expert_names:
            model_path = _Path(distilled_dir) / f"{name}_best.pt"
            meta_path = _Path(distilled_dir) / f"{name}_meta.json"

            if model_path.exists() and meta_path.exists():
                # 加载蒸馏模型
                meta = _json.loads(meta_path.read_text())
                is_adaptive = meta.get("is_adaptive", False)

                if is_adaptive:
                    expert = AdaptiveExpert()
                else:
                    expert = StaticExpert()

                state = torch.load(str(model_path), map_location="cpu")
                expert.load_state_dict(state)
                expert.eval()
                experts.append(expert)
                loaded_distilled.append(name)
            else:
                # 回退: 手拍系数初始化
                rule_name = name if name in EXPERT_RULE_INIT else "coupling"
                expert = Expert(feature_dim=FEATURE_DIM, hidden_dim=16)
                init_expert_from_rule(expert, rule_name)
                experts.append(expert)
                fallback.append(name)

        if loaded_distilled:
            print(f"[Distill] 已加载蒸馏专家: {loaded_distilled}")
        if fallback:
            print(f"[Distill] 回退到手拍初始化: {fallback}")

        return experts
