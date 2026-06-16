"""
trainer — 统一训练入口

用法:
    from trainer import create_trainer

    trainer = create_trainer(
        algorithm="grpo",
        model_name="tower",      # "tower", "plain", "expert"
        lr=3e-4,
    )

    for ep in range(100):
        stats = trainer.train_episode(env, coordinator)

支持的算法: reinforce, ppo, grpo, dqn
支持的模型: tower (TowerAssignerNet), plain (AssignerNet), expert (ExpertAssignerModel)

蒸馏:
    from trainer import Distiller
    distiller = Distiller(teacher_name="coupling_hungarian")
    report = distiller.run("data/coupling_hungarian.npz")
"""

from .reinforce_trainer import REINFORCETrainer
from .ppo_trainer import PPOTrainer
from .grpo_trainer import GRPOTrainer
from .dqn_trainer import DQNTrainer
from .distiller import Distiller
from .training_logger import TrainingLogger

from sky_executor.grid_factory.factory.Utils.model.tower_assinger_model import TowerAssignerNet
from sky_executor.grid_factory.factory.Utils.model.plain_assigner_model import AssignerNet
from sky_executor.grid_factory.factory.Utils.model.expert_assigner_model import ExpertAssignerModel

# ── 注册表 ──

MODEL_REGISTRY = {
    "tower": TowerAssignerNet,
    "plain": AssignerNet,
    "expert": ExpertAssignerModel,
}

TRAINER_REGISTRY = {
    "reinforce": REINFORCETrainer,
    "ppo": PPOTrainer,
    "grpo": GRPOTrainer,
    "dqn": DQNTrainer,
}


def create_trainer(
    algorithm: str = "grpo",
    model_name: str = "tower",
    model_kwargs: dict = None,
    trainer_kwargs: dict = None,
):
    """
    工厂方法: 创建 trainer + model 的组合。

    Args:
        algorithm: 训练算法 ("reinforce", "ppo", "grpo", "dqn")
        model_name: 模型名 ("tower" = TowerAssignerNet, "plain" = AssignerNet)
        model_kwargs: 传给模型 __init__ 的额外参数
        trainer_kwargs: 传给 trainer __init__ 的额外参数 (不含 model)

    Returns:
        trainer 实例 (已绑定对应的 model)

    Example:
        >>> trainer = create_trainer("grpo", "tower", trainer_kwargs={"k_samples": 8})
        >>> stats = trainer.train_episode(env, coordinator)
    """
    if algorithm not in TRAINER_REGISTRY:
        raise ValueError(
            f"Unknown algorithm '{algorithm}', choose from {list(TRAINER_REGISTRY.keys())}"
        )
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}', choose from {list(MODEL_REGISTRY.keys())}"
        )

    model_cls = MODEL_REGISTRY[model_name]
    trainer_cls = TRAINER_REGISTRY[algorithm]

    model_kwargs = model_kwargs or {}
    trainer_kwargs = trainer_kwargs or {}

    model = model_cls(**model_kwargs)
    trainer = trainer_cls(model=model, **trainer_kwargs)

    return trainer
