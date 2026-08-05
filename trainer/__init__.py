"""Unified training entry point with lazy optional PyTorch imports.

The decision-backend data and artifact contracts intentionally have no PyTorch
dependency. Existing assigner trainers are loaded only when they are requested.
"""

from __future__ import annotations

from importlib import import_module


_MODEL_SPECS = {
    "tower": (
        "sky_executor.grid_factory.factory.Utils.model."
        "tower_assinger_model",
        "TowerAssignerNet",
    ),
    "plain": (
        "sky_executor.grid_factory.factory.Utils.model."
        "plain_assigner_model",
        "AssignerNet",
    ),
    "expert": (
        "sky_executor.grid_factory.factory.Utils.model."
        "expert_assigner_model",
        "ExpertAssignerModel",
    ),
}

_TRAINER_SPECS = {
    "reinforce": ("trainer.reinforce_trainer", "REINFORCETrainer"),
    "ppo": ("trainer.ppo_trainer", "PPOTrainer"),
    "grpo": ("trainer.grpo_trainer", "GRPOTrainer"),
    "dqn": ("trainer.dqn_trainer", "DQNTrainer"),
}

_PUBLIC_SPECS = {
    "REINFORCETrainer": _TRAINER_SPECS["reinforce"],
    "PPOTrainer": _TRAINER_SPECS["ppo"],
    "GRPOTrainer": _TRAINER_SPECS["grpo"],
    "DQNTrainer": _TRAINER_SPECS["dqn"],
    "Distiller": ("trainer.distiller", "Distiller"),
    "TrainingLogger": ("trainer.training_logger", "TrainingLogger"),
    "TowerAssignerNet": _MODEL_SPECS["tower"],
    "AssignerNet": _MODEL_SPECS["plain"],
    "ExpertAssignerModel": _MODEL_SPECS["expert"],
}

__all__ = [
    "create_trainer",
    "MODEL_REGISTRY",
    "TRAINER_REGISTRY",
    *_PUBLIC_SPECS,
]


def _load(spec):
    module_name, attribute = spec
    return getattr(import_module(module_name), attribute)


def __getattr__(name):
    if name == "MODEL_REGISTRY":
        value = {
            model_name: _load(spec)
            for model_name, spec in _MODEL_SPECS.items()
        }
    elif name == "TRAINER_REGISTRY":
        value = {
            algorithm: _load(spec)
            for algorithm, spec in _TRAINER_SPECS.items()
        }
    elif name in _PUBLIC_SPECS:
        value = _load(_PUBLIC_SPECS[name])
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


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
    if algorithm not in _TRAINER_SPECS:
        raise ValueError(
            f"Unknown algorithm '{algorithm}', "
            f"choose from {list(_TRAINER_SPECS)}"
        )
    if model_name not in _MODEL_SPECS:
        raise ValueError(
            f"Unknown model '{model_name}', "
            f"choose from {list(_MODEL_SPECS)}"
        )

    model_cls = _load(_MODEL_SPECS[model_name])
    trainer_cls = _load(_TRAINER_SPECS[algorithm])

    model_kwargs = model_kwargs or {}
    trainer_kwargs = trainer_kwargs or {}

    model = model_cls(**model_kwargs)
    trainer = trainer_cls(model=model, **trainer_kwargs)

    return trainer
