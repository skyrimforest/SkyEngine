"""
distill_expert_to_nn — 蒸馏启发式 Assigner 到神经网络 Expert

流程:
  1. data_collector:    运行启发式 assigner 采集 (features, teacher_score) 数据
  2. target_network:    学生网络 (StaticExpert / AdaptiveExpert)
  3. distill_trainer:   MSE + Ranking loss 蒸馏训练
  4. run_distillation:  CLI 入口
"""
