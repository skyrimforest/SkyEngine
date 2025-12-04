"""
使用改进的AGVTimePredictor进行推理
Quick Integration Guide for Improved Dual-Tower Model
"""

import torch
from sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver import AGVTimePredictor
from pathlib import Path


class AGVRoutingPredictor:
    """
    Wrapper for using trained AGVTimePredictor in production scheduling
    
    用法示例:
        # 初始化预测器
        predictor = AGVRoutingPredictor(model_path="./models/duel_solver/best_model.pt")
        
        # 预测路由时间
        pred_time, uncertainty = predictor.predict(
            map_grid=current_map,
            all_jobs=pending_jobs,
            candidates=route_candidates
        )
        
        # 使用预测时间进行决策
        best_idx = pred_time.argmin()  # 选择预期最短的路由
        safe_idx = (pred_time + 2*uncertainty).argmin()  # 风险感知选择
    """
    
    def __init__(
        self,
        model_path: str = "./models/duel_solver/best_model.pt",
        embedding_dim: int = 64,
        job_feat_dim: int = 10,
        device: str = None
    ):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to saved model checkpoint
            embedding_dim: Must match training config
            job_feat_dim: Must match training config
            device: 'cpu', 'cuda', or None (auto-detect)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AGVTimePredictor(
            map_size=100,
            embedding_dim=embedding_dim,
            job_feat_dim=job_feat_dim
        ).to(self.device)
        
        # Load checkpoint
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state'])
            print(f"✓ Loaded model from {model_path}")
        else:
            print(f"⚠ Model not found at {model_path}, using random initialization")
        
        self.model.eval()
    
    def predict(
        self,
        map_grid: torch.Tensor,
        all_jobs: torch.Tensor,
        candidates: torch.Tensor,
        target_job_idx: torch.Tensor = None,
        return_numpy: bool = True
    ) -> tuple:
        """
        Predict AGV transport times for candidate routes
        
        Args:
            map_grid: (B, 3, H, W) - Map state (obstacles, AGV positions, congestion)
            all_jobs: (B, Max_Jobs, job_feat_dim) - All pending operations
            candidates: (B, N_Candidates, 5) - Candidate routes [start_x, start_y, end_x, end_y, priority]
            target_job_idx: (B, N_Candidates) - Index of target job in all_jobs for each candidate
            return_numpy: If True, return numpy arrays; else return torch tensors
        
        Returns:
            (pred_times, uncertainties) - Both shape (B, N_Candidates)
                pred_times: Predicted mean transport time
                uncertainties: Standard deviation (uncertainty estimate)
        """
        # Ensure batch dimension
        if map_grid.dim() == 3:
            map_grid = map_grid.unsqueeze(0)
            all_jobs = all_jobs.unsqueeze(0)
            candidates = candidates.unsqueeze(0)
        
        # Move to device
        map_grid = map_grid.to(self.device)
        all_jobs = all_jobs.to(self.device)
        candidates = candidates.to(self.device)
        
        # Generate target job idx if not provided
        if target_job_idx is None:
            batch_size, n_cands = candidates.shape[0], candidates.shape[1]
            target_job_idx = torch.zeros(
                batch_size, n_cands, dtype=torch.long, device=self.device
            )
        else:
            target_job_idx = target_job_idx.to(self.device)
        
        # Forward pass
        with torch.no_grad():
            mu, sigma = self.model(map_grid, all_jobs, candidates, target_job_idx)
        
        if return_numpy:
            return mu.cpu().numpy(), sigma.cpu().numpy()
        else:
            return mu, sigma
    
    def select_best_route(
        self,
        pred_times: torch.Tensor,
        uncertainties: torch.Tensor,
        strategy: str = 'mean'
    ) -> int:
        """
        Select best route based on prediction
        
        Args:
            pred_times: (N_Candidates,) - Predicted times
            uncertainties: (N_Candidates,) - Standard deviations
            strategy: 'mean' (minimize pred_time)
                     'robust' (minimize pred_time + 2*uncertainty)
                     'optimistic' (minimize pred_time + uncertainty)
        
        Returns:
            Index of selected route
        """
        if strategy == 'mean':
            return int(torch.argmin(pred_times))
        elif strategy == 'robust':
            scores = pred_times + 2.0 * uncertainties
            return int(torch.argmin(scores))
        elif strategy == 'optimistic':
            scores = pred_times + uncertainties
            return int(torch.argmin(scores))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")


# =============================================================================
# 使用示例: 与Coordinator集成
# =============================================================================

class CoordinatorWithAGVPredictor:
    """
    Coordinator that uses AGVTimePredictor for better routing decisions
    """
    
    def __init__(
        self,
        base_coordinator,
        routing_predictor: AGVRoutingPredictor,
        use_predictor: bool = True
    ):
        self.base_coordinator = base_coordinator
        self.routing_predictor = routing_predictor
        self.use_predictor = use_predictor
    
    def decide(self, obs):
        """
        Make scheduling decision using AGV time predictions
        
        If routing_predictor unavailable, fall back to base_coordinator
        """
        if not self.use_predictor:
            return self.base_coordinator.decide(obs)
        
        try:
            # Get current decision candidates
            # This is environment-specific
            candidates_info = obs.get('route_candidates', None)
            if candidates_info is None:
                return self.base_coordinator.decide(obs)
            
            # Prepare inputs for predictor
            map_grid = self._extract_map_tensor(obs)
            all_jobs = self._extract_jobs_tensor(obs)
            candidates = self._extract_candidates_tensor(candidates_info)
            
            # Predict times
            pred_times, uncertainties = self.routing_predictor.predict(
                map_grid, all_jobs, candidates, return_numpy=False
            )
            
            # Select best route (robust strategy: consider uncertainty)
            best_idx = self.routing_predictor.select_best_route(
                pred_times[0], uncertainties[0], strategy='robust'
            )
            
            # Return decision
            return self._make_decision(candidates_info, best_idx)
        
        except Exception as e:
            print(f"Error in AGV predictor, falling back: {e}")
            return self.base_coordinator.decide(obs)
    
    def _extract_map_tensor(self, obs) -> torch.Tensor:
        # Convert obs map data to tensor
        # Implementation depends on observation format
        pass
    
    def _extract_jobs_tensor(self, obs) -> torch.Tensor:
        # Convert job data to tensor
        pass
    
    def _extract_candidates_tensor(self, candidates_info) -> torch.Tensor:
        # Convert candidate routes to tensor
        pass
    
    def _make_decision(self, candidates_info, best_idx):
        # Construct action from selected candidate
        pass


# =============================================================================
# 使用示例: 脚本调用
# =============================================================================

if __name__ == "__main__":
    """
    示例代码: 加载模型并预测
    """
    
    # 1. 初始化预测器
    predictor = AGVRoutingPredictor(
        model_path="./models/duel_solver/best_model.pt",
        device='cuda'
    )
    
    # 2. 准备输入数据
    batch_size = 1
    n_candidates = 3
    max_jobs = 5
    
    # 示例数据
    map_grid = torch.randn(batch_size, 3, 100, 100)
    all_jobs = torch.randn(batch_size, max_jobs, 10)
    candidates = torch.tensor([
        [
            [10., 10., 20., 20., 1.0],  # Candidate 1: (10,10) -> (20,20)
            [10., 10., 50., 50., 1.0],  # Candidate 2: (10,10) -> (50,50)
            [10., 10., 10., 80., 1.0]   # Candidate 3: (10,10) -> (10,80)
        ]
    ], dtype=torch.float32)
    
    # 3. 预测运输时间
    pred_times, uncertainties = predictor.predict(
        map_grid, all_jobs, candidates
    )
    
    print("预测结果:")
    print(f"  预测时间: {pred_times}")
    print(f"  不确定性: {uncertainties}")
    
    # 4. 选择最佳路由
    best_mean = predictor.select_best_route(
        torch.from_numpy(pred_times[0]),
        torch.from_numpy(uncertainties[0]),
        strategy='mean'
    )
    
    best_robust = predictor.select_best_route(
        torch.from_numpy(pred_times[0]),
        torch.from_numpy(uncertainties[0]),
        strategy='robust'
    )
    
    print(f"\n决策结果:")
    print(f"  最短时间策略: 选择候选{best_mean}")
    print(f"  稳健策略: 选择候选{best_robust}")
    
    # 5. 访问详细预测
    for i in range(n_candidates):
        t = pred_times[0, i]
        u = uncertainties[0, i]
        ci_low = t - 2*u
        ci_high = t + 2*u
        print(f"\n候选{i}: E[t]={t:.2f}, σ={u:.2f}, 95%CI=[{ci_low:.2f}, {ci_high:.2f}]")


"""
集成建议:

1. 训练数据收集:
   - 运行 agv_routing_data_collector.py 收集至少100个episodes
   - 确保数据覆盖不同的系统负载和地图布置

2. 模型训练:
   - 运行 solver_trainer.py 直到验证损失收敛
   - 保存最优模型到 ./models/duel_solver/best_model.pt

3. 生产部署:
   - 使用 AGVRoutingPredictor 进行推理
   - 建议使用 'robust' 策略以平衡性能和稳定性
   - 定期重新训练以适应新环境

4. 监控和改进:
   - 记录预测误差和实际时间差异
   - 如果预测偏差大，收集新数据并重新训练
   - 考虑使用多个模型 ensemble 以提高稳定性

5. 性能指标:
   - MAE (Mean Absolute Error): < 2秒
   - RMSE (Root Mean Squared Error): < 3秒
   - 校准度 (Calibration): 预测区间应包含~95%的实际值
"""
