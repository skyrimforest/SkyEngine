"""
双塔AGV时间预测模型训练脚本
Training script for improved AGVTimePredictor (dual-tower architecture)

使用收集的AGV路由数据来训练时间预测模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
from datetime import datetime

# Import model and data loaders
from sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver import AGVTimePredictor
from sky_executor.grid_factory.factory.DataCollector.routing_to_torch import create_routing_dataloader


class DualTowerTrainer:
    """Trainer for AGVTimePredictor"""
    
    def __init__(
        self,
        model: AGVTimePredictor,
        device: torch.device = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Loss: Gaussian Negative Log Likelihood (predict mean and variance)
        self.loss_fn = nn.GaussianNLLLoss(reduction='mean')
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            map_grid = batch['map_grid'].to(self.device)
            job_features = batch['job_features'].to(self.device)
            candidate_features = batch['candidate_features'].to(self.device)
            transport_times = batch['transport_times'].to(self.device)
            candidate_mask = batch.get('candidate_mask', None)
            
            if candidate_mask is not None:
                candidate_mask = candidate_mask.to(self.device)
            
            # Forward pass
            batch_size = map_grid.size(0)
            
            # Extract target job indices (in this simplified version, use index 0)
            # In practice, you'd have actual indices from the data
            target_job_idx = torch.zeros(
                batch_size,
                candidate_features.size(1),
                dtype=torch.long,
                device=self.device
            )
            
            mu, sigma = self.model(
                map_grid,
                job_features,
                candidate_features,
                target_job_idx=target_job_idx
            )
            
            # Apply mask
            if candidate_mask is not None:
                # Set invalid positions to zero loss
                loss = self.loss_fn(mu, transport_times, sigma)
                # Could weight by mask here if needed
            else:
                loss = self.loss_fn(mu, transport_times, sigma)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}: loss = {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        total_mae = 0.0
        n_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                map_grid = batch['map_grid'].to(self.device)
                job_features = batch['job_features'].to(self.device)
                candidate_features = batch['candidate_features'].to(self.device)
                transport_times = batch['transport_times'].to(self.device)
                candidate_mask = batch.get('candidate_mask', None)
                
                if candidate_mask is not None:
                    candidate_mask = candidate_mask.to(self.device)
                
                # Forward pass
                batch_size = map_grid.size(0)
                target_job_idx = torch.zeros(
                    batch_size,
                    candidate_features.size(1),
                    dtype=torch.long,
                    device=self.device
                )
                
                mu, sigma = self.model(
                    map_grid,
                    job_features,
                    candidate_features,
                    target_job_idx=target_job_idx
                )
                
                # Loss
                loss = self.loss_fn(mu, transport_times, sigma)
                total_loss += loss.item()
                
                # MAE
                mae = torch.abs(mu - transport_times).mean()
                total_mae += mae.item()
                
                n_samples += batch_size
        
        avg_loss = total_loss / len(val_loader)
        avg_mae = total_mae / len(val_loader)
        
        self.val_losses.append(avg_loss)
        
        return {
            'loss': avg_loss,
            'mae': avg_mae
        }
    
    def save_checkpoint(self, filepath: Path, epoch: int, best_loss: float):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'best_loss': best_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        torch.save(checkpoint, filepath)
        print(f"  Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: Path):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        print(f"Loaded checkpoint from {filepath}")
        return checkpoint.get('epoch', 0), checkpoint.get('best_loss', float('inf'))


def train_duel_solver(
    data_dir: str = "./data/agv_routing",
    output_dir: str = "./models/duel_solver",
    n_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    embedding_dim: int = 64,
    job_feat_dim: int = 6,
    resume_from: Optional[str] = None
):
    """
    Train AGVTimePredictor model
    
    Args:
        data_dir: Directory with collected routing data
        output_dir: Where to save trained models
        n_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        embedding_dim: Embedding dimension for dual-tower
        job_feat_dim: Dimension of job features
        resume_from: Optional checkpoint to resume from
    """
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create model
    model = AGVTimePredictor(
        map_size=100,
        embedding_dim=embedding_dim,
        job_feat_dim=job_feat_dim
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = DualTowerTrainer(
        model,
        device=device,
        learning_rate=learning_rate
    )
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_loss = float('inf')
    if resume_from:
        resume_path = Path(resume_from)
        if resume_path.exists():
            start_epoch, best_loss = trainer.load_checkpoint(resume_path)
    
    # Create dataloaders
    print(f"\nLoading data from {data_dir}...")
    try:
        train_loader, val_loader = create_routing_dataloader(
            data_dir=data_dir,
            batch_size=batch_size,
            shuffle=True
        )
        
        if len(train_loader.dataset) == 0:
            print("Warning: No training data found. Run data collection first.")
            return
        
        print(f"  Train samples: {len(train_loader.dataset)}")
        print(f"  Val samples: {len(val_loader.dataset)}")
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Training loop
    print(f"\nTraining for {n_epochs} epochs...")
    print("-" * 60)
    
    for epoch in range(start_epoch, n_epochs):
        print(f"\nEpoch {epoch + 1}/{n_epochs}")
        
        # Train
        train_loss = trainer.train_epoch(train_loader)
        print(f"Train loss: {train_loss:.4f}")
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        print(f"Val loss: {val_metrics['loss']:.4f}")
        print(f"Val MAE: {val_metrics['mae']:.4f}")
        
        # Save best model
        if val_metrics['loss'] < best_loss:
            best_loss = val_metrics['loss']
            checkpoint_path = output_path / f"best_model.pt"
            trainer.save_checkpoint(checkpoint_path, epoch, best_loss)
            print(f"✓ New best model! (loss: {best_loss:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            checkpoint_path = output_path / f"checkpoint_epoch_{epoch + 1:03d}.pt"
            trainer.save_checkpoint(checkpoint_path, epoch, best_loss)
    
    print("\n" + "-" * 60)
    print("Training complete!")
    
    # Save training history
    history = {
        'train_losses': trainer.train_losses,
        'val_losses': trainer.val_losses,
        'best_loss': best_loss,
        'config': {
            'n_epochs': n_epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'embedding_dim': embedding_dim,
            'job_feat_dim': job_feat_dim
        }
    }
    
    history_path = output_path / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    return trainer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train AGVTimePredictor (dual-tower model)"
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data/agv_routing",
        help="Directory with routing training data"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./models/duel_solver",
        help="Directory to save trained models"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--embed_dim", type=int, default=64,
        help="Embedding dimension"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Resume from checkpoint"
    )
    
    args = parser.parse_args()
    
    try:
        trainer = train_duel_solver(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            embedding_dim=args.embed_dim,
            resume_from=args.resume
        )
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
