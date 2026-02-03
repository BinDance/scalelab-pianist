"""
AMP Module for Adversarial Motion Priors.

This module implements the core AMP components:
- AMP Replay Buffer for storing policy and expert transitions
- Discriminator loss computation (LSGAN + Gradient Penalty)
- Style reward calculation

Reference: Peng et al., "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import dataclass
from pathlib import Path

from .networks import Discriminator
from .amp_utils import (
    compute_discriminator_input,
    extract_expert_features_from_demonstration,
    build_expert_transition_pairs,
    get_feature_dim,
    USE_XY_ONLY,
    NORMALIZE_FEATURES,
    normalize_features,
    extract_expert_transitions_from_all_songs,
)


@dataclass
class AMPConfig:
    """Configuration for AMP training."""
    
    # Reward weights
    w_G: float = 0.5  # Task reward weight
    w_S: float = 0.5  # Style reward weight
    
    # Gradient penalty
    w_gp: float = 10.0  # Gradient penalty weight
    
    # Batch sizes
    batch_size_ppo: int = 256  # PPO batch size
    batch_size_disc: int = 256  # Discriminator batch size (256 expert + 256 policy)
    
    # Buffer
    replay_buffer_size: int = 100000
    
    # Learning rates (for SGD with momentum=0.9)
    lr_pi: float = 4e-6
    lr_V: float = 2e-5
    lr_D: float = 1e-4
    
    # PPO hyperparameters
    gamma: float = 0.99
    ppo_clip: float = 0.02
    
    # Feature dimension (动态获取)
    # USE_XY_ONLY=True: feature_dim=20, disc_input_dim=40
    # USE_XY_ONLY=False: feature_dim=30, disc_input_dim=60
    feature_dim: int = get_feature_dim()  # Φ(s) dimension
    disc_input_dim: int = get_feature_dim() * 2  # [Φ(s_t), Φ(s_{t+1})]
    
    # Network architecture
    hidden_dims: Tuple[int, int] = (1024, 512)
    
    # Style reward
    style_reward_scale: float = 0.1  # 风格奖励系数，越小越宽松（原0.25）
    
    # Device
    device: str = "cuda"


class AMPReplayBuffer:
    """
    Replay buffer for AMP training.
    
    Stores transition features (phi_s, phi_s_next) from policy rollouts.
    Also manages expert demonstration data.
    
    The buffer is designed to be filled by the main training process only
    (not subprocess environments), ensuring GPU tensor safety.
    """
    
    def __init__(
        self,
        capacity: int = 100000,
        feature_dim: int = 30,
        device: str = "cuda"
    ):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            feature_dim: Dimension of state features Φ(s)
            device: Device for tensor storage
        """
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.device = device
        
        # Policy transition buffer (stored as numpy for efficiency)
        self.policy_phi_s = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.policy_phi_s_next = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.policy_ptr = 0
        self.policy_size = 0
        
        # Expert data (loaded once and kept on device)
        self.expert_phi_s: Optional[torch.Tensor] = None
        self.expert_phi_s_next: Optional[torch.Tensor] = None
        self.expert_size = 0
    
    def add_policy_transition(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray
    ) -> None:
        """
        Add a single policy transition to the buffer.
        
        Args:
            phi_s: Current state features, shape (30,)
            phi_s_next: Next state features, shape (30,)
        """
        self.policy_phi_s[self.policy_ptr] = phi_s
        self.policy_phi_s_next[self.policy_ptr] = phi_s_next
        
        self.policy_ptr = (self.policy_ptr + 1) % self.capacity
        self.policy_size = min(self.policy_size + 1, self.capacity)
    
    def add_policy_transitions_batch(
        self,
        phi_s_batch: np.ndarray,
        phi_s_next_batch: np.ndarray
    ) -> None:
        """
        Add a batch of policy transitions to the buffer.
        
        Args:
            phi_s_batch: Current state features, shape (N, 30)
            phi_s_next_batch: Next state features, shape (N, 30)
        """
        batch_size = phi_s_batch.shape[0]
        
        if batch_size == 0:
            return
        
        # Calculate indices for insertion
        if self.policy_ptr + batch_size <= self.capacity:
            # Simple case: batch fits without wrapping
            self.policy_phi_s[self.policy_ptr:self.policy_ptr + batch_size] = phi_s_batch
            self.policy_phi_s_next[self.policy_ptr:self.policy_ptr + batch_size] = phi_s_next_batch
        else:
            # Wrap around
            first_part = self.capacity - self.policy_ptr
            self.policy_phi_s[self.policy_ptr:] = phi_s_batch[:first_part]
            self.policy_phi_s_next[self.policy_ptr:] = phi_s_next_batch[:first_part]
            
            remaining = batch_size - first_part
            self.policy_phi_s[:remaining] = phi_s_batch[first_part:]
            self.policy_phi_s_next[:remaining] = phi_s_next_batch[first_part:]
        
        self.policy_ptr = (self.policy_ptr + batch_size) % self.capacity
        self.policy_size = min(self.policy_size + batch_size, self.capacity)
    
    def load_expert_data(
        self,
        demonstrations_lh: np.ndarray,
        demonstrations_rh: np.ndarray,
        wrist_included: bool = True
    ) -> None:
        """
        Load expert demonstration data.
        
        Args:
            demonstrations_lh: Left hand demonstrations, shape (T, 3, 6)
            demonstrations_rh: Right hand demonstrations, shape (T, 3, 6)
            wrist_included: If True, first column is wrist position
        """
        # Extract features from demonstrations
        expert_features = extract_expert_features_from_demonstration(
            demonstrations_lh, demonstrations_rh, wrist_included
        )
        
        # Build transition pairs
        phi_s, phi_s_next = build_expert_transition_pairs(expert_features)
        
        # Move to device as tensors
        self.expert_phi_s = torch.from_numpy(phi_s).to(self.device)
        self.expert_phi_s_next = torch.from_numpy(phi_s_next).to(self.device)
        self.expert_size = phi_s.shape[0]
        
        print(f"\n{'='*60}")
        print(f"加载专家数据完成")
        print(f"{'='*60}")
        print(f"  转换数量: {self.expert_size}")
        print(f"  特征维度: {phi_s.shape[1]}")
        print(f"  phi_s 统计: min={phi_s.min():.4f}, max={phi_s.max():.4f}, mean={phi_s.mean():.4f}")
        print(f"  phi_s 样本[0] (前10值): {phi_s[0, :10]}")
        print(f"  phi_s 样本[1] (前10值): {phi_s[1, :10]}")
        print(f"{'='*60}\n")
    
    def load_expert_features_directly(
        self,
        expert_phi_s: np.ndarray,
        expert_phi_s_next: np.ndarray
    ) -> None:
        """
        Load pre-computed expert features directly.
        
        Args:
            expert_phi_s: Expert current state features, shape (N, 30)
            expert_phi_s_next: Expert next state features, shape (N, 30)
        """
        self.expert_phi_s = torch.from_numpy(expert_phi_s.astype(np.float32)).to(self.device)
        self.expert_phi_s_next = torch.from_numpy(expert_phi_s_next.astype(np.float32)).to(self.device)
        self.expert_size = expert_phi_s.shape[0]
        
        print(f"Loaded {self.expert_size} expert transitions")
    
    def load_all_expert_data(
        self,
        dataset_dir: str,
        verbose: bool = True
    ) -> int:
        """
        加载所有曲子的专家数据。
        
        Args:
            dataset_dir: 包含专家演示数据的目录路径
            verbose: 是否打印详细信息
            
        Returns:
            加载的曲子数量
        """
        # 使用 amp_utils 中的函数加载所有曲子
        phi_s, phi_s_next = extract_expert_transitions_from_all_songs(
            dataset_dir, verbose=verbose
        )
        
        # 存储到 buffer
        self.expert_phi_s = torch.from_numpy(phi_s).to(self.device)
        self.expert_phi_s_next = torch.from_numpy(phi_s_next).to(self.device)
        self.expert_size = phi_s.shape[0]
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"专家数据加载到 GPU 完成")
            print(f"{'='*60}")
            print(f"  转换数量: {self.expert_size}")
            print(f"  特征维度: {phi_s.shape[1]}")
            print(f"  phi_s 统计: min={phi_s.min():.4f}, max={phi_s.max():.4f}, mean={phi_s.mean():.4f}")
            print(f"{'='*60}\n")
        
        return self.expert_size
    
    def sample_policy(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a batch of policy transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (phi_s, phi_s_next), each shape (batch_size, 30)
        """
        if self.policy_size == 0:
            raise ValueError("Policy buffer is empty")
        
        indices = np.random.randint(0, self.policy_size, size=batch_size)
        
        phi_s = torch.from_numpy(self.policy_phi_s[indices]).to(self.device)
        phi_s_next = torch.from_numpy(self.policy_phi_s_next[indices]).to(self.device)
        
        return phi_s, phi_s_next
    
    def sample_expert(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a batch of expert transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (phi_s, phi_s_next), each shape (batch_size, 30)
        """
        if self.expert_size == 0:
            raise ValueError("Expert buffer is empty. Call load_expert_data first.")
        
        indices = torch.randint(0, self.expert_size, (batch_size,), device=self.device)
        
        phi_s = self.expert_phi_s[indices]
        phi_s_next = self.expert_phi_s_next[indices]
        
        return phi_s, phi_s_next
    
    def sample_mixed(
        self, 
        batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample equal batches from both policy and expert buffers.
        
        Args:
            batch_size: Number of transitions to sample from each buffer
            
        Returns:
            Tuple of (expert_phi_s, expert_phi_s_next, policy_phi_s, policy_phi_s_next)
        """
        expert_phi_s, expert_phi_s_next = self.sample_expert(batch_size)
        policy_phi_s, policy_phi_s_next = self.sample_policy(batch_size)
        
        return expert_phi_s, expert_phi_s_next, policy_phi_s, policy_phi_s_next
    
    def clear_policy_buffer(self) -> None:
        """Clear the policy buffer while keeping expert data."""
        self.policy_ptr = 0
        self.policy_size = 0


class AMPModule:
    """
    Main AMP module that manages discriminator training and reward computation.
    
    This class encapsulates:
    - Discriminator network and optimizer
    - AMP replay buffer
    - LSGAN loss with gradient penalty
    - Style reward computation
    
    Usage:
        1. Initialize with config
        2. Load expert data via buffer
        3. During rollout: collect (phi_s, phi_s_next) from environments
        4. Add transitions to buffer
        5. Compute style rewards for PPO
        6. Update discriminator
    """
    
    def __init__(self, config: AMPConfig):
        """
        Initialize the AMP module.
        
        Args:
            config: AMPConfig with hyperparameters
        """
        self.config = config
        self.device = config.device
        
        # Create discriminator
        self.discriminator = Discriminator(
            input_dim=config.disc_input_dim,
            hidden_dims=config.hidden_dims
        ).to(self.device)
        
        # Optimizer: SGD with momentum
        self.optimizer = optim.SGD(
            self.discriminator.parameters(),
            lr=config.lr_D,
            momentum=0.9
        )
        
        # Replay buffer
        self.buffer = AMPReplayBuffer(
            capacity=config.replay_buffer_size,
            feature_dim=config.feature_dim,
            device=self.device
        )
        
        # Training statistics
        self.train_steps = 0
        self._loss_history: List[float] = []
    
    def load_expert_data(
        self,
        demonstrations_lh: np.ndarray,
        demonstrations_rh: np.ndarray,
        wrist_included: bool = True
    ) -> None:
        """Load expert demonstration data into the buffer."""
        self.buffer.load_expert_data(demonstrations_lh, demonstrations_rh, wrist_included)
    
    def load_expert_features(
        self,
        expert_phi_s: np.ndarray,
        expert_phi_s_next: np.ndarray
    ) -> None:
        """Load pre-computed expert features directly."""
        self.buffer.load_expert_features_directly(expert_phi_s, expert_phi_s_next)
    
    def load_all_expert_data(
        self,
        dataset_dir: str,
        verbose: bool = True
    ) -> int:
        """
        加载所有曲子的专家数据。
        
        Args:
            dataset_dir: 包含专家演示数据的目录路径
            verbose: 是否打印详细信息
            
        Returns:
            加载的曲子数量
        """
        return self.buffer.load_all_expert_data(dataset_dir, verbose=verbose)
    
    def add_policy_transitions(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray
    ) -> None:
        """
        Add policy transitions to the buffer.
        
        Args:
            phi_s: Current state features, shape (N, 30) or (30,)
            phi_s_next: Next state features, shape (N, 30) or (30,)
        """
        if phi_s.ndim == 1:
            self.buffer.add_policy_transition(phi_s, phi_s_next)
        else:
            self.buffer.add_policy_transitions_batch(phi_s, phi_s_next)
    
    def compute_discriminator_loss(
        self,
        batch_size: Optional[int] = None,
        debug_print: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the discriminator loss (LSGAN + Gradient Penalty).
        
        L_D = L_LSGAN + L_GP
        
        L_LSGAN = E_{expert}[(D(φ) - 1)²] + E_{policy}[(D(φ) + 1)²]
        L_GP = (w_gp / 2) * E_{expert}[||∇_φ D(φ)||²]
        
        Args:
            batch_size: Batch size for sampling (default: config.batch_size_disc)
            debug_print: 是否打印调试信息
            
        Returns:
            Tuple of (total_loss, loss_dict with individual components)
        """
        if batch_size is None:
            batch_size = self.config.batch_size_disc
        
        # Sample from both buffers
        expert_phi_s, expert_phi_s_next, policy_phi_s, policy_phi_s_next = \
            self.buffer.sample_mixed(batch_size)
        
        # Build discriminator inputs: φ = [Φ(s), Φ(s')]
        expert_phi = torch.cat([expert_phi_s, expert_phi_s_next], dim=-1)
        policy_phi = torch.cat([policy_phi_s, policy_phi_s_next], dim=-1)
        
        # 调试打印
        if debug_print:
            self._print_feature_debug(expert_phi_s, expert_phi_s_next, 
                                      policy_phi_s, policy_phi_s_next)
        
        # Forward pass
        d_expert = self.discriminator(expert_phi)
        d_policy = self.discriminator(policy_phi)
        
        # LSGAN loss
        # Expert: want D(φ) ≈ 1  -> (D(φ) - 1)²
        # Policy: want D(φ) ≈ -1 -> (D(φ) + 1)²
        loss_expert = ((d_expert - 1) ** 2).mean()
        loss_policy = ((d_policy + 1) ** 2).mean()
        loss_lsgan = loss_expert + loss_policy
        
        # Gradient penalty (only on expert data)
        loss_gp = self.discriminator.compute_gradient_penalty(
            expert_phi, weight=self.config.w_gp
        )
        
        # Total loss
        total_loss = loss_lsgan + loss_gp
        
        # 计算准确率 (LSGAN 正确方法: 看输出更接近哪个 target)
        # LSGAN targets: expert=+1, policy=-1
        # 判断: |D - 1| < |D + 1| 则预测为 expert
        with torch.no_grad():
            # 对于 expert batch: 预测为 expert (更接近+1) 的比例
            expert_pred_is_expert = (torch.abs(d_expert - 1.0) < torch.abs(d_expert + 1.0))
            expert_acc = expert_pred_is_expert.float().mean().item()
            
            # 对于 policy batch: 预测为 policy (更接近-1) 的比例
            policy_pred_is_policy = (torch.abs(d_policy + 1.0) < torch.abs(d_policy - 1.0))
            policy_acc = policy_pred_is_policy.float().mean().item()
        
        loss_dict = {
            'loss_D': total_loss.item(),
            'loss_lsgan': loss_lsgan.item(),
            'loss_expert': loss_expert.item(),
            'loss_policy': loss_policy.item(),
            'loss_gp': loss_gp.item(),
            'd_expert_mean': d_expert.mean().item(),
            'd_policy_mean': d_policy.mean().item(),
            'expert_acc': expert_acc,
            'policy_acc': policy_acc,
        }
        
        return total_loss, loss_dict
    
    def update_discriminator(
        self,
        batch_size: Optional[int] = None,
        n_updates: int = 1,
        debug_print: bool = False
    ) -> Dict[str, float]:
        """
        Perform discriminator update(s).
        
        Args:
            batch_size: Batch size for sampling
            n_updates: Number of gradient steps
            debug_print: 是否打印调试信息（仅第一次更新时打印）
            
        Returns:
            Dictionary with average losses over updates
        """
        total_losses = {}
        
        for i in range(n_updates):
            self.optimizer.zero_grad()
            
            # 仅第一次更新时打印调试信息
            loss, loss_dict = self.compute_discriminator_loss(
                batch_size, 
                debug_print=(debug_print and i == 0)
            )
            
            loss.backward()
            self.optimizer.step()
            
            # Accumulate losses
            for k, v in loss_dict.items():
                total_losses[k] = total_losses.get(k, 0) + v
            
            self.train_steps += 1
            self._loss_history.append(loss.item())
        
        # Average losses
        for k in total_losses:
            total_losses[k] /= n_updates
        
        return total_losses
    
    def _print_feature_debug(
        self,
        expert_phi_s: torch.Tensor,
        expert_phi_s_next: torch.Tensor,
        policy_phi_s: torch.Tensor,
        policy_phi_s_next: torch.Tensor
    ) -> None:
        """打印专家和策略特征的调试信息"""
        print("\n" + "=" * 70)
        print("AMP 特征调试信息")
        print("=" * 70)
        
        # 转为 numpy 方便打印
        exp_s = expert_phi_s.cpu().numpy()
        exp_s_next = expert_phi_s_next.cpu().numpy()
        pol_s = policy_phi_s.cpu().numpy()
        pol_s_next = policy_phi_s_next.cpu().numpy()
        
        print(f"\n[Expert 特征] shape: {exp_s.shape}")
        print(f"  phi_s     - min: {exp_s.min():.4f}, max: {exp_s.max():.4f}, mean: {exp_s.mean():.4f}, std: {exp_s.std():.4f}")
        print(f"  phi_s_next- min: {exp_s_next.min():.4f}, max: {exp_s_next.max():.4f}, mean: {exp_s_next.mean():.4f}, std: {exp_s_next.std():.4f}")
        print(f"  样本 [0] phi_s (前10个值): {exp_s[0, :10]}")
        print(f"  样本 [0] phi_s_next (前10个值): {exp_s_next[0, :10]}")
        
        print(f"\n[Policy 特征] shape: {pol_s.shape}")
        print(f"  phi_s     - min: {pol_s.min():.4f}, max: {pol_s.max():.4f}, mean: {pol_s.mean():.4f}, std: {pol_s.std():.4f}")
        print(f"  phi_s_next- min: {pol_s_next.min():.4f}, max: {pol_s_next.max():.4f}, mean: {pol_s_next.mean():.4f}, std: {pol_s_next.std():.4f}")
        print(f"  样本 [0] phi_s (前10个值): {pol_s[0, :10]}")
        print(f"  样本 [0] phi_s_next (前10个值): {pol_s_next[0, :10]}")
        
        # 计算特征分布差异
        print(f"\n[Expert vs Policy 比较]")
        print(f"  phi_s mean 差异: {abs(exp_s.mean() - pol_s.mean()):.4f}")
        print(f"  phi_s std 差异: {abs(exp_s.std() - pol_s.std()):.4f}")
        
        # 计算欧氏距离
        dist = np.sqrt(((exp_s.mean(axis=0) - pol_s.mean(axis=0)) ** 2).sum())
        print(f"  均值向量欧氏距离: {dist:.4f}")
        
        print("=" * 70 + "\n")
    
    def print_buffer_stats(self) -> None:
        """打印 buffer 统计信息"""
        print("\n" + "=" * 70)
        print("AMP Buffer 统计")
        print("=" * 70)
        print(f"Expert buffer size: {self.buffer.expert_size}")
        print(f"Policy buffer size: {self.buffer.policy_size}")
        
        if self.buffer.expert_size > 0:
            exp_s = self.buffer.expert_phi_s.cpu().numpy()
            print(f"\n[Expert 数据]")
            print(f"  shape: {exp_s.shape}")
            print(f"  min: {exp_s.min():.4f}, max: {exp_s.max():.4f}")
            print(f"  mean: {exp_s.mean():.4f}, std: {exp_s.std():.4f}")
            print(f"  样本 [0]: {exp_s[0, :10]}...")
            print(f"  样本 [1]: {exp_s[1, :10]}...")
        
        if self.buffer.policy_size > 0:
            pol_s = self.buffer.policy_phi_s[:self.buffer.policy_size]
            print(f"\n[Policy 数据]")
            print(f"  shape: {pol_s.shape}")
            print(f"  min: {pol_s.min():.4f}, max: {pol_s.max():.4f}")
            print(f"  mean: {pol_s.mean():.4f}, std: {pol_s.std():.4f}")
            print(f"  样本 [0]: {pol_s[0, :10]}...")
            if self.buffer.policy_size > 1:
                print(f"  样本 [1]: {pol_s[1, :10]}...")
        
        print("=" * 70 + "\n")
    
    @torch.no_grad()
    def compute_style_reward(
        self,
        phi_s: Union[np.ndarray, torch.Tensor],
        phi_s_next: Union[np.ndarray, torch.Tensor]
    ) -> np.ndarray:
        """
        Compute style reward for transitions.
        
        r_S(s_t, s_{t+1}) = max(0, 1 - 0.25 * (d_t - 1)²)
        
        where d_t = D(Φ(s_t), Φ(s_{t+1}))
        
        This clamps the reward to [0, 1].
        
        Args:
            phi_s: Current state features, shape (N, 30) or (30,)
            phi_s_next: Next state features, shape (N, 30) or (30,)
            
        Returns:
            Style rewards, shape (N,) or scalar
        """
        # Convert to tensors if needed
        if isinstance(phi_s, np.ndarray):
            phi_s = torch.from_numpy(phi_s.astype(np.float32)).to(self.device)
            phi_s_next = torch.from_numpy(phi_s_next.astype(np.float32)).to(self.device)
        
        # Handle single transition
        squeeze = False
        if phi_s.dim() == 1:
            phi_s = phi_s.unsqueeze(0)
            phi_s_next = phi_s_next.unsqueeze(0)
            squeeze = True
        
        # Build discriminator input
        phi = torch.cat([phi_s, phi_s_next], dim=-1)
        
        # Get discriminator score
        d = self.discriminator(phi).squeeze(-1)  # (N,)
        
        # Compute style reward: r_S = max(0, 1 - scale * (d - 1)²)
        # scale 越小，奖励越宽松（更容易获得高奖励）
        scale = self.config.style_reward_scale
        r_style = torch.clamp(1.0 - scale * (d - 1) ** 2, min=0.0)
        
        # Convert to numpy
        r_style = r_style.cpu().numpy()
        
        if squeeze:
            r_style = r_style[0]
        
        return r_style
    
    @torch.no_grad()
    def compute_style_reward_batch(
        self,
        phi_s_batch: np.ndarray,
        phi_s_next_batch: np.ndarray
    ) -> np.ndarray:
        """
        Compute style rewards for a batch of transitions (optimized).
        
        Args:
            phi_s_batch: Current state features, shape (N, 30)
            phi_s_next_batch: Next state features, shape (N, 30)
            
        Returns:
            Style rewards, shape (N,)
        """
        return self.compute_style_reward(phi_s_batch, phi_s_next_batch)
    
    def compute_total_reward(
        self,
        task_rewards: np.ndarray,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray,
        w_G: Optional[float] = None,
        w_S: Optional[float] = None
    ) -> np.ndarray:
        """
        Compute total reward combining task and style rewards.
        
        r_t = w_G * r_G + w_S * r_S
        
        Args:
            task_rewards: Task rewards from environment, shape (N,)
            phi_s: Current state features, shape (N, 30)
            phi_s_next: Next state features, shape (N, 30)
            w_G: Task reward weight (default: config.w_G)
            w_S: Style reward weight (default: config.w_S)
            
        Returns:
            Total rewards, shape (N,)
        """
        if w_G is None:
            w_G = self.config.w_G
        if w_S is None:
            w_S = self.config.w_S
        
        style_rewards = self.compute_style_reward(phi_s, phi_s_next)
        
        total_rewards = w_G * task_rewards + w_S * style_rewards
        
        return total_rewards
    
    def save(self, path: Union[str, Path]) -> None:
        """Save discriminator state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_steps': self.train_steps,
            'config': self.config,
        }, path)
    
    def load(self, path: Union[str, Path]) -> None:
        """Load discriminator state."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_steps = checkpoint['train_steps']
    
    @property
    def policy_buffer_size(self) -> int:
        """Current size of policy buffer."""
        return self.buffer.policy_size
    
    @property
    def expert_buffer_size(self) -> int:
        """Size of expert buffer."""
        return self.buffer.expert_size


def create_amp_module(
    w_G: float = 0.5,
    w_S: float = 0.5,
    w_gp: float = 10.0,
    lr_D: float = 1e-4,
    replay_buffer_size: int = 100000,
    device: str = "cuda",
    **kwargs
) -> AMPModule:
    """
    Factory function to create an AMPModule with custom config.
    
    Args:
        w_G: Task reward weight
        w_S: Style reward weight
        w_gp: Gradient penalty weight
        lr_D: Discriminator learning rate
        replay_buffer_size: Size of replay buffer
        device: Device for tensors
        **kwargs: Additional config parameters
        
    Returns:
        Configured AMPModule
    """
    config = AMPConfig(
        w_G=w_G,
        w_S=w_S,
        w_gp=w_gp,
        lr_D=lr_D,
        replay_buffer_size=replay_buffer_size,
        device=device,
        **{k: v for k, v in kwargs.items() if hasattr(AMPConfig, k)}
    )
    
    return AMPModule(config)
