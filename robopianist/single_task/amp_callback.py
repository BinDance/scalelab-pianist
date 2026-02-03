"""AMP callback integration for Stable-Baselines3 PPO."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from amp import AMPConfig, AMPModule


class AMPCallback(BaseCallback):
    """SB3 callback that applies AMP reward shaping and discriminator updates."""
    
    def __init__(
        self,
        amp_module: AMPModule,
        verbose: int = 0,
        update_discriminator_every: int = 1,
        n_disc_updates: int = 1,
        log_interval: int = 10,
        save_path: Optional[str] = None,
        save_freq: int = 100,
        warmup_iters: int = 0,  # 预热迭代数，前期只用任务奖励
        total_iters: int = 1000,  # 总迭代数，用于动态权重调度
    ):
        """Initialize AMP callback state.

        Args:
            amp_module: AMP module instance used for reward/discriminator updates.
            verbose: Callback verbosity.
            update_discriminator_every: Update discriminator every N rollouts.
            n_disc_updates: Number of discriminator gradient steps per update.
            log_interval: Print interval in rollouts.
            save_path: Optional checkpoint directory.
            save_freq: Checkpoint interval in rollouts.
            warmup_iters: Warmup iterations before style reward ramp-up.
            total_iters: Planned total iterations for weight scheduling.
        """
        super().__init__(verbose)
        self.amp_module = amp_module
        self.update_discriminator_every = update_discriminator_every
        self.n_disc_updates = n_disc_updates
        self.log_interval = log_interval
        self.save_path = save_path
        self.save_freq = save_freq
        self.warmup_iters = warmup_iters
        self.total_iters = total_iters
        
        # 统计信息
        self.rollout_count = 0
        self._style_rewards_history: List[float] = []
        self._task_rewards_history: List[float] = []
        self._disc_loss_history: List[float] = []
        self.last_disc_loss_dict: Optional[Dict[str, float]] = None  # 存储最近的判别器指标
        
        # 当前动态权重
        self.current_w_G = amp_module.config.w_G
        self.current_w_S = amp_module.config.w_S
        
        # 当前 rollout 的特征缓冲
        self._phi_s_buffer: List[np.ndarray] = []
        self._phi_s_next_buffer: List[np.ndarray] = []
        self._task_rewards_buffer: List[float] = []
    
    def _on_training_start(self) -> None:
        """Hook called when training starts."""
        if self.verbose > 0:
            print("=" * 60)
            print("AMP Callback: Training started")
            print(f"  - Expert buffer size: {self.amp_module.expert_buffer_size}")
            print(f"  - Policy buffer size: {self.amp_module.policy_buffer_size}")
            print(f"  - w_G: {self.amp_module.config.w_G}")
            print(f"  - w_S: {self.amp_module.config.w_S}")
            print("=" * 60)
    
    def _on_rollout_start(self) -> None:
        """Hook called at rollout start."""
        # 清空缓冲区
        self._phi_s_buffer.clear()
        self._phi_s_next_buffer.clear()
        self._task_rewards_buffer.clear()
    
    def _on_step(self) -> bool:
        """Collect AMP features from info dict at every environment step.

        Returns:
            True to continue training, False to stop.
        """
        # 从 info 中获取 AMP 特征
        infos = self.locals.get('infos', [])
        
        for i, info in enumerate(infos):
            # 获取 AMP 特征
            phi_s = info.get('amp_phi_s')
            phi_s_next = info.get('amp_phi_s_next')
            task_reward = info.get('amp_task_reward')
            
            if phi_s is not None and phi_s_next is not None:
                self._phi_s_buffer.append(phi_s)
                self._phi_s_next_buffer.append(phi_s_next)
                if task_reward is not None:
                    self._task_rewards_buffer.append(task_reward)
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Apply AMP reward shaping and update the discriminator after rollout."""
        self.rollout_count += 1
        
        # 如果没有收集到特征，跳过
        if len(self._phi_s_buffer) == 0:
            if self.verbose > 0:
                print("[AMP] Warning: No AMP features collected in this rollout")
            return
        
        # 转换为 numpy 数组
        phi_s = np.array(self._phi_s_buffer, dtype=np.float32)
        phi_s_next = np.array(self._phi_s_next_buffer, dtype=np.float32)
        
        # ================================================================
        # 1. 计算风格奖励
        # ================================================================
        style_rewards = self.amp_module.compute_style_reward(phi_s, phi_s_next)
        
        # 记录统计
        avg_style_reward = np.mean(style_rewards)
        self._style_rewards_history.append(avg_style_reward)
        
        if len(self._task_rewards_buffer) > 0:
            avg_task_reward = np.mean(self._task_rewards_buffer)
            self._task_rewards_history.append(avg_task_reward)
        
        # ================================================================
        # 2. 修改 rollout buffer 中的奖励
        # ================================================================
        self._modify_rollout_rewards(style_rewards)
        
        # ================================================================
        # 3. 将转换添加到 AMP buffer
        # ================================================================
        self.amp_module.add_policy_transitions(phi_s, phi_s_next)
        
        # ================================================================
        # 4. 更新判别器
        # ================================================================
        disc_loss_dict = None
        if (self.rollout_count % self.update_discriminator_every == 0 and 
            self.amp_module.policy_buffer_size >= self.amp_module.config.batch_size_disc):
            
            # 仅第一次判别器更新时打印 AMP 特征调试信息。
            debug_print = (self.rollout_count == 1)
            
            disc_loss_dict = self.amp_module.update_discriminator(
                n_updates=self.n_disc_updates,
                debug_print=debug_print
            )
            self._disc_loss_history.append(disc_loss_dict['loss_D'])
            self.last_disc_loss_dict = disc_loss_dict  # 保存最近的判别器指标
            
            # 记录到 logger
            if self.logger is not None:
                self.logger.record("amp/disc_loss", disc_loss_dict['loss_D'])
                self.logger.record("amp/d_expert", disc_loss_dict['d_expert_mean'])
                self.logger.record("amp/d_policy", disc_loss_dict['d_policy_mean'])
                self.logger.record("amp/loss_gp", disc_loss_dict['loss_gp'])
                self.logger.record("amp/expert_acc", disc_loss_dict['expert_acc'])
                self.logger.record("amp/policy_acc", disc_loss_dict['policy_acc'])
        
        # ================================================================
        # 5. 日志记录
        # ================================================================
        if self.logger is not None:
            self.logger.record("amp/style_reward", avg_style_reward)
            self.logger.record("amp/policy_buffer_size", self.amp_module.policy_buffer_size)
            
            if len(self._task_rewards_buffer) > 0:
                self.logger.record("amp/task_reward", avg_task_reward)
        
        # 打印日志
        if self.verbose > 0 and self.rollout_count % self.log_interval == 0:
            log_msg = (f"[AMP Rollout {self.rollout_count}] "
                       f"Style R: {avg_style_reward:.4f}, "
                       f"Buffer: {self.amp_module.policy_buffer_size}")
            # 添加判别器信息（如果刚刚更新了判别器）
            if disc_loss_dict is not None:
                log_msg += (f"\n  D_expert: {disc_loss_dict['d_expert_mean']:.4f}, "
                           f"D_policy: {disc_loss_dict['d_policy_mean']:.4f}, "
                           f"Expert Acc: {disc_loss_dict['expert_acc']:.2%}, "
                           f"Policy Acc: {disc_loss_dict['policy_acc']:.2%}")
            print(log_msg)
        
        # ================================================================
        # 6. 保存检查点
        # ================================================================
        if self.save_path and self.rollout_count % self.save_freq == 0:
            self._save_checkpoint()
    
    def _compute_dynamic_weights(self) -> Tuple[float, float]:
        """Compute current task/style reward weights."""
        base_w_G = self.amp_module.config.w_G
        base_w_S = self.amp_module.config.w_S
        
        if self.rollout_count < self.warmup_iters:
            # 预热期：只用任务奖励
            return 1.0, 0.0
        
        # 预热后：线性增加风格奖励权重
        warmup_progress = (self.rollout_count - self.warmup_iters) / max(1, self.total_iters - self.warmup_iters)
        warmup_progress = min(1.0, warmup_progress * 2)  # 在一半的训练时间内达到目标权重
        
        w_S = base_w_S * warmup_progress
        w_G = 1.0 - w_S  # 保持 w_G + w_S = 1
        
        return w_G, w_S
    
    def _modify_rollout_rewards(self, style_rewards: np.ndarray) -> None:
        """Rewrite rollout rewards using dynamic task/style weighting."""
        rollout_buffer = self.model.rollout_buffer
        
        # 计算动态权重
        w_G, w_S = self._compute_dynamic_weights()
        self.current_w_G = w_G
        self.current_w_S = w_S
        
        # 获取 buffer 中的奖励
        buffer_rewards = rollout_buffer.rewards
        
        # 获取有效的步数
        n_steps = rollout_buffer.buffer_size
        n_envs = rollout_buffer.n_envs
        total_steps = n_steps * n_envs
        
        # 确保 style_rewards 大小匹配
        if len(style_rewards) >= total_steps:
            style_rewards_reshaped = style_rewards[:total_steps].reshape(n_steps, n_envs)
        else:
            # 如果收集的特征不足，用零填充
            style_rewards_padded = np.zeros(total_steps, dtype=np.float32)
            style_rewards_padded[:len(style_rewards)] = style_rewards
            style_rewards_reshaped = style_rewards_padded.reshape(n_steps, n_envs)
        
        # 修改奖励：保留原始任务奖励的权重，加上风格奖励
        # 原始奖励已经是任务奖励，我们需要重新加权
        rollout_buffer.rewards = w_G * buffer_rewards + w_S * style_rewards_reshaped
    
    def _save_checkpoint(self) -> None:
        """Persist AMP checkpoint if checkpointing is enabled."""
        if self.save_path:
            path = Path(self.save_path)
            path.mkdir(parents=True, exist_ok=True)
            self.amp_module.save(path / f"amp_checkpoint_{self.rollout_count}.pt")
    
    def _on_training_end(self) -> None:
        """Hook called when training ends."""
        if self.verbose > 0:
            print("=" * 60)
            print("AMP Callback: Training ended")
            print(f"  - Total rollouts: {self.rollout_count}")
            print(f"  - Final policy buffer size: {self.amp_module.policy_buffer_size}")
            if self._style_rewards_history:
                print(f"  - Avg style reward (last 100): {np.mean(self._style_rewards_history[-100:]):.4f}")
            print("=" * 60)
        
        # 保存最终模型
        if self.save_path:
            self.amp_module.save(Path(self.save_path) / "amp_final.pt")


class AMPRewardWrapper:
    """
    替代方案：通过包装 VecEnv 来修改奖励。
    
    这个包装器在主进程中运行，可以访问 GPU。
    它会自动计算风格奖励并修改环境返回的奖励。
    
    使用方法：
        vec_env = AMPRewardWrapper(vec_env, amp_module)
    """
    
    def __init__(
        self,
        vec_env: VecEnv,
        amp_module: AMPModule,
        add_to_buffer: bool = True,
    ):
        """
        Args:
            vec_env: Vectorized environment
            amp_module: AMP module for reward computation
            add_to_buffer: Whether to add transitions to AMP buffer
        """
        self.vec_env = vec_env
        self.amp_module = amp_module
        self.add_to_buffer = add_to_buffer
        
        # 代理属性
        self.observation_space = vec_env.observation_space
        self.action_space = vec_env.action_space
        self.num_envs = vec_env.num_envs
    
    def reset(self):
        """Reset all environments."""
        return self.vec_env.reset()
    
    def step(self, actions):
        """
        Step environments and modify rewards.
        """
        obs, rewards, dones, infos = self.vec_env.step(actions)
        
        # 收集 AMP 特征
        phi_s_list = []
        phi_s_next_list = []
        valid_indices = []
        
        for i, info in enumerate(infos):
            phi_s = info.get('amp_phi_s')
            phi_s_next = info.get('amp_phi_s_next')
            
            if phi_s is not None and phi_s_next is not None:
                phi_s_list.append(phi_s)
                phi_s_next_list.append(phi_s_next)
                valid_indices.append(i)
        
        # 计算风格奖励并修改总奖励
        if len(phi_s_list) > 0:
            phi_s = np.array(phi_s_list, dtype=np.float32)
            phi_s_next = np.array(phi_s_next_list, dtype=np.float32)
            
            # 计算风格奖励
            style_rewards = self.amp_module.compute_style_reward(phi_s, phi_s_next)
            
            # 修改奖励
            w_G = self.amp_module.config.w_G
            w_S = self.amp_module.config.w_S
            
            for j, i in enumerate(valid_indices):
                task_reward = infos[i].get('amp_task_reward', rewards[i])
                rewards[i] = w_G * task_reward + w_S * style_rewards[j]
                
                # 添加风格奖励到 info
                infos[i]['style_reward'] = style_rewards[j]
            
            # 添加到 buffer
            if self.add_to_buffer:
                self.amp_module.add_policy_transitions(phi_s, phi_s_next)
        
        return obs, rewards, dones, infos
    
    def close(self):
        return self.vec_env.close()
    
    def __getattr__(self, name):
        return getattr(self.vec_env, name)


def create_amp_callback(
    expert_demo_lh: np.ndarray,
    expert_demo_rh: np.ndarray,
    w_G: float = 0.5,
    w_S: float = 0.5,
    w_gp: float = 10.0,
    lr_D: float = 1e-4,
    device: str = "cuda",
    verbose: int = 1,
    save_path: Optional[str] = None,
) -> AMPCallback:
    """
    工厂函数：创建配置好的 AMP 回调。
    
    Args:
        expert_demo_lh: 左手专家演示数据
        expert_demo_rh: 右手专家演示数据
        w_G: 任务奖励权重
        w_S: 风格奖励权重
        w_gp: 梯度惩罚权重
        lr_D: 判别器学习率
        device: 设备
        verbose: 详细程度
        save_path: 保存路径
        
    Returns:
        配置好的 AMPCallback
    """
    # 创建 AMP 配置
    config = AMPConfig(
        w_G=w_G,
        w_S=w_S,
        w_gp=w_gp,
        lr_D=lr_D,
        device=device,
    )
    
    # 创建 AMP 模块
    amp_module = AMPModule(config)
    
    # 加载专家数据
    amp_module.load_expert_data(expert_demo_lh, expert_demo_rh)
    
    # 创建回调
    callback = AMPCallback(
        amp_module=amp_module,
        verbose=verbose,
        save_path=save_path,
    )
    
    return callback
