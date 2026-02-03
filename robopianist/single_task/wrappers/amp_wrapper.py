"""
AMP Environment Wrapper for Feature Extraction.

This wrapper extracts AMP features Φ(s) from the environment and adds them to the info dict.
It runs in subprocess environments (CPU only) and is multiprocess-safe.

The main process collects these features to:
1. Compute style rewards
2. Train the discriminator
"""

import collections
from typing import Optional

import dm_env
import numpy as np
from dm_env_wrappers import EnvironmentWrapper

from amp.amp_utils import compute_amp_features_simple, get_feature_dim


class AMPWrapper(EnvironmentWrapper):
    """Extract AMP features per step and append them to observations."""
    
    def __init__(
        self,
        environment: dm_env.Environment,
        feature_dim: int = None,
    ) -> None:
        """Initialize wrapper state.

        Args:
            environment: Base dm_env environment.
            feature_dim: Optional feature dimension. Auto-detected when omitted.
        """
        super().__init__(environment)
        self._feature_dim = feature_dim if feature_dim is not None else get_feature_dim()
        self._prev_phi: Optional[np.ndarray] = None
        
        # 添加 AMP 特征到观测规格（可选）
        self._wrapped_observation_spec = self._environment.observation_spec()
        self._observation_spec = collections.OrderedDict()
        self._observation_spec.update(self._wrapped_observation_spec)
    
    def observation_spec(self):
        return self._observation_spec
    
    def reset(self) -> dm_env.TimeStep:
        """Reset environment and extract initial features."""
        timestep = self._environment.reset()
        
        # Extract initial features
        self._prev_phi = self._extract_features()
        
        return timestep
    
    def step(self, action) -> dm_env.TimeStep:
        """Step environment and extract AMP features."""
        timestep = self._environment.step(action)
        
        # Extract current features
        phi_current = self._extract_features()
        
        # Store transition in timestep (via observation or info)
        # We'll add this to a custom attribute that can be accessed
        timestep = self._add_amp_info(timestep, self._prev_phi, phi_current)
        
        # Update previous features
        self._prev_phi = phi_current
        
        return timestep
    
    def _extract_features(self) -> np.ndarray:
        """Extract AMP feature vector from current simulator state."""
        physics = self.physics
        
        # 获取手腕位置
        try:
            lh_wrist_pos = physics.named.data.site_xpos["lh_shadow_hand/wrist_site"].copy()
            rh_wrist_pos = physics.named.data.site_xpos["rh_shadow_hand/wrist_site"].copy()
        except KeyError:
            lh_wrist_pos = np.zeros(3, dtype=np.float32)
            rh_wrist_pos = np.zeros(3, dtype=np.float32)
        
        # 获取指尖位置
        lh_fingertips = np.array(
            physics.bind(self.task.left_hand.fingertip_sites).xpos
        ).flatten().astype(np.float32)
        rh_fingertips = np.array(
            physics.bind(self.task.right_hand.fingertip_sites).xpos
        ).flatten().astype(np.float32)
        
        # 计算 AMP 特征（世界坐标差分）
        phi = compute_amp_features_simple(
            lh_wrist_pos.astype(np.float32), 
            lh_fingertips,
            rh_wrist_pos.astype(np.float32), 
            rh_fingertips
        )
        
        return phi
    
    def _add_amp_info(
        self, 
        timestep: dm_env.TimeStep, 
        phi_s: np.ndarray, 
        phi_s_next: np.ndarray
    ) -> dm_env.TimeStep:
        """Attach AMP transition features to timestep observation."""
        # 创建包含 AMP 信息的新观测
        new_observation = collections.OrderedDict(timestep.observation)
        new_observation['amp_phi_s'] = phi_s
        new_observation['amp_phi_s_next'] = phi_s_next
        new_observation['amp_task_reward'] = timestep.reward
        
        return timestep._replace(observation=new_observation)
    
    def get_amp_features(self) -> np.ndarray:
        """Get current AMP features (for debugging/visualization)."""
        return self._extract_features()


class AMPGymWrapper:
    """Gym wrapper that places AMP features into the ``info`` dict."""
    
    def __init__(self, env, feature_dim: int = None):
        """
        Args:
            env: Gymnasium environment (after Dm2GymWrapper)
            feature_dim: Dimension of AMP features (auto-detected if None)
        """
        self.env = env
        self._feature_dim = feature_dim if feature_dim is not None else get_feature_dim()
        self._prev_phi: Optional[np.ndarray] = None
        
        # 获取底层 dm_env 环境以访问 physics
        self._dm_env = self._get_dm_env(env)
    
    def _get_dm_env(self, env):
        """Recursively retrieve inner dm_env object with physics access."""
        if hasattr(env, 'env'):
            return self._get_dm_env(env.env)
        elif hasattr(env, '_environment'):
            return env._environment if hasattr(env._environment, 'physics') else self._get_dm_env(env._environment)
        return env
    
    @property
    def observation_space(self):
        return self.env.observation_space
    
    @property
    def action_space(self):
        return self.env.action_space
    
    # def reset(self, **kwargs):
    #     obs, info = self.env.reset(**kwargs)
        
    #     # Extract initial features
    #     self._prev_phi = self._extract_features()
        
    #     # Add to info
    #     info['amp_phi_s'] = None
    #     info['amp_phi_s_next'] = self._prev_phi.copy()
        
    #     return obs, info
    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)

        # 兼容：reset 可能返回 obs 或 (obs, info)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        # 关键兜底：info 可能是 None
        if info is None:
            info = {}

        self._prev_phi = self._extract_features()

        info['amp_phi_s'] = None
        info['amp_phi_s_next'] = None if self._prev_phi is None else self._prev_phi.copy()

        return obs, info

    
    # def step(self, action):
    #     obs, reward, terminated, truncated, info = self.env.step(action)
        
    #     # Extract current features
    #     phi_current = self._extract_features()
        
    #     # Add AMP info
    #     info['amp_phi_s'] = self._prev_phi.copy() if self._prev_phi is not None else None
    #     info['amp_phi_s_next'] = phi_current.copy()
    #     info['amp_task_reward'] = reward
        
    #     # Update previous
    #     self._prev_phi = phi_current
        
    #     return obs, reward, terminated, truncated, info
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if info is None:
            info = {}

        phi_current = self._extract_features()

        info['amp_phi_s'] = None if self._prev_phi is None else self._prev_phi.copy()
        info['amp_phi_s_next'] = None if phi_current is None else phi_current.copy()
        info['amp_task_reward'] = reward

        self._prev_phi = phi_current
        return obs, reward, terminated, truncated, info

    
    def _extract_features(self) -> np.ndarray:
        """
        提取 AMP 特征（世界坐标差分）。
        
        特征 = 指尖位置 - 手腕位置（世界坐标系下）
        """
        dm_env = self._dm_env
        
        if hasattr(dm_env, 'physics') and hasattr(dm_env, 'task'):
            physics = dm_env.physics
            task = dm_env.task
        else:
            return np.zeros(self._feature_dim, dtype=np.float32)
        
        try:
            # 获取手腕位置
            lh_wrist_pos = physics.named.data.site_xpos["lh_shadow_hand/wrist_site"].copy()
            rh_wrist_pos = physics.named.data.site_xpos["rh_shadow_hand/wrist_site"].copy()
            
            # 获取指尖位置
            lh_fingertips = np.array(
                physics.bind(task.left_hand.fingertip_sites).xpos
            ).flatten().astype(np.float32)
            rh_fingertips = np.array(
                physics.bind(task.right_hand.fingertip_sites).xpos
            ).flatten().astype(np.float32)
            
            # 计算 AMP 特征（世界坐标差分）
            phi = compute_amp_features_simple(
                lh_wrist_pos.astype(np.float32),
                lh_fingertips,
                rh_wrist_pos.astype(np.float32),
                rh_fingertips
            )
            
            return phi
            
        except Exception as e:
            return np.zeros(self._feature_dim, dtype=np.float32)
    
    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)
    
    def close(self):
        return self.env.close()
    
    def __getattr__(self, name):
        return getattr(self.env, name)
