"""
AMP Feature Extraction Utilities.

This module provides CPU/Numpy-based feature extraction for AMP (Adversarial Motion Priors).
The feature function Φ(s) computes relative fingertip positions (world coordinate differences).

IMPORTANT: All functions in this module are designed to run on CPU only and are safe
for use in multiprocessing environments (e.g., SubprocVecEnv).

Note:
    由于专家数据没有手腕旋转信息（四元数全为 identity），我们直接使用世界坐标差分：
    Φ(s) = fingertip_pos - wrist_pos
    这比使用旋转矩阵更简单高效，且与专家数据保持一致。
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any


# =============================================================================
# 简化版特征提取（推荐使用）- 只使用 xy 坐标差分
# =============================================================================
# 
# 注意: 专家数据的 z 坐标是量化的（只有 0 和 0.045 两个值），
# 这导致特征的 z 分量只有 0 或 -0.045，判别器可以轻易通过这个区分。
# 因此我们只使用 xy 坐标计算特征。
#

# 配置：是否只使用 XY 坐标（忽略 Z）
USE_XY_ONLY = True  # 设为 False 则使用完整 xyz（但专家z轴是量化的，建议True）

# 特征归一化参数（基于专家数据统计）
# 这些值应该根据专家数据计算得到
FEATURE_MEAN = None  # 将在加载专家数据时设置
FEATURE_STD = None   # 将在加载专家数据时设置
NORMALIZE_FEATURES = False


def set_normalization_params(mean: np.ndarray, std: np.ndarray) -> None:
    """设置特征归一化参数"""
    global FEATURE_MEAN, FEATURE_STD
    FEATURE_MEAN = mean.astype(np.float32)
    FEATURE_STD = std.astype(np.float32)
    # 防止除零
    FEATURE_STD = np.maximum(FEATURE_STD, 1e-6)
    print(f"[AMP] 设置归一化参数: mean shape={FEATURE_MEAN.shape}, std shape={FEATURE_STD.shape}")


def normalize_features(features: np.ndarray) -> np.ndarray:
    """对特征进行归一化 (如果启用)"""
    if not NORMALIZE_FEATURES or FEATURE_MEAN is None or FEATURE_STD is None:
        return features
    return (features - FEATURE_MEAN) / FEATURE_STD


def denormalize_features(features: np.ndarray) -> np.ndarray:
    """反归一化特征"""
    if not NORMALIZE_FEATURES or FEATURE_MEAN is None or FEATURE_STD is None:
        return features
    return features * FEATURE_STD + FEATURE_MEAN


def compute_hand_features_simple(
    wrist_pos: np.ndarray,
    fingertip_positions: np.ndarray
) -> np.ndarray:
    """
    计算单手的 AMP 特征（简化版，世界坐标差分）。
    
    特征 = 指尖位置 - 手腕位置（世界坐标系下）
    
    Args:
        wrist_pos: 手腕位置, shape (3,)
        fingertip_positions: 5个指尖位置, shape (5, 3) 或 (15,)
        
    Returns:
        手部特征 Φ_hand, shape (10,) 如果 USE_XY_ONLY=True, 否则 (15,)
    """
    # Reshape if flattened
    if fingertip_positions.ndim == 1:
        fingertip_positions = fingertip_positions.reshape(5, 3)
    
    # 直接计算世界坐标差分: p_rel = fingertip - wrist
    relative_positions = fingertip_positions - wrist_pos  # (5, 3)
    
    if USE_XY_ONLY:
        # 只使用 xy 坐标 (忽略 z 坐标，因为专家数据的 z 是量化的)
        relative_positions = relative_positions[:, :2]  # (5, 2)
    
    return relative_positions.flatten().astype(np.float32)


def compute_amp_features_simple(
    left_wrist_pos: np.ndarray,
    left_fingertips: np.ndarray,
    right_wrist_pos: np.ndarray,
    right_fingertips: np.ndarray,
    normalize: bool = True
) -> np.ndarray:
    """
    计算双手的 AMP 特征（简化版，世界坐标差分）。
    
    总特征维度: 20 (每只手 10) 如果 USE_XY_ONLY=True
               30 (每只手 15) 如果 USE_XY_ONLY=False
    
    Args:
        left_wrist_pos: 左手腕位置, shape (3,)
        left_fingertips: 左手指尖位置, shape (15,) 或 (5, 3)
        right_wrist_pos: 右手腕位置, shape (3,)
        right_fingertips: 右手指尖位置, shape (15,) 或 (5, 3)
        normalize: 是否应用归一化 (默认 True)
        
    Returns:
        完整特征 Φ(s), shape (20,) 或 (30,)
    """
    phi_left = compute_hand_features_simple(left_wrist_pos, left_fingertips)
    phi_right = compute_hand_features_simple(right_wrist_pos, right_fingertips)
    
    features = np.concatenate([phi_left, phi_right]).astype(np.float32)
    
    # 应用归一化
    if normalize:
        features = normalize_features(features)
    
    return features


def get_feature_dim() -> int:
    """获取特征维度"""
    return 20 if USE_XY_ONLY else 30


# =============================================================================
# 兼容旧接口（保留 quaternion 参数但忽略）
# =============================================================================

def compute_amp_features(
    left_wrist_pos: np.ndarray,
    left_wrist_quat: np.ndarray,  # 保留参数但忽略
    left_fingertips: np.ndarray,
    right_wrist_pos: np.ndarray,
    right_wrist_quat: np.ndarray,  # 保留参数但忽略
    right_fingertips: np.ndarray
) -> np.ndarray:
    """
    计算双手的 AMP 特征（兼容旧接口）。
    
    注意: quaternion 参数被忽略，直接使用世界坐标差分。
    
    Args:
        left_wrist_pos: 左手腕位置, shape (3,)
        left_wrist_quat: [已忽略] 左手腕四元数
        left_fingertips: 左手指尖位置, shape (15,) 或 (5, 3)
        right_wrist_pos: 右手腕位置, shape (3,)
        right_wrist_quat: [已忽略] 右手腕四元数
        right_fingertips: 右手指尖位置, shape (15,) 或 (5, 3)
        
    Returns:
        完整特征 Φ(s) = [Φ_left, Φ_right], shape (30,)
    """
    # 直接调用简化版，忽略 quaternion
    return compute_amp_features_simple(
        left_wrist_pos, left_fingertips,
        right_wrist_pos, right_fingertips
    )


# =============================================================================
# 旧版函数（保留用于向后兼容，但内部使用简化实现）
# =============================================================================

def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.
    [保留用于向后兼容]
    """
    w, x, y, z = quat
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/norm, x/norm, y/norm, z/norm
    
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float32)
    
    return R


def compute_hand_features(
    wrist_pos: np.ndarray,
    wrist_quat: np.ndarray,
    fingertip_positions: np.ndarray
) -> np.ndarray:
    """
    Compute AMP features for a single hand.
    [保留用于向后兼容，内部使用简化实现]
    """
    # 直接调用简化版，忽略 quaternion
    return compute_hand_features_simple(wrist_pos, fingertip_positions)


def compute_discriminator_input(phi_s: np.ndarray, phi_s_next: np.ndarray) -> np.ndarray:
    """
    Compute discriminator input from consecutive state features.
    
    Args:
        phi_s: Current state features Φ(s_t), shape (30,)
        phi_s_next: Next state features Φ(s_{t+1}), shape (30,)
        
    Returns:
        Discriminator input φ_t = [Φ(s_t), Φ(s_{t+1})], shape (60,)
    """
    return np.concatenate([phi_s, phi_s_next]).astype(np.float32)


class AMPFeatureExtractor:
    """
    Feature extractor for AMP that can be used in environment wrappers.
    
    This class provides methods to extract AMP features from MuJoCo physics
    and is designed to be CPU-safe for use in subprocess environments.
    
    Usage in environment wrapper:
        1. Call extract_features() at each step to get Φ(s)
        2. Store phi_s and phi_s_next in info dict
        3. Main process collects these for discriminator training
    """
    
    def __init__(self):
        self._prev_phi: Optional[np.ndarray] = None
    
    def reset(self):
        """Reset the feature extractor at episode start."""
        self._prev_phi = None
    
    def extract_features_from_physics(
        self,
        physics,
        left_hand,
        right_hand,
        left_wrist_site_name: str = "lh_shadow_hand/wrist_site",
        right_wrist_site_name: str = "rh_shadow_hand/wrist_site"
    ) -> np.ndarray:
        """
        Extract AMP features from MuJoCo physics.
        
        使用世界坐标差分: Φ(s) = fingertip_pos - wrist_pos
        
        Args:
            physics: MuJoCo physics object
            left_hand: Left hand model with fingertip_sites attribute
            right_hand: Right hand model with fingertip_sites attribute
            left_wrist_site_name: Name of left wrist site in physics
            right_wrist_site_name: Name of right wrist site in physics
            
        Returns:
            State features Φ(s), shape (30,)
        """
        # Get wrist positions
        left_wrist_pos = physics.named.data.site_xpos[left_wrist_site_name].copy()
        right_wrist_pos = physics.named.data.site_xpos[right_wrist_site_name].copy()
        
        # Get fingertip positions
        left_fingertips = np.array(physics.bind(left_hand.fingertip_sites).xpos).flatten()
        right_fingertips = np.array(physics.bind(right_hand.fingertip_sites).xpos).flatten()
        
        # 直接使用世界坐标差分
        return compute_amp_features_simple(
            left_wrist_pos, left_fingertips,
            right_wrist_pos, right_fingertips
        )
    
    def extract_features_from_raw(
        self,
        left_wrist_pos: np.ndarray,
        left_fingertips: np.ndarray,
        right_wrist_pos: np.ndarray,
        right_fingertips: np.ndarray
    ) -> np.ndarray:
        """
        Extract AMP features from raw numpy arrays.
        
        使用世界坐标差分: Φ(s) = fingertip_pos - wrist_pos
        
        Args:
            left_wrist_pos: Left wrist position, shape (3,)
            left_fingertips: Left fingertip positions, shape (15,) or (5, 3)
            right_wrist_pos: Right wrist position, shape (3,)
            right_fingertips: Right fingertip positions, shape (15,) or (5, 3)
            
        Returns:
            State features Φ(s), shape (30,)
        """
        return compute_amp_features_simple(
            left_wrist_pos, left_fingertips,
            right_wrist_pos, right_fingertips
        )
    
    def step(
        self,
        phi_current: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Process a step and return discriminator input if available.
        
        Args:
            phi_current: Current state features Φ(s_t), shape (30,)
            
        Returns:
            Tuple of:
                - phi_current: Current features (for storage)
                - phi_prev: Previous features (None if first step)
                - disc_input: Discriminator input [Φ(s_{t-1}), Φ(s_t)] or None
        """
        phi_prev = self._prev_phi
        disc_input = None
        
        if phi_prev is not None:
            disc_input = compute_discriminator_input(phi_prev, phi_current)
        
        self._prev_phi = phi_current.copy()
        
        return phi_current, phi_prev, disc_input


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to quaternion.
    
    Args:
        R: Rotation matrix, shape (3, 3)
        
    Returns:
        Quaternion in [w, x, y, z] format, shape (4,)
    """
    # Ensure R is (3, 3)
    R = R.reshape(3, 3)
    
    # Shepperd's method
    trace = np.trace(R)
    
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    
    quat = np.array([w, x, y, z], dtype=np.float32)
    # Normalize
    quat = quat / np.linalg.norm(quat)
    
    return quat


def extract_expert_features_from_demonstration(
    demonstrations_lh: np.ndarray,
    demonstrations_rh: np.ndarray,
    wrist_included: bool = True
) -> np.ndarray:
    """
    Extract AMP features from pre-recorded demonstration data.
    
    This function processes demonstration trajectories to extract features
    suitable for the AMP discriminator.
    
    Supports two input formats:
    1. Raw format (T, 8, 6): 
       - 8 rows: [x, y, z, qw, qx, qy, qz, key_pressed]
       - 6 cols: [wrist, 5 fingertips]
       - Will automatically extract xyz coordinates (rows 0-2)
       
    2. Preprocessed format (T, 3, 6):
       - 3 rows: [x, y, z] coordinates
       - 6 cols: [wrist, 5 fingertips]
    
    Args:
        demonstrations_lh: Left hand demonstrations, shape (T, 8, 6) or (T, 3, 6)
        demonstrations_rh: Right hand demonstrations, same format
        wrist_included: If True, first column is wrist position
        
    Returns:
        Expert features for each timestep, shape (T, 30)
    """
    T = demonstrations_lh.shape[0]
    feature_dim = get_feature_dim()
    features = np.zeros((T, feature_dim), dtype=np.float32)
    
    # 自动检测并处理数据格式
    # 原始格式 (T, 8, 6) -> 提取 xyz 坐标 (前3行)
    if demonstrations_lh.shape[1] == 8:
        demonstrations_lh = demonstrations_lh[:, :3, :]  # (T, 3, 6)
        demonstrations_rh = demonstrations_rh[:, :3, :]
    elif demonstrations_lh.shape[1] != 3:
        raise ValueError(
            f"Unexpected demonstration shape: {demonstrations_lh.shape}. "
            f"Expected (T, 8, 6) or (T, 3, 6)"
        )
    
    for t in range(T):
        if wrist_included:
            # demonstrations shape: (T, 3, 6) -> [xyz_coords, wrist+5_fingertips]
            # 第一列 (index 0) 是 wrist，后面5列是指尖
            lh_wrist = demonstrations_lh[t, :, 0]  # (3,) - wrist 的 xyz
            lh_fingertips = demonstrations_lh[t, :, 1:].T.flatten()  # (15,) - 5指尖的xyz
            rh_wrist = demonstrations_rh[t, :, 0]
            rh_fingertips = demonstrations_rh[t, :, 1:].T.flatten()
        else:
            # No wrist, assume zero wrist position
            lh_wrist = np.zeros(3, dtype=np.float32)
            lh_fingertips = demonstrations_lh[t].flatten()
            rh_wrist = np.zeros(3, dtype=np.float32)
            rh_fingertips = demonstrations_rh[t].flatten()
        
        # 直接使用世界坐标差分（未归一化）
        features[t] = compute_amp_features_simple(
            lh_wrist, lh_fingertips,
            rh_wrist, rh_fingertips,
            normalize=False  # 先不归一化，等计算完统计量再归一化
        )
    
    # 计算并设置归一化参数
    if NORMALIZE_FEATURES:
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        set_normalization_params(mean, std)
        # 对专家特征进行归一化
        features = normalize_features(features)
        print(f"[AMP] 专家特征已归一化: mean≈0, std≈1")
    
    return features


def build_expert_transition_pairs(
    expert_features: np.ndarray,
    episode_ends: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (phi_s, phi_s_next) pairs from expert demonstration features.
    
    Args:
        expert_features: Features for each timestep, shape (T, 30)
        episode_ends: Indices where episodes end (exclusive). If None,
                     treats entire array as single episode.
                     
    Returns:
        Tuple of (phi_s, phi_s_next), each shape (N, 30) where N = valid pairs
    """
    T = expert_features.shape[0]
    
    if episode_ends is None:
        # Single episode
        phi_s = expert_features[:-1]
        phi_s_next = expert_features[1:]
    else:
        # Multiple episodes - avoid transitions across episode boundaries
        phi_s_list = []
        phi_s_next_list = []
        
        prev_end = 0
        for end in episode_ends:
            if end > prev_end + 1:  # At least 2 timesteps in episode
                episode_features = expert_features[prev_end:end]
                phi_s_list.append(episode_features[:-1])
                phi_s_next_list.append(episode_features[1:])
            prev_end = end
        
        phi_s = np.concatenate(phi_s_list, axis=0)
        phi_s_next = np.concatenate(phi_s_next_list, axis=0)
    
    return phi_s.astype(np.float32), phi_s_next.astype(np.float32)


def load_all_expert_demonstrations(
    dataset_dir: str,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载所有曲子的专家演示数据并提取AMP特征。
    
    扫描 dataset_dir 目录下所有的 *_left_hand_action_list.npy 和对应的
    *_right_hand_action_list.npy 文件，提取特征并合并。
    
    Args:
        dataset_dir: 包含专家演示数据的目录路径
        verbose: 是否打印详细信息
        
    Returns:
        Tuple of:
            - all_features: 所有曲子的特征, shape (total_T, feature_dim)
            - episode_ends: 每个曲子结束的索引 (exclusive), shape (num_songs,)
            - song_names: 曲子名称列表
    """
    import os
    from pathlib import Path
    
    dataset_path = Path(dataset_dir)
    
    # 找到所有左手数据文件
    left_files = sorted([f for f in os.listdir(dataset_path) 
                        if f.endswith('_left_hand_action_list.npy')])
    
    if len(left_files) == 0:
        raise ValueError(f"No expert demonstration files found in {dataset_dir}")
    
    all_features_list = []
    episode_ends_list = []
    song_names = []
    total_timesteps = 0
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"加载所有专家演示数据")
        print(f"{'='*60}")
        print(f"数据目录: {dataset_dir}")
        print(f"找到 {len(left_files)} 个曲子")
    
    for left_file in left_files:
        # 提取曲子名称
        song_name = left_file.replace('_left_hand_action_list.npy', '')
        right_file = f"{song_name}_right_hand_action_list.npy"
        
        # 检查右手文件是否存在
        if not (dataset_path / right_file).exists():
            if verbose:
                print(f"  [跳过] {song_name}: 缺少右手数据")
            continue
        
        try:
            # 加载数据
            lh_data = np.load(dataset_path / left_file)
            rh_data = np.load(dataset_path / right_file)
            
            # 确保左右手数据长度一致
            if lh_data.shape[0] != rh_data.shape[0]:
                if verbose:
                    print(f"  [跳过] {song_name}: 左右手数据长度不一致 ({lh_data.shape[0]} vs {rh_data.shape[0]})")
                continue
            
            # 提取特征
            features = extract_expert_features_from_demonstration(lh_data, rh_data)
            
            all_features_list.append(features)
            total_timesteps += features.shape[0]
            episode_ends_list.append(total_timesteps)
            song_names.append(song_name)
            
        except Exception as e:
            if verbose:
                print(f"  [错误] {song_name}: {str(e)}")
            continue
    
    if len(all_features_list) == 0:
        raise ValueError("No valid expert demonstrations loaded")
    
    # 合并所有特征
    all_features = np.concatenate(all_features_list, axis=0)
    episode_ends = np.array(episode_ends_list, dtype=np.int64)
    
    if verbose:
        print(f"\n加载完成:")
        print(f"  - 成功加载: {len(song_names)} 个曲子")
        print(f"  - 总帧数: {total_timesteps}")
        print(f"  - 特征维度: {all_features.shape[1]}")
        print(f"  - 特征统计: min={all_features.min():.4f}, max={all_features.max():.4f}, mean={all_features.mean():.4f}")
        print(f"{'='*60}\n")
    
    return all_features, episode_ends, song_names


def extract_expert_transitions_from_all_songs(
    dataset_dir: str,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从所有曲子加载专家数据并构建transition pairs。
    
    这是一个便捷函数，内部调用 load_all_expert_demonstrations() 和
    build_expert_transition_pairs()。
    
    Args:
        dataset_dir: 包含专家演示数据的目录路径
        verbose: 是否打印详细信息
        
    Returns:
        Tuple of (phi_s, phi_s_next), 分别是当前和下一帧的特征
    """
    # 加载所有曲子的特征
    all_features, episode_ends, song_names = load_all_expert_demonstrations(
        dataset_dir, verbose=verbose
    )
    
    # 构建transition pairs（正确处理episode边界）
    phi_s, phi_s_next = build_expert_transition_pairs(all_features, episode_ends)
    
    if verbose:
        print(f"构建 transition pairs:")
        print(f"  - 总 transitions: {phi_s.shape[0]}")
        print(f"  - 每个曲子贡献: ~{phi_s.shape[0] // len(song_names)} transitions")
    
    return phi_s, phi_s_next
