"""
AMP (Adversarial Motion Priors) Module for Dexterous Piano Playing.

This package implements AMP for stylized motion generation, combining:
- Task rewards (piano playing performance)
- Style rewards (motion naturalness from expert demonstrations)

Main Components:
- amp_utils: CPU/Numpy feature extraction for multiprocess-safe environments
- networks: PyTorch Policy, Value, and Discriminator networks
- amp_module: Core AMP logic with replay buffer and loss computation

Usage:
    from amp import AMPModule, AMPConfig, AMPFeatureExtractor
    
    # Create AMP module
    amp = AMPModule(AMPConfig(device="cuda"))
    
    # Load expert data
    amp.load_expert_data(demo_lh, demo_rh)
    
    # During training: compute rewards and update discriminator
    total_rewards = amp.compute_total_reward(task_rewards, phi_s, phi_s_next)
    amp.add_policy_transitions(phi_s, phi_s_next)
    loss_dict = amp.update_discriminator()
"""

from .amp_utils import (
    compute_amp_features,
    compute_hand_features,
    compute_discriminator_input,
    AMPFeatureExtractor,
    extract_expert_features_from_demonstration,
    build_expert_transition_pairs,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    load_all_expert_demonstrations,
    extract_expert_transitions_from_all_songs,
)

from .networks import (
    GaussianPolicy,
    ValueNetwork,
    Discriminator,
    ActorCritic,
    MLPBase,
    create_amp_networks,
)

from .amp_module import (
    AMPConfig,
    AMPReplayBuffer,
    AMPModule,
    create_amp_module,
)

__all__ = [
    # Feature extraction (CPU/Numpy)
    'compute_amp_features',
    'compute_hand_features',
    'compute_discriminator_input',
    'AMPFeatureExtractor',
    'extract_expert_features_from_demonstration',
    'build_expert_transition_pairs',
    'quaternion_to_rotation_matrix',
    'rotation_matrix_to_quaternion',
    'load_all_expert_demonstrations',
    'extract_expert_transitions_from_all_songs',
    
    # Networks (PyTorch)
    'GaussianPolicy',
    'ValueNetwork',
    'Discriminator',
    'ActorCritic',
    'MLPBase',
    'create_amp_networks',
    
    # AMP Module
    'AMPConfig',
    'AMPReplayBuffer',
    'AMPModule',
    'create_amp_module',
]
