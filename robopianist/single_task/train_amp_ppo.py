import os
import random
import sys
import time
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pickle
import tyro
from mujoco_utils import composer_utils
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

import lr_scheduler
from amp import AMPConfig, AMPModule
from amp_callback import AMPCallback
from utils import PROJECT_ROOT, make_envs
from wrappers.amp_wrapper import AMPGymWrapper

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

try:
    import wandb
except ImportError:
    wandb = None

# 预先初始化 CUDA 上下文，消除 cuBLAS 警告
if torch.cuda.is_available():
    torch.cuda.init()
    _ = torch.zeros(1, device="cuda")


@dataclass(frozen=True)
class Args:
    # 基础配置
    root_dir: str = "./robopianist_amp/experiments"
    seed: int = 42
    max_steps: int = 1_000_000
    warmstart_steps: int = 5_000
    log_interval: int = 1_000
    eval_interval: int = 10_000
    eval_episodes: int = 1
    batch_size: int = 256
    discount: float = 0.99
    tqdm_bar: bool = False
    replay_capacity: int = 1_000_000
    
    # W&B 配置
    project: str = "robopianist-amp"
    entity: str = ""
    name: str = ""
    tags: str = ""
    notes: str = ""
    mode: str = "online"  # "online", "offline", "disabled"
    use_wandb: bool = True
    
    # 环境配置
    environment_name: str = "RoboPianist"
    n_steps_lookahead: int = 10
    trim_silence: bool = False
    gravity_compensation: bool = False
    reduced_action_space: bool = False
    control_timestep: float = 0.05
    stretch_factor: float = 1.0
    shift_factor: int = 0
    wrong_press_termination: bool = False
    disable_fingering_reward: bool = False
    disable_forearm_reward: bool = False
    disable_colorization: bool = False
    disable_hand_collisions: bool = True
    primitive_fingertip_collisions: bool = False
    frame_stack: int = 4
    clip: bool = True
    record_dir: Optional[Path] = None
    record_every: int = 1
    record_resolution: Tuple[int, int] = (480, 640)
    camera_id: Optional[str | int] = "piano/back"
    action_reward_observation: bool = False
    
    # 任务配置
    deepmimic: bool = False
    mimic_task: str = "GlimpseOfUs"
    midi_start_from: int = 0
    residual_action: bool = True
    use_note_trajectory: bool = True
    mimic_z_axis: bool = True
    rsi: bool = False
    curriculum: bool = False
    
    # 训练配置
    num_envs: int = 24
    pretrained: Optional[Path] = None
    initial_lr: float = 3e-4
    lr_decay_rate: float = 0.999
    residual_factor: float = 0.03
    n_steps: int = 512
    total_iters: int = 2000
    
    # ==================== AMP 配置 ====================
    use_amp: bool = True  # 是否使用 AMP
    use_all_songs: bool = False  # 是否使用所有曲子作为专家数据（False=只用当前曲子）
    w_G: float = 0.7  # 任务奖励权重（提高以保证recall）
    w_S: float = 0.3  # 风格奖励权重（降低以避免干扰任务）
    w_gp: float = 10.0  # 梯度惩罚权重
    lr_D: float = 1e-4  # 判别器学习率
    amp_batch_size: int = 256  # AMP batch size
    amp_buffer_size: int = 10000000  # AMP replay buffer size
    amp_update_freq: int = 1  # 判别器更新频率
    amp_n_updates: int = 1  # 每次更新的梯度步数
    amp_warmup_iters: int = 0  # AMP预热迭代数（前期只用任务奖励）
    amp_style_reward_scale: float = 0.25  # 风格奖励软化系数（原0.25，越小越宽松）


def get_inner_env(env, attr_name: str):
    """Recursively find an inner environment exposing ``attr_name``.

    Args:
        env: The wrapped environment object.
        attr_name: Attribute name to search for.

    Returns:
        The first inner environment that has ``attr_name``; otherwise ``None``.
    """
    current = env
    while current is not None:
        if hasattr(current, attr_name):
            return current
        # 尝试获取内部环境
        if hasattr(current, "env"):
            current = current.env
        elif hasattr(current, "_environment"):
            current = current._environment
        else:
            break
    return None


def get_env_with_amp(args, record_dir: Optional[Path] = None):
    """Build an AMP-enabled training environment.

    Args:
        args: Runtime arguments.
        record_dir: Optional output directory for video recording.

    Returns:
        A gym-compatible environment with AMP wrappers enabled when requested.
    """
    import dm_env_wrappers as wrappers
    import robopianist.wrappers as robopianist_wrappers
    import wrappers as pianomime_wrappers
    import piano_with_shadow_hands_res
    from robopianist import music
    
    left_hand_action_list = np.load(
        PROJECT_ROOT / f"dataset/high_level_trajectories/{args.mimic_task}_left_hand_action_list.npy"
    )
    right_hand_action_list = np.load(
        PROJECT_ROOT / f"dataset/high_level_trajectories/{args.mimic_task}_right_hand_action_list.npy"
    )
    length = left_hand_action_list.shape[0]
    trim = not (length >= 600 or length < 500)
    
    if args.use_note_trajectory:
        with open(PROJECT_ROOT / f"dataset/notes/{args.mimic_task}.pkl", "rb") as f:
            note_traj = pickle.load(f)
            task = piano_with_shadow_hands_res.PianoWithShadowHandsResidual(
                note_trajectory=note_traj,
                change_color_on_activation=True,
                wrong_press_termination=args.wrong_press_termination,
                trim_silence=trim,
                control_timestep=0.05,
                disable_hand_collisions=True,
                disable_forearm_reward=True,
                disable_fingering_reward=False,
                midi_start_from=0,
                n_steps_lookahead=10,
                gravity_compensation=True,
                reduced_action_space=False,
                residual_factor=args.residual_factor,
                curriculum=args.curriculum,
            )
    else:
        task = piano_with_shadow_hands_res.PianoWithShadowHandsResidual(
            midi=music.load(args.mimic_task),
            change_color_on_activation=True,
            wrong_press_termination=args.wrong_press_termination,
            trim_silence=trim,
            control_timestep=0.05,
            disable_hand_collisions=True,
            disable_forearm_reward=True,
            disable_fingering_reward=False,
            midi_start_from=0,
            n_steps_lookahead=10,
            gravity_compensation=True,
            reduced_action_space=False,
            residual_factor=args.residual_factor,
        )

    env = composer_utils.Environment(
        recompile_physics=False, task=task, strip_singleton_obs_buffer_dim=True
    )
    
    if args.deepmimic:
        env = pianomime_wrappers.DeepMimicWrapper(
            environment=env,
            demonstrations_lh=left_hand_action_list,
            demonstrations_rh=right_hand_action_list,
            remove_goal_observation=False,
            mimic_z_axis=args.mimic_z_axis,
            n_steps_lookahead=args.n_steps_lookahead,
        )
    
    if args.residual_action:
        env = pianomime_wrappers.ResidualWrapper(
            environment=env,
            demonstrations_lh=left_hand_action_list,
            demonstrations_rh=right_hand_action_list,
            demo_ctrl_timestep=0.05,
            rsi=args.rsi,
        )
    
    # ==================== AMP Wrapper ====================
    # 在 dm_env 级别添加 AMP 特征提取
    if args.use_amp:
        from wrappers.amp_wrapper import AMPWrapper
        env = AMPWrapper(environment=env)
    
    if record_dir is not None:
        env = robopianist_wrappers.PianoSoundVideoWrapper(
            environment=env,
            record_dir=record_dir,
            record_every=args.record_every,
            camera_id=args.camera_id,
            height=args.record_resolution[0],
            width=args.record_resolution[1],
        )
        env = wrappers.EpisodeStatisticsWrapper(
            environment=env, deque_size=args.record_every
        )
        env = robopianist_wrappers.MidiEvaluationWrapper(
            environment=env, deque_size=args.record_every
        )
    else:
        env = wrappers.EpisodeStatisticsWrapper(environment=env, deque_size=1)
        env = robopianist_wrappers.MidiEvaluationWrapper(
            environment=env, deque_size=1
        )
    
    if args.action_reward_observation:
        env = wrappers.ObservationActionRewardWrapper(env)
    env = wrappers.ConcatObservationWrapper(env)
    if args.frame_stack > 1:
        env = wrappers.FrameStackingWrapper(
            env, num_frames=args.frame_stack, flatten=True
        )
    env = wrappers.CanonicalSpecWrapper(env, clip=args.clip)
    env = wrappers.SinglePrecisionWrapper(env)
    env = wrappers.DmControlWrapper(env)
    env = robopianist_wrappers.Dm2GymWrapper(env)
    
    # ==================== Gym-level AMP Wrapper ====================
    # 确保 info 字典中包含 AMP 特征
    if args.use_amp:
        env = AMPGymWrapper(env)
    
    return env


def main(args: Args) -> None:
    if args.name:
        run_name = args.name
    else:
        amp_suffix = "-AMP" if args.use_amp else ""
        run_name = f"PPO{amp_suffix}-{args.mimic_task}-{args.seed}-{time.time()}"

    # 创建实验目录
    experiment_dir = Path(args.root_dir) / run_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # W&B 初始化（可选）
    use_wandb = args.use_wandb and args.mode != "disabled"
    if use_wandb:
        if wandb is None:
            raise ImportError("use_wandb=True 但未安装 wandb，请先安装 wandb 或关闭 use_wandb。")
        wandb.init(
            entity=os.environ.get("WANDB_ENTITY", "bqiu0729-southeast-university"),
            project=os.environ.get("WANDB_PROJECT", "robopianist-amp"),
            config=asdict(args),
            name=run_name,
            mode=args.mode,
        )
        print(f"W&B run: {wandb.run.url}")

    # ================================================================
    # 创建环境
    # ================================================================
    eval_args = copy(args)
    eval_args = replace(eval_args, rsi=False)
    eval_env = get_env_with_amp(eval_args, record_dir=None)  # 禁用视频录制加速评估
    
    def make_env():
        env = get_env_with_amp(args)
        return Monitor(env)
    
    # 并行环境
    vec_env = SubprocVecEnv(
        [make_envs(make_env, i) for i in range(args.num_envs)], 
        start_method="fork"
    )

    # ================================================================
    # 创建 AMP 模块
    # ================================================================
    amp_module = None
    amp_callback = None
    
    if args.use_amp:
        # 创建 AMP 配置
        amp_config = AMPConfig(
            w_G=args.w_G,
            w_S=args.w_S,
            w_gp=args.w_gp,
            batch_size_disc=args.amp_batch_size,
            replay_buffer_size=args.amp_buffer_size,
            lr_D=args.lr_D,
            gamma=args.discount,
            style_reward_scale=args.amp_style_reward_scale,  # 风格奖励软化系数
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        
        # 创建 AMP 模块
        amp_module = AMPModule(amp_config)
        
        # 加载专家数据
        if args.use_all_songs:
            expert_data_dir = str(PROJECT_ROOT / "dataset/high_level_trajectories_expert")
            amp_module.load_all_expert_data(expert_data_dir, verbose=False)
        else:
            left_hand_action_list = np.load(
                PROJECT_ROOT / f"dataset/high_level_trajectories/{args.mimic_task}_left_hand_action_list.npy"
            )
            right_hand_action_list = np.load(
                PROJECT_ROOT / f"dataset/high_level_trajectories/{args.mimic_task}_right_hand_action_list.npy"
            )
            amp_module.load_expert_data(left_hand_action_list, right_hand_action_list)
        
        print(f"AMP: Expert={amp_module.expert_buffer_size}, w_G={args.w_G}, w_S={args.w_S}")
        
        # 创建 AMP 回调
        amp_callback = AMPCallback(
            amp_module=amp_module,
            verbose=0,  # 减少打印
            update_discriminator_every=args.amp_update_freq,
            n_disc_updates=args.amp_n_updates,
            log_interval=10,
            save_path=str(experiment_dir / "amp_checkpoints"),
            warmup_iters=args.amp_warmup_iters,  # 预热迭代数
            total_iters=args.total_iters,  # 总迭代数
        )

    # ================================================================
    # 创建 PPO 模型
    # ================================================================
    lr_scheduler_instance = lr_scheduler.LR_Scheduler(
        initial_lr=args.initial_lr,
        decay_rate=args.lr_decay_rate,
    )

    policy_kwargs = dict(
        activation_fn=torch.nn.GELU,
        net_arch=dict(pi=[1024, 256], vf=[1024, 256])
    )
    
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_epochs=10,
        n_steps=args.n_steps,
        batch_size=1024,
        learning_rate=lr_scheduler_instance.lr_schedule,
        policy_kwargs=policy_kwargs,
        verbose=0,  # 减少打印
        gamma=args.discount,
        clip_range=0.2,  # AMP 建议使用更小的 clip
    )
    
    if args.pretrained is not None:
        custom_objects = {"learning_rate": lr_scheduler_instance.lr_schedule}
        model = PPO.load(args.pretrained, env=vec_env, custom_objects=custom_objects)

    # ================================================================
    # 训练循环
    # ================================================================
    best_f1 = -np.inf
    
    # 设置回调
    callbacks = []
    if amp_callback is not None:
        callbacks.append(amp_callback)
    callback_list = CallbackList(callbacks) if callbacks else None
    
    print(f"Training: {args.total_iters} iters, AMP={args.use_amp}, Song={args.mimic_task}")
    
    try:
        for i in range(args.total_iters):
            # 训练
            model.learn(
                total_timesteps=args.n_steps * args.num_envs,
                progress_bar=True,
                reset_num_timesteps=False,
                callback=callback_list,
            )
            
            # 评估：每50次迭代评估一次
            if i % 50 == 0:
                print(f"[iter {i}] Evaluating...", end=" ", flush=True)
                obs, _ = eval_env.reset()
                eval_steps = 0
                while True:
                    action, _state = model.predict(obs, deterministic=True)
                    obs, reward, done, _, info = eval_env.step(action)
                    eval_steps += 1
                    if done:
                        break
                print(f"done ({eval_steps} steps)")
                
                # 递归查找内部环境层
                music_env = get_inner_env(eval_env, "get_musical_metrics")

                # 显式加入 F1 与判别器指标，便于 W&B 直接追踪
                f1 = 0.0
                if music_env is not None:
                    f1 = music_env.get_musical_metrics().get("f1", 0.0)
                
                # 记录到 W&B
                if use_wandb:
                    d_expert = 0.0
                    d_policy = 0.0
                    expert_acc = 0.0
                    policy_acc = 0.0
                    if args.use_amp and amp_callback is not None and amp_callback.last_disc_loss_dict is not None:
                        disc = amp_callback.last_disc_loss_dict
                        d_expert = float(disc.get("d_expert_mean", 0.0))
                        d_policy = float(disc.get("d_policy_mean", 0.0))
                        expert_acc = float(disc.get("expert_acc", 0.0))
                        policy_acc = float(disc.get("policy_acc", 0.0))
                    wandb_metrics = {
                        "eval/f1": float(f1),
                        "amp/d_expert": d_expert,
                        "amp/d_policy": d_policy,
                        "amp/expert_acc": expert_acc,
                        "amp/policy_acc": policy_acc,
                    }
                    wandb.log(wandb_metrics, commit=True)
                
                # 检查最佳 F1
                
                # 获取 expert_acc 和 policy_acc
                expert_acc = 0.0
                policy_acc = 0.0
                if args.use_amp and amp_callback is not None and amp_callback.last_disc_loss_dict is not None:
                    expert_acc = amp_callback.last_disc_loss_dict.get("expert_acc", 0.0)
                    policy_acc = amp_callback.last_disc_loss_dict.get("policy_acc", 0.0)
                
                # 打印简洁信息
                print(f"[iter {i}/{args.total_iters}] F1: {f1:.4f} | Expert Acc: {expert_acc:.2%} | Policy Acc: {policy_acc:.2%}")
                
                if f1 > best_f1:
                    print(f"  -> New best F1: {best_f1:.4f} -> {f1:.4f}")
                    best_f1 = f1
                    model.save(f"./robopianist_amp/ckpts/{run_name}_best")
                    
                    if args.use_amp and amp_module is not None:
                        amp_module.save(experiment_dir / "amp_checkpoints" / "amp_best.pt")
                
                    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")

    # ================================================================
    # 最终评估（带视频录制）
    # ================================================================
    print("=" * 60)
    print("Final Evaluation (with video recording)")
    print("=" * 60)
    
    # 创建带录制功能的评估环境
    final_eval_env = get_env_with_amp(eval_args, record_dir=experiment_dir / "final_eval")
    
    model = PPO.load(f"./robopianist_amp/ckpts/{run_name}_best", env=vec_env)

    obs, _ = final_eval_env.reset()
    actions = []
    rewards = 0
    while True:
        action, _states = model.predict(obs, deterministic=True)
        actions.append(action)
        obs, reward, done, _, info = final_eval_env.step(action)
        rewards += reward
        if done:
            break
    
    print(f"Total reward: {rewards}")
    video_env = get_inner_env(final_eval_env, "latest_filename")
    if video_env is not None and hasattr(video_env, "latest_filename"):
        print(f"Video: {video_env.latest_filename}")
    music_env = get_inner_env(final_eval_env, "get_musical_metrics")
    if music_env is not None:
        print(f"Musical metrics: {music_env.get_musical_metrics()}")
    
    final_eval_env.close()
    
    # 保存动作序列
    actions = np.array(actions)
    actions_dir = Path("./trained_songs") / args.mimic_task
    actions_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(actions_dir / f"actions_{args.mimic_task}_amp"), actions)
    
    # 保存最终 AMP 模型
    if args.use_amp and amp_module is not None:
        amp_module.save(experiment_dir / "amp_final.pt")
    
    # 清理
    del model
    vec_env.close()
    eval_env.close()
    
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main(tyro.cli(Args, description=__doc__))
