#!/bin/bash

# AMP-PPO Training Script for Dexterous Piano Playing
# 
# Usage:
#   ./run_amp_ppo.sh                    # 使用默认参数
#   ./run_amp_ppo.sh GlimpseOfUs        # 指定任务
#   ./run_amp_ppo.sh GlimpseOfUs 0.7 0.3    # 指定任务和奖励权重

# 默认参数
TASK=${1:-"GlimpseOfUs"}
W_G=${2:-0.7}
W_S=${3:-0.3}
NUM_ENVS=${4:-24}
TOTAL_ITERS=${5:-2000}
SEED=${6:-42}

# Environment variables (moved from train_amp_ppo.py).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export WANDB_ENTITY="${WANDB_ENTITY:-scalelab-pianist}"
export WANDB_PROJECT="${WANDB_PROJECT:-robopianist-amp}"
export WANDB_API_KEY="${WANDB_API_KEY:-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}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "AMP-PPO Training"
echo "=========================================="
echo "Task:        $TASK"
echo "w_G (task):  $W_G"
echo "w_S (style): $W_S"
echo "Num envs:    $NUM_ENVS"
echo "Iterations:  $TOTAL_ITERS"
echo "Seed:        $SEED"
echo "CUDA:        $CUDA_VISIBLE_DEVICES"
echo "MUJOCO_EGL:  $MUJOCO_EGL_DEVICE_ID"
echo "W&B project: $WANDB_ENTITY/$WANDB_PROJECT"
echo "=========================================="

python "$SCRIPT_DIR/train_amp_ppo.py" \
    --mimic_task "$TASK" \
    --use_amp \
    --w_G "$W_G" \
    --w_S "$W_S" \
    --w_gp 10.0 \
    --lr_D 1e-4 \
    --num_envs "$NUM_ENVS" \
    --total_iters "$TOTAL_ITERS" \
    --seed "$SEED" \
    --n_steps 512 \
    --residual_action \
    --residual_factor 0.03 \
    --initial_lr 3e-4 \
    --lr_decay_rate 0.999 \
    --discount 0.99 \
    --amp_batch_size 256 \
    --amp_buffer_size 10000000
