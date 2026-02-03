# RoboPianist 项目说明

本目录包含 RoboPianist 环境本体，以及你当前使用的 AMP-PPO 单任务训练代码。

## 目录结构

- `suite/`：任务定义（如 `PianoWithShadowHandsResidual`）与环境组合逻辑。
- `models/`：钢琴、手部、场景等 MuJoCo 模型。
- `music/`：MIDI/音频相关工具。
- `wrappers/`：通用环境包装器（评估、视频、观测处理等）。
- `viewer/`：可视化查看器。
- `single_task/`：你当前主要使用的训练与评估代码（AMP-PPO）。

## 你当前常用入口

- 训练脚本：`single_task/train_amp_ppo.py`
- 启动脚本：`single_task/run_amp_ppo.sh`
- 回放评估：`single_task/test_trained_actions.py`
- 轨迹查看：`single_task/view_trajectory.py`

## 快速开始

在项目根目录执行：

```bash
bash robopianist/single_task/run_amp_ppo.sh
```

指定任务和权重：

```bash
bash robopianist/single_task/run_amp_ppo.sh GlimpseOfUs 0.7 0.3
```

## 输出目录（已统一命名）

训练产物默认写入 `robopianist/single_task/robopianist_amp/`：

- `robopianist_amp/experiments/`：实验过程文件、AMP checkpoints。
- `robopianist_amp/ckpts/`：最佳策略模型。

## W&B 记录

- 由 `run_amp_ppo.sh` 注入环境变量（`WANDB_*`、`CUDA_*`、`MUJOCO_*`）。
- 训练过程记录关键指标：
  - `eval/f1`
  - `amp/d_expert`
  - `amp/d_policy`
  - `amp/expert_acc`
  - `amp/policy_acc`

## 说明

- `single_task/wandb/` 中是本地 W&B 历史运行缓存。
- `suite/README.md`、`viewer/README.md`、`music/data/README.md` 提供各子模块详细文档。
