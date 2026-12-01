# go2_reach

Go2 走到一个目标点并用头部（`head`，机身前方 0.32 m 的坐标测量器）停在 0.2 m 内 0.2 s。
策略是 [`Zhengtianjin/go2-supermimic`](https://github.com/Zhengtianjin/go2-supermimic)（MIT，提交 `054a13c`）发布的
平地 actor（`weights/flat.pt`，与 `go2_chase` 相同），从它出发做 PPO 微调；场景用与权重一致的 `go2(actuators: supermimic)` 电机。
默认后端 Isaac Lab 3 + Newton。新建项目时选“四足机器狗走到目标点（带已训练的行走权重）”即得到它。

## 文件

| 文件 | 内容 |
| --- | --- |
| `scene.yaml` | Go2、`head`、目标点 `destination`（每回合在 `arena` 里随机）和策略输入（5 帧历史） |
| `policy.py` | `Policy`：SuperMimic actor（输入顺序、历史、站姿和动作缩放由权重决定，改了要重训）与 PPO 用的 `value_head`；`decode_action` |
| `task.py` | 一句 `Task = compose(...)`，编辑器任务卡读写 |
| `train.yaml` | 微调配方：`lr 1e-5`、`value_lr 3e-4`、`critic_warmup_steps 200`、`action_std 0.135`（见 `go2_chase/README.md`） |
| `weights/` | `flat.pt`、`WEIGHTS.json`、许可证 |

`destination` 放在头部高度（0.39 m），所以头部到它的三维距离就是水平距离。

## 运行

```bash
bash run.sh check go2_reach
bash run.sh evaluate go2_reach env.eval.total_num_envs=32      # 未微调的 actor
bash run.sh train go2_reach                                     # 1024 环境 × 24 步 × 300 轮，本机约 10 分钟
bash run.sh evaluate go2_reach env.eval.total_num_envs=32 runner.ckpt_path=$PWD/outputs/go2_reach/runs/<运行>/go2_reach/checkpoints/global_step_300/actor/model_state_dict/full_weights.pt
```

## 验证状态

2026-12-01，IL3 Newton，平地，单一种子，评估 32 环境 × 500 步（成功即结束，统计完整回合）：

| 策略 | 回合数 | 成功 | 摔倒 | 平均回合步数 |
| --- | --- | --- | --- | --- |
| `flat.pt`（未微调） | 32 | 3.1% | 0 | 486 |
| 微调 300 轮 | 208 | 99.5% | 0 | 69 |

未微调的 actor 是为追球训练的：会走到点旁、头部碰到它（`hold=0` 时 396 回合全部碰到），但不会停住，所以“停 0.2 s”几乎达不到。
微调后在 1.4 s 内走到并停住。只覆盖上面这一组条件（平地、Newton、单一种子）。
