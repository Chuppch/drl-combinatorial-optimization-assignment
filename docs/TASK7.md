# 题目 7：SVRAP 逐节点 PPO clip

## 完成状态

已完成。

## 任务目标

在 SVRAP 原有 REINFORCE 策略梯度上增加 PPO clip，限制单次采样后的策略
更新幅度。概率比必须按节点计算，不把全图节点概率连乘成一个比值。

保留原 Top-K greedy rollout baseline，不引入 Critic。

## 实现

`SVRAP/svrap_solver.py` 新增：

- `PPO_CLIP_EPS=0.2`；
- `PPO_UPDATE_EPOCHS=4`；
- `build_topk_route_actions`：从当前策略的 `P_Route` 中取 Top-K 节点，
  构造确定性 greedy baseline；
- `nodewise_ppo_loss`：计算逐节点概率比、clip surrogate 和裁剪节点比例。

每个训练 epoch 的流程为：

1. 用更新前策略采样所有节点的动作；
2. 保存每个节点所选动作的 `old_log_prob`；
3. 使用同一策略的 Top-K greedy 解计算 baseline；
4. 优势为 `sample_reward - topk_reward`；
5. 对同一批节点动作进行 4 次 PPO 更新。

单个节点 `i` 的概率比和损失为：

```text
r_i = exp(new_log_prob_i - old_log_prob_i)
L_i = -min(r_i A, clip(r_i, 1-ε, 1+ε) A)
```

第一次更新时 `r_i=1`，与 REINFORCE surrogate 一致；后续更新仍使用固定的
旧 log-prob，所以概率比偏离过大时 clip 才会真正生效。

### 涉及到的文件以及相关的行数

- `SVRAP/svrap_solver.py:77-78`：定义 PPO clip 范围和重复更新次数。
- `SVRAP/svrap_solver.py:291-319`：实现 Top-K rollout baseline 动作与逐节点 PPO 损失。
- `SVRAP/svrap_solver.py:374-451`：将旧策略采样、Top-K 优势及多轮 clip 更新接入训练循环。
- `SVRAP/svrap_solver.py:494-502`：保留最终 Top-K 骨干节点构造与成本评估。
- `SVRAP/verify_task7_ppo_clip.py:1-76`：题目 7 定向验证脚本。

## Top-K baseline 与无 Critic 约束

原论文的训练章节将 Top-K greedy rollout 定义为 REINFORCE baseline。仓库代码
已有 Top-K 推理构造，但训练循环原来使用 EMA 标量。本题将同一 Top-K 规则
显式用于训练 baseline，同时保留最终 Top-K 骨干节点导出逻辑。

`SVRAPNetwork` 仍只包含策略输出头，没有 Critic 、价值函数或价值损失。

## 定向验证

`SVRAP/verify_task7_ppo_clip.py` 包含 5 项测试：

```text
test_positive_and_negative_advantages_clip_correct_ratio_sides ... ok
test_ppo_configuration_enables_multiple_clipped_updates ... ok
test_ratios_are_computed_and_clipped_per_node ... ok
test_topk_baseline_is_preserved_without_a_critic ... ok
test_unit_ratio_matches_reinforce_surrogate ... ok

Ran 5 tests
OK
```

测试覆盖：

- `ratio=1` 时退化为原 REINFORCE surrogate；
- 正优势裁剪概率比上界，负优势裁剪概率比下界；
- 比值形状保持为 `(批次, 节点)`，每个节点独立裁剪；
- Top-K baseline 选择正确；
- 模型中不存在 Critic。

题目 1–6 的 19 项回归测试也全部通过，因此七道题合计 24 项测试均成功；
MWVC 与 SVRAP 的 `compileall` 语法检查无报错。

## CPU 短训练

在内置 51 节点数据集上运行 4 个 epoch，每轮执行 4 次逐节点 PPO 更新：

```text
PPO: node-wise clip=0.2, update_epochs=4, baseline=Top-K
Epoch 0000 | Cost: 90.9542 | Baseline: 73.0142 | Best: 90.9542 |
ClipFrac: 0.294 | R/L Count: 19/9
```

短训练在 `0.14s` 内完成，最优训练成本为 `65.2787`。`ClipFrac=0.294`
表明最后一次内循环更新中有约 29.4% 的节点概率比超出 clip 区间，
逐节点裁剪路径已实际进入。

## 复现方式

```bash
../MWVC/.venv/bin/python verify_task7_ppo_clip.py
```
