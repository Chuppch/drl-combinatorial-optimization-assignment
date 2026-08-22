# 深度强化学习组合优化作业

本仓库用于完成深度强化学习组合优化课程作业，包含 MWVC 和 SVRAP
两个基线项目。7 道题任选，至少完成 3 道；所有验证均使用小图
（`n <= 50`）和纯 CPU 环境。

## 完成进度

当前已完成 **7 / 7** 道题，全部题目均已完成。

| 题号 | 所属项目 | 任务 | 状态 | 交付记录 |
|---:|---|---|---|---|
| 1 | MWVC | 动态节点特征消融 | ✅ 已完成 | [实现、验证与结果](docs/TASK1.md) |
| 2 | MWVC | 修复推理路径的禁忌更新问题 | ✅ 已完成 | [实现、验证与结果](docs/TASK2.md) |
| 3 | MWVC | 定位并修复 `age` 对象共享问题 | ✅ 已完成 | [实现、验证与结果](docs/TASK3.md) |
| 4 | MWVC | `train_step` 片段边界的优势迹截断 | ✅ 已完成 | [实现、验证与结果](docs/TASK4.md) |
| 5 | MWVC | 实现 ER / BA 随机图生成器 | ✅ 已完成 | [实现、验证与结果](docs/TASK5.md) |
| 6 | MWVC | 多重启采样评估（64×64） | ✅ 已完成 | [实现、验证与结果](docs/TASK6.md) |
| 7 | SVRAP | 给 REINFORCE 加逐节点 PPO clip | ✅ 已完成 | [实现、验证与结果](docs/TASK7.md) |

状态说明：`⬜ 未开始` → `🟡 进行中` → `✅ 已完成`。一道题只有在代码、验证脚本、
验证输出和简短说明全部齐备后，才标记为已完成。

## 题目 1：动态节点特征消融

状态：**✅ 已完成**

### 任务目标

新增 `ablate_move_zeros` 开关：

- `0`：保留原来的 3 维动态节点特征；
- `1`：将这 3 维特征全部置零，其余模型输入和网络结构保持不变。

消融逻辑需要同时覆盖添加 Actor、删除 Actor、Critic，以及 PPO 使用的旧策略模型。

### 实现位置

- `MWVC/options.py`：增加 `--ablate_move_zeros {0,1}`，默认值为 `0`；
- `MWVC/run.py`：将开关传入添加 Actor、删除 Actor 和 Critic；
- `MWVC/DRL_model/Model_WVC.py`：在统一的动态特征生成位置执行置零；
- `MWVC/verify_task1_ablation.py`：验证特征张量和新旧模型的开关传播。

置零使用 `torch.zeros_like`，因此消融前后的输入形状始终保持一致，已有 checkpoint
的参数结构不受影响。旧策略由当前模型深拷贝得到，也会继承同一个消融配置。

### 验证结果

验证环境：Python 3.12.14、PyTorch 2.13.0、PyTorch Geometric 2.8.0.post1、
Apple arm64 CPU。

```text
test_flag_reaches_current_and_old_actor_critic_models ... ok
test_move_features_are_zeroed_without_changing_shape ... ok

Ran 2 tests
OK
```

真实张量检查结果：

- 原始与消融后的动态特征形状均为 `(1, 3, 3)`；
- 原始动态特征包含 5 个非零值；
- 开启消融后包含 0 个非零值。

小规模对照实验使用 `n_size=20`、`graph_size=4`、`p=0.2`、1 个 epoch、
2 个训练步骤、2 个评估步骤、CPU 和固定随机种子 `1234`。两组实验除
`ablate_move_zeros` 外参数完全一致。

| 设置 | 初始验证权重 | 最终平均最优覆盖权重 |
|---|---:|---:|
| `ablate_move_zeros=0` | 759.75 | 754.25 |
| `ablate_move_zeros=1` | 759.75 | 758.25 |

MWVC 的目标值越低越好。本次 smoke experiment 中，消融后的目标值上升 `4.00`
（约 `0.53%`），初步表明动态特征对模型有帮助。该实验主要用于验证实现与对照路径
正确；如需形成稳定的性能结论，应增加训练步数并使用多个随机种子重复实验。

运行验证：

```bash
cd MWVC
source .venv/bin/activate
python verify_task1_ablation.py
```

## 题目 2：修复推理路径的禁忌更新问题

状态：**✅ 已完成**

推理路径中的 `ans` 与 `dataset['ans']` 指向同一个张量。搜索原地修改 `ans` 后，
旧逻辑再比较两者，因此永远无法识别新加入的节点。新增 `--taboo_fix {0,1}`：

- `0`：默认保留旧行为；
- `1`：每个推理步开始时保存独立快照，并以该快照识别本轮新加入的节点。

验证脚本主动复现对象别名，确认旧模式的禁忌掩码为空、修复模式只标记新加入节点；
3 项定向测试全部通过。修复前后也都完成了相同参数的小图 CPU smoke test。

```bash
cd MWVC
source .venv/bin/activate
python verify_task2_taboo_fix.py
```

详细记录见 [`docs/TASK2.md`](docs/TASK2.md)。

## 题目 3：修复 `age` 对象共享

状态回写时，`train_dataset['age']` 原本与 PPO 历史轨迹的最后一帧
共享张量存储，会导致后续原地更新污染历史数据。现在回写独立克隆，
保证当前状态与历史快照的存储分离。2 项定向测试、5 项前置题回归测试和
一次包含 4 个连续训练步的 CPU 小图训练均通过。

详细记录见 [`docs/TASK3.md`](docs/TASK3.md)。

## 题目 4：分段 GAE

增加默认关闭的 `--segment_gae {0,1}`。训练时动态记录每个 `train_step`
的最后奖励索引；开启后在边界令 `A(t)=δ(t)`，只截断后一片段的
`γλ·A(t+1)`，同时保留 `δ(t)` 中的 `V(s(t+1))`。3 项定向测试、
7 项前置题回归测试以及开关两种模式的 CPU 小图 PPO 训练均通过。

详细记录见 [`docs/TASK4.md`](docs/TASK4.md)。

## 题目 5：ER / BA 随机图生成器

新增 `--graph_type {er,ba}` 和 `--ba_m`。ER 独立采样无向边；BA 从 `m+1`
顶点完全图出发，按度数优先连接。两种图都无自环和重边，权重为闭区间
`[20,120]` 内整数。5 项定向测试、10 项前置题回归测试以及 ER / BA 真实
CPU 小图 PPO 训练均通过。

详细记录见 [`docs/TASK5.md`](docs/TASK5.md)。

## 题目 6：多重启采样评估

新增 `restart_num`、`sample_batch` 和 `eval_seed`，默认配置为 64 张图×
每图 64 条采样轨迹。评估会分批执行恰好 `restart_num` 条独立轨迹，
并保留每张图的最优权重与对应解向量。4 项定向测试、15 项前置回归测试和
`restart_num=8, sample_batch=3` 的两次可复现 CPU 评估均通过。

详细记录见 [`docs/TASK6.md`](docs/TASK6.md)。

## 题目 7：SVRAP 逐节点 PPO clip

在 REINFORCE 上增加逐节点概率比和 PPO clip，每批采样执行 4 次更新；
优势仍由 Top-K greedy rollout baseline 提供，没有引入 Critic。5 项定向测试全部通过，
51 节点 CPU 短训练中实测 `ClipFrac=0.294`，最优成本为 `65.2787`。
七道题的 24 项定向与回归测试全部通过。

详细记录见 [`docs/TASK7.md`](docs/TASK7.md)。

## 仓库结构

- `MWVC/`：MWVC 基线，以及题目 1–6；
- `SVRAP/`：SVRAP 基线，以及题目 7；
- `docs/`：所有已完成题目的实现、验证和结果记录；
- `README.md`：所有题目的完成进度和结果摘要；
- `.gitignore`：本地环境、训练产物和原始题目文件的忽略规则。

## 基线来源

- MWVC：`https://gitee.com/guoyh1288/drl_-mwvc.git`，基于提交 `ad6ed13`；
- SVRAP：`https://github.com/ivorysillegalss/svrap.git`，基于提交 `87e13be`。

两个上游仓库已被扁平化到本作业仓库中，原有嵌套 Git 元数据不参与跟踪。
