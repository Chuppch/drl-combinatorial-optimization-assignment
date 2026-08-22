# 题目 4：`train_step` 片段边界的优势迹截断

## 完成状态

已完成。

## 题目目标

一次 PPO 参数更新会收集 4 个 `train_step` 搜索片段。原来的 GAE 将它们
当成一条连续轨迹，后一片段的优势会通过 `γλ` 累积项回流到前一片段。

新增 `--segment_gae {0,1}`：

- `0`：默认值，保持原来跨片段的 GAE 行为；
- `1`：在每个 `train_step` 的最后一步截断 `γλ·A(t+1)`。

边界步的 TD 误差仍为：

```text
δ(t) = r(t) + γ·V(s(t+1)) - V(s(t))
```

因此下一状态价值 `V(s(t+1))` 会被保留，仅阻止后一片段的优势迹继续累积。

## 实现

- `MWVC/options.py`：增加 `--segment_gae`，默认关闭；
- `MWVC/train.py`：收集每个 `train_step` 在 PPO 窗口中的最后奖励索引；
- `MWVC/train.py`：将 GAE 计算抽取为 `compute_gae_advantages`，并在片段边界执行
  `A(t) = δ(t)`；
- `MWVC/verify_task4_segment_gae.py`：验证参数、兼容模式和截断公式。

片段长度可以因添加节点和启发式删除次数不同而变化，所以边界由每次
`train_step` 的实际奖励数量动态计算，没有假设每段具有固定长度。

### 涉及到的文件以及相关的行数

- `MWVC/options.py:70-71`：定义 `segment_gae` 开关。
- `MWVC/train.py:43-89`：收集、传入并在 PPO 更新后重置片段边界。
- `MWVC/train.py:263-284`：实现可选分段的 GAE 递推函数。
- `MWVC/train.py:299-331`：将片段边界与开关接入 PPO 损失计算。
- `MWVC/verify_task4_segment_gae.py:1-68`：题目 4 定向验证脚本。

## 定向验证

```text
test_boundary_drops_lambda_trace_but_keeps_next_value_in_delta ... ok
test_disabled_mode_preserves_cross_segment_trace ... ok
test_option_defaults_to_legacy_and_accepts_segmented_mode ... ok

Ran 3 tests
OK
```

测试构造了两个相邻片段，使后一段的优势为 `-10`，前一段边界的
`V(s(t+1))` 贡献为 `+10`：

- 关闭开关时，两者跨片段抵消，边界优势为 `0`；
- 开启开关时，后一段的 `-10` 被截断，但 `δ(t)` 中的 `+10` 被保留。

题目 1–3 的 7 项回归测试均通过，`compileall` 无报错。

## CPU 小图验证

两种模式使用相同配置：`n_size=20`、`graph_size=4`、`p=0.2`、1 个 epoch、
4 个 `train_step`、`ppo_num=4`、CPU、随机种子 `1234`。

| 模式 | 训练与反向传播 | 最终平均最优覆盖权重 |
|---|---|---:|
| `segment_gae=0` | 成功 | 754.25 |
| `segment_gae=1` | 成功 | 754.25 |

这两次 smoke test 用于确认兼容路径和分段路径都可以完成 PPO 更新，
不用于从极小样本推断训练性能差异。

## 复现方式

```bash
cd MWVC
source .venv/bin/activate
python verify_task4_segment_gae.py
```
