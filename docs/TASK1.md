# 题目 1：动态节点特征消融

## 完成状态

已完成。

## 任务目标

增加 `--ablate_move_zeros {0,1}` 开关，用于消融模型中随搜索状态变化的
3 维动态节点特征：

- `0`：保留原始的 3 维动态特征；
- `1`：将特征张量全部置零，其余输入、网络结构和训练流程保持不变。

## 实现

消融开关同时覆盖：

- 添加 Actor；
- 删除 Actor；
- Critic；
- PPO 使用的旧策略副本。

特征置零使用 `torch.zeros_like`，因此开启消融前后的张量形状完全一致，
不会改变网络参数结构或影响已有 checkpoint 的加载。

### 涉及到的文件以及相关的行数

- `MWVC/options.py:29-30`：定义 `ablate_move_zeros` 参数。
- `MWVC/run.py:37-51`：将消融开关传入添加 Actor、删除 Actor 和 Critic。
- `MWVC/DRL_model/Model_WVC.py:31-74`：Actor 保存开关并传入动态特征生成函数。
- `MWVC/DRL_model/Model_WVC.py:112-163`：Critic 开关传递以及动态特征统一置零逻辑。
- `MWVC/verify_task1_ablation.py:1-54`：题目 1 定向验证脚本。

## 定向验证

验证环境：Python 3.12.14、PyTorch 2.13.0、PyTorch Geometric 2.8.0.post1、
Apple arm64 CPU。

```text
test_flag_reaches_current_and_old_actor_critic_models ... ok
test_move_features_are_zeroed_without_changing_shape ... ok

Ran 2 tests in 0.021s
OK
```

真实张量检查结果：

- 原始与消融模式的动态特征形状均为 `(1, 3, 3)`；
- 原始特征包含 5 个非零值；
- 开启消融后包含 0 个非零值。

## CPU 小规模对照实验

两组实验均使用 `n_size=20`、`graph_size=4`、`p=0.2`、1 个 epoch、
2 个训练步、2 个评估步、CPU 和随机种子 `1234`。两组实验的唯一差异是
`ablate_move_zeros` 开关。

| 设置 | 初始验证权重 | 最终平均最优覆盖权重 |
|---|---:|---:|
| `ablate_move_zeros=0` | 759.75 | 754.25 |
| `ablate_move_zeros=1` | 759.75 | 758.25 |

MWVC 的目标值越低越好。本次小规模实验中，消融动态特征后目标值上升
`4.00`（约 `0.53%`），初步表明动态特征对模型有帮助。该实验主要用于确认
两条执行路径均能正常运行；如需得出统计上可靠的性能结论，还应扩大训练规模
并使用多个随机种子重复实验。

## 复现方式

```bash
cd MWVC
source .venv/bin/activate
python verify_task1_ablation.py
```
