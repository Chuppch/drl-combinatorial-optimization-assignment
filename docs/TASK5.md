# 题目 5：ER / BA 随机图生成器

## 完成状态

已完成。

## 任务目标

为 MWVC 实现两种随机无向图：

- ER：每对不同顶点以概率 `p` 独立连边；
- BA：每个新顶点按已有顶点的度数进行优先连接，并连接 `m` 个不同旧顶点。

两种生成器都不允许自环和重边，每个顶点的权重是闭区间 `[20,120]`
中的随机整数。

## 实现

- `MWVC/options.py`：增加 `--graph_type {er,ba}` 和 `--ba_m`；
- `MWVC/utils_MWVC/function.py`：新增 `generate_er_adjacency` 和
  `generate_ba_adjacency`，并由原 `generate_graphs` 统一返回 MWVC 数据结构；
- `MWVC/utils_MWVC/weighting.py`：将 `randint` 排他上界设为 `121`，
  使题目要求的权重 `120` 也可被采样；
- `MWVC/run.py`、`MWVC/train.py` 和 `MWVC/profile_solve.py`：把图类型与
  BA 参数传入生成器。

ER 只在严格下三角区域采样一次，然后镜像到上三角，所以每条无向边
只会生成一次且对角线恒为假。

BA 以 `m+1` 个顶点的完全图为种子，每个新顶点根据当前度数分布进行
无放回采样，因此每个新顶点一定有 `m` 个不同旧邻居。

### 涉及到的文件以及相关的行数

- `MWVC/options.py:19-22`：定义 `graph_type` 和 `ba_m` 参数。
- `MWVC/utils_MWVC/function.py:327-386`：实现 ER、BA 邻接矩阵及统一数据集生成入口。
- `MWVC/utils_MWVC/weighting.py:1-18`：统一生成 `[20,120]` 闭区间内的整数权重。
- `MWVC/run.py:113-117`：验证集生成时传入图类型参数。
- `MWVC/train.py:29-33`：训练集生成时传入图类型参数。
- `MWVC/profile_solve.py:74-79`：性能测量生成实例时传入图类型参数。
- `MWVC/verify_task5_graph_generators.py:1-68`：题目 5 定向验证脚本。

## 定向验证

`MWVC/verify_task5_graph_generators.py` 包含 5 项测试：

```text
test_ba_uses_preferential_attachment_without_duplicate_edges ... ok
test_er_extreme_probabilities ... ok
test_invalid_ba_m_is_rejected ... ok
test_options_default_to_er_and_accept_ba ... ok
test_weights_are_inclusive_integer_range ... ok

Ran 5 tests
OK
```

验证覆盖：

- ER 在 `p=0` 时无边，`p=1` 时生成完全图；
- ER / BA 都对称、无自环；
- BA 的总边数符合理论值，每个新顶点恰有 `m` 个旧邻居；
- 权重是 `[20,120]` 范围内的整数；
- 非法 `m` 会明确报错。

题目 1–4 共 10 项回归测试均通过，`compileall` 无报错。

## CPU 小图训练

两种图分别运行了相同规模的真实训练：`n_size=20`、`graph_size=4`、
1 个 epoch、4 个 `train_step`、`ppo_num=4`、CPU、随机种子 `1234`。

| 图类型 | 参数 | 训练与反向传播 | 最终平均最优覆盖权重 |
|---|---|---|---:|
| ER | `p=0.2` | 成功 | 669.25 |
| BA | `m=2` | 成功 | 521.50 |

该实验用于确认两种数据可直接进入 ConstructWVC、模型编码、搜索与 PPO 路径，
不用于比较两类图的解质量。

## 复现方式

```bash
cd MWVC
source .venv/bin/activate
python verify_task5_graph_generators.py
```
