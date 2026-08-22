# 题目 6：多重启采样评估（64×64）

## 完成状态

已完成。

## 任务目标

将单条 greedy 评估扩展为每张图的多条独立概率采样轨迹，在所有重启结果中
保留权重最小的可行解及其对应的布尔解向量。

新增参数：

- `--restart_num`：每张图的独立轨迹总数，默认 `64`；
- `--sample_batch`：一批并行执行的轨迹数，默认 `64`；
- `--eval_seed`：采样评估的独立随机种子，默认 `1234`。

默认验证集为 64 张图，每张图采样 64 条轨迹，对应题目的 64×64 评估。

## 实现

`MWVC/utils_MWVC/function.py` 中的 `validate_restart` 现在：

1. 使用 `sample_batch` 对总共 `restart_num` 条轨迹分批；
2. 每条轨迹在 `validate(..., deterministic=False)` 中按模型概率采样；
3. 每批按原始图恢复为 `(轨迹数, 图数)` 并取最小权重；
4. 跨批更新全局最优权重和其对应解向量；
5. 将结果写回 `dataset['bast_ans_w']` 和 `dataset['bast_ans']`。

最后一批使用 `min(sample_batch, 剩余轨迹数)`，所以无需要求
`restart_num` 被 `sample_batch` 整除。

`data_restart` 只复制以图 batch 为第一维的张量，不再对 `dataset['e']`
这类元组调用 `.repeat()`，因此修复了旧 `eval_only` 路径的运行时错误。

`eval_seed` 同时管理 Python、NumPy、PyTorch CPU / CUDA 随机流，评估结束后
恢复外部随机状态，避免干扰调用方。

### 涉及到的文件以及相关的行数

- `MWVC/options.py:47-53`：定义 `restart_num`、`sample_batch` 和 `eval_seed`。
- `MWVC/utils_MWVC/function.py:45-102`：实现分批多重启采样、随机流隔离与最优解聚合。
- `MWVC/utils_MWVC/function.py:105-115`：安全复制以图 batch 为首维的张量数据。
- `MWVC/run.py:130-134`：在 `eval_only` 路径调用多重启评估。
- `MWVC/verify_task6_restart_evaluation.py:1-118`：题目 6 定向验证脚本。

## 定向验证

`MWVC/verify_task6_restart_evaluation.py` 包含 4 项测试：

```text
test_data_restart_repeats_tensors_and_ignores_edge_tuple ... ok
test_eval_seed_is_reproducible_and_restores_global_rngs ... ok
test_options_match_64_by_64_evaluation_defaults ... ok
test_restart_batches_select_matching_best_solutions ... ok

Ran 4 tests
OK
```

验证内容包括：64×64 默认参数、非整除分批、元组数据处理、最优权重与
解向量的正确对应，以及相同 `eval_seed` 的结果可复现与外部随机流恢复。

题目 1–5 共 15 项回归测试均通过，`compileall` 无报错。

## CPU 小图评估

按题目建议使用 `restart_num=8`，并故意设为 `sample_batch=3`，对 4 张
`n=20`、`p=0.2` 的 ER 图执行 2 步采样搜索。轨迹按 `3+3+2` 分批：

```text
已完成轨迹：3/8，当前最优解平均：669.25
已完成轨迹：6/8，当前最优解平均：669.25
已完成轨迹：8/8，当前最优解平均：669.25
```

使用 `eval_seed=2026` 独立运行两次，每批进度和最终平均最优权重完全一致。

## 复现方式

```bash
cd MWVC
source .venv/bin/activate
python verify_task6_restart_evaluation.py
```
