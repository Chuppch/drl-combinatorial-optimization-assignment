# 题目 3：修复 `age` 对象共享

## 完成状态

已完成。

## 题目目标

MWVC 训练时，PPO 轨迹中保存的历史 `age` 快照和搜索环境继续使用的
当前 `age` 状态必须互相独立。后续搜索只能更新当前状态，不能改变已经记录
的历史轨迹。

## 问题定位

`train_step` 原来使用以下赋值回写当前状态：

```python
train_dataset['age'] = age_temp[-1]
```

这不会复制张量，因此 `train_dataset['age']` 和轨迹中的 `age_temp[-1]`
指向同一块存储。下一次 `train_step` 对当前 `age` 进行原地更新时，会同时
改写上一段 PPO 历史轨迹，使训练时的历史状态失真。

## 修复方案

在 `MWVC/train.py` 增加 `clone_current_age`，并在每个 `train_step` 结束时使用
`age_temp[-1].clone()` 回写当前状态。克隆后的数值不变，但底层存储已与
历史快照分离。

```python
train_dataset['age'] = clone_current_age(age_temp[-1])
```

### 涉及到的文件以及相关的行数

- `MWVC/train.py:17-19`：定义当前 `age` 状态的独立克隆函数。
- `MWVC/train.py:254-257`：在 `train_step` 结束时回写与历史快照分离的当前状态。
- `MWVC/verify_task3_age_isolation.py:1-29`：题目 3 存储隔离验证脚本。

## 验证结果

`MWVC/verify_task3_age_isolation.py` 包含 2 项定向测试：

1. 当前状态与历史快照数值相同，但 `data_ptr()` 不同；
2. 原地修改当前状态后，历史快照保持不变。

```text
test_current_age_has_independent_storage ... ok
test_current_updates_do_not_pollute_history ... ok

Ran 2 tests
OK
```

题目 1 的 2 项和题目 2 的 3 项回归测试也全部通过，`compileall` 无报错。

另外运行了一次真实 CPU 小图训练：`n_size=20`、`graph_size=4`、`p=0.2`、
1 个 epoch、4 个连续训练步、`ppo_num=4`、固定随机种子 `1234`。训练、PPO
更新和评估全部完成，最终平均最优覆盖权重为 `754.25`。

## 复现方式

```bash
cd MWVC
source .venv/bin/activate
python verify_task3_age_isolation.py
```
