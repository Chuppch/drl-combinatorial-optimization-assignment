# 题目 2：修复推理路径的禁忌更新问题

## 问题定位

推理函数中，局部变量 `ans` 直接引用 `dataset['ans']`。搜索过程会原地修改
`ans`，因此在更新禁忌表时执行：

```python
ans & (~dataset['ans'])
```

比较的是同一个已被修改的张量，结果必然全部为 `False`，新加入的节点不会进入禁忌表。
训练路径使用独立的历史解进行比较，不存在这个问题，因此本题只修改推理路径。

## 实现

新增 `--taboo_fix {0,1}`：

- `0`：默认值，保留原来的失效行为；
- `1`：在每个推理步开始时克隆修改前的解，完成搜索后用当前解与该快照比较，
  正确识别本轮新加入的节点。

快照只在修复模式下创建，旧模式的行为与额外开销均保持不变。

### 涉及到的文件以及相关的行数

- `MWVC/options.py:55-56`：定义 `taboo_fix` 兼容开关。
- `MWVC/utils_MWVC/function.py:119-123`：封装新旧模式的禁忌节点掩码计算。
- `MWVC/utils_MWVC/function.py:141,176`：读取开关并在推理步开始前保存解快照。
- `MWVC/utils_MWVC/function.py:245-250`：使用修复后的掩码更新禁忌表。
- `MWVC/verify_task2_taboo_fix.py:1-64`：题目 2 定向验证脚本。

## 验证

验证脚本：`verify_task2_taboo_fix.py`。

```text
test_fixed_mask_only_contains_newly_added_nodes ... ok
test_fixed_mode_detects_new_node_despite_dataset_alias ... ok
test_option_defaults_to_legacy_and_accepts_fixed_mode ... ok

Ran 3 tests
OK
```

定向测试主动复现 `ans` 与 `dataset['ans']` 的对象别名：

- `taboo_fix=0` 时禁忌掩码仍为空，证明兼容旧行为；
- `taboo_fix=1` 时仅标记本轮新加入的节点；
- 默认参数为 `0`，显式传入 `1` 后启用修复。

此外，两种模式均在 `n_size=20`、`graph_size=4`、CPU、固定种子 `1234`
的小规模训练期推理 smoke test 中成功完成，最终平均最优覆盖权重均为 `754.25`。
该 smoke test 用于确认两条执行路径均可运行，不用于比较性能。

运行验证：

```bash
cd MWVC
source .venv/bin/activate
python verify_task2_taboo_fix.py
```
