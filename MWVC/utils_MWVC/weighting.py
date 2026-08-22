# ER/BA 图节点赋权的唯一来源。randint 的上界为开区间，
# 因此 W_HIGH 设为 121，使题目要求的 [20, 120] 两端都可取。
# torch/numpy 采用惰性导入：data_create 只需 numpy，不会因此被迫加载 torch。

W_LOW = 20
W_HIGH = 121


def sample_weights_torch(shape, device):
    """生成 torch float32 权重张量，形状 shape，落在 [W_LOW, W_HIGH)。"""
    import torch
    return torch.randint(W_LOW, W_HIGH, shape, dtype=torch.float32, device=device)


def sample_weights_np(n):
    """生成长度为 n 的 numpy 整数权重数组，落在 [W_LOW, W_HIGH)。"""
    import numpy as np
    return np.random.randint(W_LOW, W_HIGH, n)
