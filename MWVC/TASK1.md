# Task 1: Dynamic-feature ablation

## Implementation

`--ablate_move_zeros 0` keeps the original three dynamic node features.
`--ablate_move_zeros 1` replaces the same three-dimensional tensor with zeros
for the add actor, delete actor, critic, and copied old policy.

## Verification

Environment: Python 3.12.14, PyTorch 2.13.0, PyTorch Geometric 2.8.0.post1,
Apple arm64 CPU.

```text
test_flag_reaches_current_and_old_actor_critic_models ... ok
test_move_features_are_zeroed_without_changing_shape ... ok

Ran 2 tests in 0.021s
OK
```

The tensor check confirmed that both modes return shape `(1, 3, 3)`: the
original tensor contained 5 non-zero values, while the ablated tensor contained
0 non-zero values.

## Small controlled smoke experiment

Both runs used `n_size=20`, `graph_size=4`, `p=0.2`, one epoch, two training
steps, two evaluation steps, CPU only, and seed `1234`. The only experimental
difference was `ablate_move_zeros`.

| Setting | Initial validation weight | Final mean best-cover weight |
|---|---:|---:|
| `ablate_move_zeros=0` | 759.75 | 754.25 |
| `ablate_move_zeros=1` | 759.75 | 758.25 |

For this smoke run, ablating the dynamic features increased the objective by
`4.00` (about `0.53%`); lower is better for MWVC. This confirms that both paths
run correctly, but a multi-seed, longer experiment is required for a statistically
reliable performance conclusion.
