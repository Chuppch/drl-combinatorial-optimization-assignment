# DRL Combinatorial Optimization Assignment

Coursework implementations for deep-reinforcement-learning-based combinatorial
optimization, covering the Minimum Weight Vertex Cover (MWVC) and SVRAP models.

## Repository structure

- `MWVC/`: baseline model and coursework tasks 1-6.
- `SVRAP/`: policy-network and metaheuristic solver for coursework task 7.

The coursework is designed for validation on small graphs (`n <= 50`) using CPU-only
runs. Each completed task should include the implementation, a focused verification
script with captured output, and a short explanation of the approach.

## Source provenance

- MWVC baseline: `https://gitee.com/guoyh1288/drl_-mwvc.git`, based on commit
  `ad6ed13`.
- SVRAP baseline: `https://github.com/ivorysillegalss/svrap.git`, based on commit
  `87e13be`.

The upstream repositories are flattened into this coursework repository so that a
single clone contains all source code. Their nested Git metadata is intentionally not
tracked.
