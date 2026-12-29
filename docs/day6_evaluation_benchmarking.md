# Day 6 — Evaluation and Performance Benchmarking

## Work completed
- Added a held-out synthetic-sensor evaluation utility for saved inverse-PINN checkpoints.
- Added MAE, MSE and RMSE metrics plus absolute error in the estimated thermal diffusivity relative to the known manufactured reference.
- Added a CPU/CUDA-aware inference microbenchmark with warm-up, synchronization for CUDA, mean/median latency and throughput.
- Added unit tests for metric calculations and CPU benchmark output.

## How to run
```bash
python -m backend.src.evaluate_inverse_pinn --checkpoint backend/outputs/inverse_pinn.pt
python -m backend.src.benchmark_inference --device cpu
```

For CUDA (only on a machine with a CUDA-enabled PyTorch installation):
```bash
python -m backend.src.benchmark_inference --device cuda
```

## Limitations
The evaluation uses held-out synthetic observations from the same manufactured solution, not real turbine sensor data. The benchmark measures only the current neural network forward pass; it is not a full 3D mesh benchmark and does not compare against CFD. No numeric performance result is claimed until the scripts are executed and their JSON outputs are reviewed.
