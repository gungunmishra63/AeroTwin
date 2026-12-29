"""Measure forward-pass latency for the AeroTwin temperature network."""
import argparse
import json
import time
from pathlib import Path

import torch

from backend.src.temperature_model import TemperatureNetwork


def benchmark_forward(batch_size=4096, warmup=10, iterations=50, device=None):
    """Return mean and median inference latency in milliseconds."""
    if batch_size <= 0 or warmup < 0 or iterations <= 0:
        raise ValueError("batch_size and iterations must be positive; warmup cannot be negative")
    selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = TemperatureNetwork().to(selected).eval()
    coordinates = torch.rand((batch_size, 4), device=selected)

    with torch.no_grad():
        for _ in range(warmup):
            model(coordinates)
        if selected.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        for _ in range(iterations):
            start = time.perf_counter()
            model(coordinates)
            if selected.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000.0)

    ordered = sorted(timings)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "device": str(selected),
        "batch_size": batch_size,
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "mean_latency_ms": sum(timings) / len(timings),
        "median_latency_ms": median,
        "throughput_samples_per_second": batch_size / (sum(timings) / len(timings) / 1000.0),
        "note": "network forward-pass microbenchmark; not a CFD comparison",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--output", type=Path, default=Path("backend/outputs/inference_benchmark.json"))
    args = parser.parse_args()
    result = benchmark_forward(args.batch_size, args.warmup, args.iterations, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
