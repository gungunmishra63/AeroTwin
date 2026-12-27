"""Generate clearly synthetic temperature samples for the AeroTwin prototype."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def temperature_formula(x, y, z, t):
    """Toy smooth field for pipeline testing; not a validated turbine solution."""
    return 300.0 + 20.0 * np.exp(-t) * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)


def generate_samples(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)
    coordinates = rng.uniform(0.0, 1.0, size=(n_samples, 4))
    x, y, z, t = coordinates.T
    temperature = temperature_formula(x, y, z, t)

    return pd.DataFrame({
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "temperature": temperature,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_temperature.csv"))
    args = parser.parse_args()

    data = generate_samples(args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Saved {len(data)} synthetic rows to {args.output}")


if __name__ == "__main__":
    main()
