# Day 4 — Synthetic Data and Baseline Training Pipeline

## What was added
- `backend/src/generate_data.py`: creates reproducible synthetic samples with columns x, y, z, t and temperature.
- `backend/src/train_model.py`: loads the CSV, trains the PyTorch temperature network with Adam and mean squared error, and saves model weights.
- `backend/tests/test_generate_data.py`: checks the generated dataset structure, coordinate range and toy formula boundary value.

## Run from the repository root

Install dependencies:
```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

Generate 2,000 synthetic rows:
```bash
python -m backend.src.generate_data --samples 2000
```

Train the baseline network:
```bash
python -m backend.src.train_model --epochs 300
```

Run tests:
```bash
python -m pytest backend/tests -q
```

## Important scientific limitation
The generated temperature field is a toy mathematical function used to test the data and training pipeline. It is not measured turbine data and has not been shown to satisfy the turbine's governing heat equation or real boundary conditions. This is supervised baseline training, not PINN training. Physics-informed loss and equation auditing are future steps.
