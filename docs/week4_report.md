# Week 4 Report — AeroTwin

## Objective
Prepare the AeroTwin prototype for efficient inference and a clearer comparison-oriented digital-twin dashboard.

## Planned scientific ML work
1. Profile the current PyTorch PINN training and inference paths to identify time and memory bottlenecks.
2. Add device selection so the model can run on CUDA when a compatible GPU is available and fall back to CPU otherwise.
3. Benchmark inference over documented batches of space-time query points.
4. Measure runtime and memory use across suitable batch sizes; record hardware, software versions and precision settings.
5. Compare PINN inference with a traditional CFD reference only when a reproducible CFD dataset or benchmark with matching geometry, material properties and boundary conditions is available.

## Planned simulation and UI work
1. Refine dashboard layout, labels, legends and time controls.
2. Add analytic charts for temperature trends and measured inference latency.
3. Display PINN and CFD/reference curves only when both datasets are available and their conditions are comparable.
4. Add clear units, model metadata and an explanation of whether displayed values are measured, simulated or illustrative.

## Expected repository deliverables
- Device-aware inference and profiling utilities.
- Reproducible benchmark script and recorded benchmark metadata.
- Dashboard charts and improved UI presentation.
- A Week 4 report containing measured results, limitations and screenshots or saved plots where available.

## Current status and limitations
This is a Week 4 implementation plan, not a completion claim. The repository currently has a prototype PINN training script and a React/Three.js dashboard scaffold. GPU optimization, measured large-mesh performance, CFD comparison and final UI polish have not yet been completed or validated. The GitHub Actions CI workflow builds the frontend and runs backend tests; this is not a GPU training benchmark. The configured cloud runner is a standard CPU runner, so it must not be described as GPU acceleration.

## Validation checklist
- Verify CPU execution and CUDA execution separately when CUDA hardware is available.
- Check numerical consistency between CPU and GPU predictions within a stated tolerance.
- Report latency, batch size, hardware and memory measurements.
- Use a CFD reference only after confirming matching physical assumptions and units.
- Ensure charts distinguish actual model outputs from mock or illustrative data.
