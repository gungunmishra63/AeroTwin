# Week 3 Report — AeroTwin

## Objective
Extend the heat-equation PINN prototype toward an inverse problem and add time-series playback to the digital-twin interface.

## Planned scientific ML work
1. Prepare mock temperature-sensor observations at selected spatial coordinates and timestamps.
2. Define an inverse-PINN setup in which thermal diffusivity (or another clearly specified material parameter) is treated as a trainable physical parameter.
3. Optimize the neural-network weights and the unknown physical parameter together using sensor-data loss and the heat-equation residual.
4. Record the estimated parameter, training loss and comparison between sensor observations and model predictions.
5. Evaluate the learned parameter against the known value used to generate the mock observations.

## Planned simulation and UI work
1. Extend the dashboard time control to represent a 10-second playback window.
2. Update the displayed temperature field as the selected time changes.
3. Add play, pause and scrub controls so the user can inspect the evolution of heat over time.
4. Clearly label any illustrative field separately from actual PINN inference output.

## Expected repository deliverables
- Mock sensor-data generator and documented data format.
- Inverse-PINN training module with a learnable physical parameter.
- Tests for parameter gradients, data shapes and reproducibility.
- Dashboard time-series playback controls.
- A Week 3 experiment note recording configuration, parameter estimate and evaluation results.

## Current status and limitations
This is a Week 3 implementation plan, not a completion claim. The current repository contains a forward heat-equation PINN prototype and a basic illustrative time control. Inverse parameter discovery, mock-sensor fitting and a verified 10-second PINN playback are not yet implemented or validated. The current prototype uses a simplified unit-cube heat equation with constant diffusivity; it is not a validated turbine simulation.

## Validation checklist
- Confirm that the inverse parameter receives finite, non-zero gradients.
- Check recovery of a known parameter from generated mock observations.
- Compare predictions at sensor locations with held-out observations.
- Confirm that playback changes the selected time and corresponding model output.
- Preserve training configuration and results so the experiment can be reproduced.
