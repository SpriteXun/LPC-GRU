# Synthetic data generation

The [reference equations](reference.md) define the analytical generator. The elastic tolerance is 10⁻⁸ MPa. A plastic return must satisfy a residual tolerance of 10⁻⁹ MPa within 60 safeguarded Newton iterations, with an upper multiplier bound of 0.05. Failed increments are retried with 2, 4, 8 and 16 equal substeps from the original state.

## Algorithm 1. Generation of synthetic data using the reference DP–damage model

**Input** — Material specifications and twelve [loading paths](dataset.md).

**Output** — 108 trajectories, material parameters and a trajectory index.

```text
01  Draw six parameter sets with seed 1701 and prescribe three additional sets.
02  For each material and path
03      Construct the elastic stiffness and the initial hydrostatic state.
04      Set plastic strain, plastic internal time and damage to zero.
05      Record the initial state.
06      For each of the 96 loading increments
07          Retain the input state and determine the prescribed controls.
08          Repeat
09              Construct a strain increment from the current controls.
10              Start each trial from the same input state.
11              For each substep of the current integration attempt
12                  Compute the elastic trial effective stress and its invariants.
13                  Evaluate friction and cohesion and convert them to DP parameters.
14                  If the trial yield function exceeds the elastic tolerance
15                      Freeze the flow coefficient and solve for the plastic multiplier.
16                      On failure, abandon the attempt and retry with finer substeps.
17                      Update plastic strain and internal time, allowing for apex return.
18                      Update irreversible damage at the returned mean effective stress.
19                  End if
20                  Compute nominal stress and advance the working state.
21              End for
22              Under mixed control, correct the lateral strain if required.
23          Until the controls are satisfied or the solve fails
24          On mixed-control failure, bisect the axial and lateral load changes
25              recursively from the input state to a maximum depth of four.
26          If no attempt succeeds, reject the increment and stop.
27          Accept the state and record total strain, stress, plastic strain, κ and D.
28      End for
29      Save the trajectory and its material, path and split identifiers.
30  End for
```

Mixed control targets the mean lateral nominal stress. The lateral solve uses a centered difference for the slope and a line search. Each half of a cutback uses its own input state. Intermediate iterations and substeps do not add rows to the saved trajectory.
