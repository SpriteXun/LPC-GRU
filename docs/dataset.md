# Synthetic dataset

The 108 files in [data](../data) are synthetic material-point histories. Compression is positive. Stresses are nominal stresses in MPa. Strains are dimensionless. Each history starts with the hydrostatic state at the prescribed initial confinement. The total strain includes this initial elastic strain.

| NPZ key | Shape | Quantity |
|---|---|---|
| `eps` | (97, 6) | Total strain |
| `sigma` | (97, 6) | Nominal stress |
| `eps_p` | (97, 6) | Plastic strain |
| `kappa` | (97,) | Accumulated plastic internal time |
| `D` | (97,) | Irreversible scalar damage |

All arrays are float64. Components follow xx, yy, zz, xy, yz, zx. Strain arrays use engineering shear and stress arrays use physical shear. Array row 0 is the initial state. The index stores the material ID, path, split, initial confinement, increment count, maximum substep count, maximum lateral stress residual (MPa) and file name. The residual field is zero by convention for strain-controlled paths.

## Materials

[materials.json](../data/materials.json) gives the original full-precision parameters in zero-based order. The scenarios explore strength, softening and confinement sensitivity. They are not specimen calibrations or a statistical distribution of natural rocks.

For IDs 0–5, NumPy `default_rng(1701)` draws one value per row in the order below for each material. Each interval is uniform with an excluded upper endpoint. IDs 6–8 use prescribed values. The last row is fixed for IDs 0–5.

| Field | Unit | IDs 0–5 | ID 6 | ID 7 | ID 8 |
|---|---|---:|---:|---:|---:|
| E | MPa | [25000, 40000) | 30000 | 30000 | 30000 |
| phi_p | degrees | [27, 36) | 30 | 28 | 28 |
| phi_r | degrees | [18, 24) | 26 | 28 | 28 |
| c_p | MPa | [17, 28) | 22 | 22 | 22 |
| c_r | MPa | [1.5, 4) | 5 | 5 | 10 |
| kappa_m | – | [0.0008, 0.0016) | 0.0012 | 0.0012 | 0.0012 |
| kappa_s | – | [0.004, 0.006) | 0.010 | 0.008 | 0.020 |
| beta_0 | – | [0.25, 0.50) | 0.20 | 0.20 | 0.20 |
| D_max0 | – | [0.65, 0.85) | 0.50 | 0.35 | 0.25 |
| kappa_D1 | – | 0.001 | 0.008 | 0.006 | 0.020 |

All nine sets share `nu` = 0.25, `m0` = 0.45, `n_soft` = 4, `kappa_beta` = 0.008 and `kappa_D0` = 0.003. Pressure scales `p_d`, `p_w` and `p_Dmax` are 25, 12 and 80 MPa. The coefficients `kappa_D0_p` and `kappa_D1_p` are 0.00006 and 0.10 per MPa.

IDs 6 and 7 introduce milder softening with evolving and constant friction angles, respectively. ID 8 uses gradual softening and limited damage. It was added for a post hoc assessment and excluded from training and early stopping. The original material names and split labels are retained for traceability.

## Loading paths

The file ID is 12 times the material ID plus the path ID. The normalized loading coordinate is t = n/96. Strains below are offsets from the initial state. Piecewise linear paths are sampled at these stations. Except for paths 0–3, the initial confinement is 15 MPa.

| ID | Index label | Control |
|---|---|---|
| 0–3 | triaxial_0, triaxial_10, triaxial_30, triaxial_60 | Axial strain 0.018t at constant lateral stress of 0, 10, 30 or 60 MPa |
| 4 | unload_reload | Axial strain 0, 0.008, 0.006, 0.018 at t = 0, 0.45, 0.65, 1 under 15 MPa |
| 5 | variable_confinement | Axial strain 0.018t with lateral stress 15, 30, 5, 20 MPa at t = 0, 0.4, 0.7, 1 |
| 6 | plane_strain | Normal strains (−0.003t, 0, 0.018t) |
| 7 | shear | xy shear strain 0.025t |
| 8 | nonproportional | Baseline normal strains with xy and yz ramps from t = 0.4 and 0.65 to 0.012 and 0.007 |
| 9 | reverse_shear | xy shear strain 0, 0.018, 0.010, 0.025 at t = 0, 0.4, 0.65, 1 |
| 10 | hydrostatic | Equal normal strain offsets of 0.003t along all three axes |
| 11 | rotating | Baseline normal strains with xy = 0.008 sin(πt) and yz = 0.008[1 − cos(πt)] |

The baseline normal strains are (−0.003t, −0.003t, 0.018t). Unspecified strain components on paths 6–11 are zero. Paths 0–5 solve for equal lateral strain increments to match the target mean lateral nominal stress.

## Data partition

[teacher_index.json](../data/teacher_index.json) assigns whole trajectories to splits. Material-level assignments take precedence.

| Split | Count | Selection |
|---|---:|---|
| val_material | 12 | Material 4 |
| test_material | 12 | Material 5 |
| test_fem_context | 12 | Material 8, post hoc parameter-domain assessment |
| val_path | 6 | Path 8 for the remaining materials |
| test_path | 12 | Paths 5 and 11 for the remaining materials |
| train | 54 | Remaining combinations |

## Numerical reliability

All 108 stored trajectories completed at 96 increments. An earlier increment-refinement check completed 107 trajectories at all three resolutions. Material 2 on path 4 (file ID 28) failed the lateral line search during unloading at steps 117/192 and 232/384. The original 96-step record remains in the dataset.

For the 107 common trajectories, the median and maximum relative differences between 96 and 384 increments were 0.0785% and 2.3538%. Each difference is the Frobenius norm of the change in the six nominal stress components at the 97 common stations divided by the norm of the finer history. This includes the discretization of loading reversals. The finer solution is a numerical comparison, not ground truth.

The data illustrate pressure-dependent strength and softening. The volumetric response and high-pressure hardening can differ from rock tests. The reference model has no compaction cap. Damage is a model variable. The generator here reproduces the 96-increment dataset.
