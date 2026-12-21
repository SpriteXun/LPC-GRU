"""Generate the 108 reference histories in a new directory."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from reference_dp import RockParams, advance, initial, elastic_matrix, stress_from_state, mixed_step

PATHS = (
    "triaxial_0", "triaxial_10", "triaxial_30", "triaxial_60",
    "unload_reload", "variable_confinement", "plane_strain", "shear",
    "nonproportional", "reverse_shear", "hydrostatic", "rotating",
)
N = 96


def materials():
    rng = np.random.default_rng(1701)
    bounds = {
        "E": (25000, 40000), "phi_p": (27, 36), "phi_r": (18, 24),
        "c_p": (17, 28), "c_r": (1.5, 4), "kappa_m": (0.0008, 0.0016),
        "kappa_s": (0.004, 0.006), "beta_0": (0.25, 0.5), "D_max0": (0.65, 0.85),
    }
    result = []
    for i in range(6):
        values = {key: float(rng.uniform(*limits)) for key, limits in bounds.items()}
        result.append(RockParams(**values, name=f"material_{i}"))
    result.extend([
        RockParams(phi_p=30., phi_r=26., D_max0=.5, kappa_D1=.008, kappa_s=.01,
                   c_r=5., beta_0=.2, name="FEM_mild_friction_softening"),
        RockParams(phi_p=28., phi_r=28., D_max0=.35, kappa_D1=.006, kappa_s=.008,
                   c_r=5., beta_0=.2, name="FEM_cohesion_softening"),
        RockParams(phi_p=28., phi_r=28., c_r=10., kappa_s=.02, D_max0=.25,
                   kappa_D1=.02, beta_0=.2, name="bounded_softening_FEM_extrapolation"),
    ])
    return result


def split(i, kind):
    if i in (4, 5, 8):
        return {4: "val_material", 5: "test_material", 8: "test_fem_context"}[i]
    if kind in ("rotating", "variable_confinement"):
        return "test_path"
    return "val_path" if kind == "nonproportional" else "train"


def prescribed_strain(kind, t):
    path = np.zeros((len(t), 6))
    path[:, 2] = .018 * t
    path[:, 0] = path[:, 1] = -.003 * t
    if kind == "plane_strain":
        path[:, 1] = 0
    elif kind == "shear":
        path[:, :3] = 0
        path[:, 3] = .025 * t
    elif kind == "nonproportional":
        path[:, 3] = .012 * np.maximum(t - .4, 0) / .6
        path[:, 4] = .007 * np.maximum(t - .65, 0) / .35
    elif kind == "reverse_shear":
        path[:, :3] = 0
        path[:, 3] = np.interp(t, [0, .4, .65, 1], [0, .018, .010, .025])
    elif kind == "hydrostatic":
        path[:, :3] = .003 * t[:, None]
    elif kind == "rotating":
        path[:, 3] = .008 * np.sin(np.pi * t)
        path[:, 4] = .008 * (1 - np.cos(np.pi * t))
    else:
        raise ValueError(kind)
    return path


@torch.no_grad()
def trajectory(job):
    torch.set_num_threads(1)
    idx, p, directory = job
    i, j = divmod(idx, len(PATHS))
    kind = PATHS[j]
    p0 = float(kind.split("_")[-1]) if kind.startswith("triaxial") else 15.
    point = initial(p, confinement=p0)
    stress = stress_from_state(elastic_matrix(p.E, p.nu), point.eps, point.state)
    t = np.linspace(0, 1, N + 1)
    if j < 6:
        axial = .018 * t
        lateral = np.full_like(t, p0)
        if kind == "unload_reload":
            axial = np.interp(t, [0, .45, .65, 1], [0, .008, .006, .018])
        if kind == "variable_confinement":
            lateral = np.interp(t, [0, .4, .7, 1], [15, 30, 5, 20])
    else:
        path = prescribed_strain(kind, t)

    history = {key: [] for key in ("eps", "sigma", "eps_p", "kappa", "D")}
    max_substeps, max_residual = 1, 0.
    for n in range(N + 1):
        if n:
            if j < 6:
                dz = torch.tensor([axial[n] - axial[n - 1]])
                stress, point, info = mixed_step(p, point, dz, float(lateral[n]))
                max_residual = max(max_residual, info["lateral_residual"])
            else:
                de = torch.tensor(path[n:n + 1] - path[n - 1:n])
                stress, point, info = advance(p, point, de)
            max_substeps = max(max_substeps, info["substeps"])
        state = point.state
        for key, value in zip(history, (point.eps, stress, state.eps_p, state.kappa, state.D)):
            history[key].append(value[0].numpy().copy())

    filename = f"teacher_{idx:03d}.npz"
    np.savez_compressed(directory / filename, **history)
    return dict(id=idx, material=i, kind=kind, split=split(i, kind),
                initial_confinement=p0, n_steps=N, max_substeps=max_substeps,
                max_lateral_residual=max_residual, file=filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("generated"))
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    params = materials()
    jobs = [(idx, params[idx // 12], args.output) for idx in range(108)]
    if args.workers == 1:
        records = list(map(trajectory, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            records = list(pool.map(trajectory, jobs))
    for name, value in [("materials", [asdict(p) for p in params]), ("teacher_index", records)]:
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    print(f"Wrote {len(records)} trajectories to {args.output}")


if __name__ == "__main__":
    main()
