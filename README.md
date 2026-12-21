# Synthetic rock loading histories

This dataset accompanies the LPC-GRU study. It contains 108 synthetic material-point histories for nine material parameter sets and twelve loading paths. Each history starts at the initial confinement and spans 96 increments. An analytical Drucker–Prager damage model generates the data.

- [Dataset](docs/dataset.md) describes the arrays, units, parameter sampling, loading paths, data partitions and numerical limitations.
- [Reference model](docs/reference.md) gives the evolution equations.
- [Algorithm 1](docs/algorithms.md) outlines the integration procedure.

## Read a trajectory

Only NumPy is required to read the stored histories. Run the following from the repository root.

```python
import json
from pathlib import Path

import numpy as np

data = Path("data")
index = json.loads((data / "teacher_index.json").read_text())
materials = json.loads((data / "materials.json").read_text())
record = index[0]
print(record["kind"], record["split"], materials[record["material"]]["E"])
with np.load(data / record["file"]) as history:
    print(history["sigma"].shape)  # (97, 6)
```

## Regenerate the dataset

Use a fresh Python environment with NumPy and PyTorch. The generator runs on the CPU and has been tested with Python 3.12.

```sh
python -m pip install -r requirements.txt
python generate.py --output generated
```

The generator creates a new output directory and stops if it already exists. Use `--workers 4` for four parallel processes. The two scripts, `generate.py` and `reference_dp.py`, run independently of the stored data. Small floating-point differences in the output arrays and lateral stress residuals can occur.

This release covers synthetic data generation only. It does not reproduce trained model predictions or finite element simulations.
