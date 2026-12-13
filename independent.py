"""Fresh independent normal draws for the simultaneous audit. No Sobol points."""

import numpy as np
from model import cache, inputs, grow
from schedule import GRID

SEED = 83071564
BATCH = 100000
REPS = 64


def generate():
    rng = np.random.default_rng(SEED)
    for i in range(REPS):
        Z = rng.normal(size=(BATCH, 6))
        path = cache / f"independent_{i:02d}.npz"
        if path.exists():
            continue
        t, _, a, c = grow(inputs(Z), times=GRID)
        use = t < 40
        np.savez(path, t=t[use], a=a[use], c=c[use])
        print(i, use.sum(), flush=True)


if __name__ == "__main__":
    generate()
