"""Synthetic runs to test the code before OpenFAST works. NOT for results."""
import numpy as np, pandas as pd
from config import INPUTS, TARGETS

t = np.arange(0, 400, 0.2)
for hs in (2, 4, 7):
    for s in (1, 2, 3, 4):
        r = np.random.default_rng(100 * hs + s)
        cols = {c: hs * np.sin(2 * np.pi * t / r.uniform(8, 14) + r.uniform(0, 6))
                   + r.normal(0, 0.1, len(t)) for c in INPUTS + TARGETS}
        pd.DataFrame({"Time": t, **cols}).to_csv(f"data/fake_hs{hs}_s{s}.csv", index=False)
