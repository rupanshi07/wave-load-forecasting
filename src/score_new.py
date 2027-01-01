"""Score ridge and the saved Transformer models on final_data/. No retraining of the networks.
Usage: python -u src/score_new.py"""
import ast, json, re
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import Ridge
from config import *

COLS, NT = INPUTS + TARGETS, len(TARGETS)
cfg = json.loads(Path("best_config.json").read_text())["transformer"]
HIDDEN, BLOCKS = cfg["hidden"], 2
# take the model definition from train.py without running its training code
tree = ast.parse(Path("src/train.py").read_text())
tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PatchTransformer"]
exec(compile(tree, "train.py", "exec"))

load = lambda d: {p.stem: pd.read_csv(p) for p in sorted(Path(d).glob("*.csv"))}
runs, new = load("data"), load("final_data")
hs = lambda n: float(re.search(r"hs([\d.]+)_", n)[1])
normal = [n for n in runs if hs(n) < SEVERE_HS]
train = [n for n in normal if int(n.rsplit("_s", 1)[1]) <= 2]
val = [n for n in normal if int(n.rsplit("_s", 1)[1]) == 3]
stack = np.concatenate([runs[n][COLS].values for n in train])
mu, sd = stack.mean(0), stack.std(0) + 1e-8
runs.update(new)

def windows(names):
    X, Y = [], []
    for n in names:
        a = ((runs[n][COLS].values - mu) / sd).astype("float32")
        for i in range(0, len(a) - LOOKBACK - HORIZON + 1, STRIDE):
            X.append(a[i:i + LOOKBACK])
            Y.append(a[i + LOOKBACK:i + LOOKBACK + HORIZON, -NT:])
    return np.stack(X), np.stack(Y)

(Xtr, Ytr), (Xv, Yv) = windows(train), windows(val)
feats = lambda X: np.hstack([X[:, ::5].reshape(len(X), -1), X[:, -1]])
ridge = min((Ridge(alpha=a).fit(feats(Xtr), Ytr.reshape(len(Ytr), -1)) for a in (0.01, 0.1, 1, 10, 100)),
            key=lambda m: ((m.predict(feats(Xv)) - Yv.reshape(len(Yv), -1)) ** 2).mean())

models = []
for s in (0, 1, 2):
    m = PatchTransformer()
    m.load_state_dict(torch.load(f"transformer_{s}_None.pt", map_location="cpu"))
    models.append(m.eval())

def scores(pred, Y):
    e = np.abs((pred - Y) * sd[-NT:])
    peak = np.abs(Y) >= np.quantile(np.abs(Y), 0.95, axis=(0, 1))
    return (np.sqrt((e ** 2).mean((0, 1))),
            np.array([e[..., j][peak[..., j]].mean() for j in range(NT)]))

for part, names in (("new_normal", [n for n in new if hs(n) < SEVERE_HS]),
                    ("new_severe", [n for n in new if hs(n) >= SEVERE_HS])):
    X, Y = windows(names)
    r = scores(ridge.predict(feats(X)).reshape(Y.shape), Y)
    with torch.no_grad():
        t = np.array([scores(np.concatenate([m(torch.from_numpy(X[i:i + 512])).numpy()
                                             for i in range(0, len(X), 512)]), Y) for m in models])
    for j, name in enumerate(TARGETS):
        print(f"{part} {name:9s} RMSE ridge {r[0][j]:8.0f}  transformer {t[:, 0, j].mean():8.0f} +/- "
              f"{t[:, 0, j].std(ddof=1):.0f}   peakMAE ridge {r[1][j]:8.0f}  transformer {t[:, 1, j].mean():8.0f}")
