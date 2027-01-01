"""Retrain ridge and the Transformer with one input group removed at a time.
Removed inputs are set to zero. Safe to re-run: finished runs are skipped.
Usage: python -u src/feature_removal.py"""
import ast, csv, json, re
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

LR = cfg["lr"]
runs = {p.stem: pd.read_csv(p) for p in sorted(Path("data").glob("*.csv"))}
hs = lambda n: float(re.search(r"hs([\d.]+)_", n)[1])
seed = lambda n: int(n.rsplit("_s", 1)[1])
normal = [n for n in runs if hs(n) < SEVERE_HS]
split = {"train": [n for n in normal if seed(n) <= 2],
         "val": [n for n in normal if seed(n) == 3],
         "test": [n for n in normal if seed(n) == 4],
         "severe": [n for n in runs if hs(n) >= SEVERE_HS]}
stack = np.concatenate([runs[n][COLS].values for n in split["train"]])
mu, sd = stack.mean(0), stack.std(0) + 1e-8

def windows(names):
    X, Y = [], []
    for n in names:
        a = ((runs[n][COLS].values - mu) / sd).astype("float32")
        for i in range(0, len(a) - LOOKBACK - HORIZON + 1, STRIDE):
            X.append(a[i:i + LOOKBACK])
            Y.append(a[i + LOOKBACK:i + LOOKBACK + HORIZON, -NT:])
    return np.stack(X), np.stack(Y)

data = {k: windows(v) for k, v in split.items()}
GROUPS = {"nothing": [], "waves": ["Wave1Elev"], "wind": ["Wind1VelX"],
          "motions": ["PtfmSurge", "PtfmHeave", "PtfmPitch"], "past_loads": TARGETS}
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = Path("removal.csv")
done = {tuple(r[:3]): [float(v) for v in r[3:]] for r in csv.reader(LOG.open())} if LOG.exists() else {}

def save(key, predict, X):
    row = []
    for part in ("test", "severe"):
        err = (predict(X[part]) - data[part][1]) * sd[-NT:]
        row += list(np.sqrt((err ** 2).mean((0, 1))))
    done[key] = row
    with LOG.open("a", newline="") as f:
        csv.writer(f).writerow(list(key) + row)
    print("done", *key, flush=True)

def transformer(X, s):
    torch.manual_seed(s)
    model = PatchTransformer().to(dev)
    opt = torch.optim.Adam(model.parameters(), LR)
    def predict(x):
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(x[i:i + 512]).to(dev)).cpu().numpy()
                                   for i in range(0, len(x), 512)])
    Xtr, Ytr = X["train"], data["train"][1]
    best, wait, state = np.inf, 0, None
    for epoch in range(150):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(128):
            i = idx.numpy()
            opt.zero_grad()
            out = model(torch.from_numpy(Xtr[i]).to(dev))
            nn.functional.mse_loss(out, torch.from_numpy(Ytr[i]).to(dev)).backward()
            opt.step()
        val = ((predict(X["val"]) - data["val"][1]) ** 2).mean()
        print(f"  epoch {epoch} val_mse {val:.4f}", flush=True)
        if val < best:
            best, wait = val, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait == 10:
                break
    model.load_state_dict(state)
    return predict

for group, names in GROUPS.items():
    X = {}
    for part, (x, _) in data.items():
        x = x.copy()
        x[..., [COLS.index(c) for c in names]] = 0
        X[part] = x
    if ("ridge", group, "0") not in done:
        feats = lambda a: np.hstack([a[:, ::5].reshape(len(a), -1), a[:, -1]])
        Y, Yv = data["train"][1], data["val"][1]
        ridge = min((Ridge(alpha=a).fit(feats(X["train"]), Y.reshape(len(Y), -1)) for a in (0.01, 0.1, 1, 10, 100)),
                    key=lambda m: ((m.predict(feats(X["val"])) - Yv.reshape(len(Yv), -1)) ** 2).mean())
        save(("ridge", group, "0"), lambda a: ridge.predict(feats(a)).reshape(-1, HORIZON, NT), X)
    for s in (0, 1, 2):
        if ("transformer", group, str(s)) not in done:
            print("training transformer without", group, "seed", s, flush=True)
            save(("transformer", group, str(s)), transformer(X, s), X)

lines = [f"{'model':12s}{'removed':12s}{'normal_tower':>14s}{'normal_moor':>13s}{'severe_tower':>14s}{'severe_moor':>13s}"]
for model in ("ridge", "transformer"):
    for group in GROUPS:
        v = np.mean([r for k, r in done.items() if k[:2] == (model, group)], axis=0)
        lines.append(f"{model:12s}{group:12s}{v[0]:14.0f}{v[1]:13.0f}{v[2]:14.0f}{v[3]:13.0f}")
print("\nRESULT (RMSE)\n" + "\n".join(lines))
Path("removal_results.txt").write_text("\n".join(lines))
