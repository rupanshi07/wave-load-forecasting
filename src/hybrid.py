"""Ridge forecast + small LSTM that learns only ridge's error. Runs 3 training seeds.
Usage: python -u src/hybrid.py"""
import re
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import Ridge
from config import *

COLS, NT = INPUTS + TARGETS, len(TARGETS)
runs = {p.stem: pd.read_csv(p) for p in sorted(Path("data").glob("*.csv"))}
hs = {n: float(re.search(r"hs([\d.]+)_", n)[1]) for n in runs}
seed = {n: int(n.rsplit("_s", 1)[1]) for n in runs}
normal = [n for n in runs if hs[n] < SEVERE_HS]
split = {"train": [n for n in normal if seed[n] <= 2],
         "val": [n for n in normal if seed[n] == 3],
         "test": [n for n in normal if seed[n] == 4],
         "severe": [n for n in runs if hs[n] >= SEVERE_HS]}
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

final = {p.stem: pd.read_csv(p) for p in sorted(Path("final_data").glob("*.csv"))}
if final:                  # new runs, used for scoring only
    runs.update(final)
    split["new_normal"] = [n for n in final if float(re.search(r"hs([\d.]+)_", n)[1]) < SEVERE_HS]
    split["new_severe"] = [n for n in final if n not in split["new_normal"]]
data = {k: windows(v) for k, v in split.items()}
(Xtr, Ytr), (Xv, Yv) = data["train"], data["val"]
feats = lambda X: np.hstack([X[:, ::5].reshape(len(X), -1), X[:, -1]])
ridge = min((Ridge(alpha=a).fit(feats(Xtr), Ytr.reshape(len(Ytr), -1)) for a in (0.01, 0.1, 1, 10, 100)),
            key=lambda m: ((m.predict(feats(Xv)) - Yv.reshape(len(Yv), -1)) ** 2).mean())
base = {k: ridge.predict(feats(X)).reshape(-1, HORIZON, NT).astype("float32")
        for k, (X, Y) in data.items()}
Rtr = Ytr - base["train"]          # what ridge gets wrong
scale = Rtr.std((0, 1)) + 1e-8
Rtr = (Rtr / scale).astype("float32")

class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(len(COLS), 32, batch_first=True)
        self.head = nn.Linear(32, HORIZON * NT)
        nn.init.zeros_(self.head.weight)        # starts as exactly ridge
        nn.init.zeros_(self.head.bias)
    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1]).view(-1, HORIZON, NT)

dev = "cuda" if torch.cuda.is_available() else "cpu"

def predict(model, part):
    X = data[part][0]
    model.eval()
    with torch.no_grad():
        r = np.concatenate([model(torch.from_numpy(X[i:i + 512]).to(dev)).cpu().numpy()
                            for i in range(0, len(X), 512)])
    return base[part] + r * scale

def rmse(pred, part):
    return np.sqrt(((pred - data[part][1]) ** 2).mean((0, 1))) * sd[-NT:]

results = {k: [] for k in data if k not in ("train", "val")}
for s in (0, 1, 2):
    torch.manual_seed(s)
    model = Corrector().to(dev)
    opt = torch.optim.Adam(model.parameters(), 3e-4, weight_decay=1e-4)
    best = ((predict(model, "val") - Yv) ** 2).mean()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"seed {s}: ridge alone val_mse {best:.5f}")
    wait = 0
    for epoch in range(150):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(128):
            i = idx.numpy()
            opt.zero_grad()
            out = model(torch.from_numpy(Xtr[i]).to(dev))
            nn.functional.mse_loss(out, torch.from_numpy(Rtr[i]).to(dev)).backward()
            opt.step()
        val = ((predict(model, "val") - Yv) ** 2).mean()
        print(f"  epoch {epoch} val_mse {val:.5f}")
        if val < best:
            best, wait = val, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait == 10:
                break
    model.load_state_dict(state)
    for part in results:
        results[part].append(rmse(predict(model, part), part))

lines = []
for part, values in results.items():
    values = np.array(values)
    for j, t in enumerate(TARGETS):
        lines.append(f"{part:10s} {t:9s} ridge {rmse(base[part], part)[j]:9.0f}"
                     f"   hybrid {values[:, j].mean():9.0f} +/- {values[:, j].std():.0f}")
print("\nRESULT (RMSE)\n" + "\n".join(lines))
Path("hybrid_results.txt").write_text("\n".join(lines))
