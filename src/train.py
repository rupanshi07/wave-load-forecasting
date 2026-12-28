"""Persistence, ridge and LSTM baselines with run-wise splits."""
import re
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import Ridge
from config import *

torch.manual_seed(0)
COLS = INPUTS + TARGETS          # past loads are inputs too
NT = len(TARGETS)

runs = {p.stem: pd.read_csv(p) for p in sorted(Path("data").glob("*.csv"))}
hs = {n: float(re.search(r"hs([\d.]+)_", n)[1]) for n in runs}
seed = {n: int(n.rsplit("_s", 1)[1]) for n in runs}
normal = [n for n in runs if hs[n] < SEVERE_HS]
split = {"train": [n for n in normal if seed[n] <= 2],
         "val": [n for n in normal if seed[n] == 3],
         "test": [n for n in normal if seed[n] == 4],
         "severe": [n for n in runs if hs[n] >= SEVERE_HS]}
assert all(split.values()), f"Empty split: {split}"

stack = np.concatenate([runs[n][COLS].values for n in split["train"]])
mu, sd = stack.mean(0), stack.std(0) + 1e-8

def windows(names):
    X, Y = [], []
    for n in names:                      # windows never cross two runs
        a = ((runs[n][COLS].values - mu) / sd).astype("float32")
        for i in range(0, len(a) - LOOKBACK - HORIZON + 1, STRIDE):
            X.append(a[i:i + LOOKBACK])
            Y.append(a[i + LOOKBACK:i + LOOKBACK + HORIZON, -NT:])
    return np.stack(X), np.stack(Y)

data = {k: windows(v) for k, v in split.items()}

def report(name, predict):
    for part in ("test", "severe"):
        X, Y = data[part]
        err = predict(X) - Y
        peak = np.abs(Y) >= np.quantile(np.abs(Y), 0.95, axis=(0, 1))
        for j, t in enumerate(TARGETS):
            e = err[..., j] * sd[-NT + j]
            print(f"{name:12s} {part:6s} {t:9s} RMSE {np.sqrt((e**2).mean()):10.2f}"
                  f"  MAE {np.abs(e).mean():10.2f}  peakMAE {np.abs(e)[peak[..., j]].mean():10.2f}")

report("persistence", lambda X: np.repeat(X[:, -1:, -NT:], HORIZON, axis=1))

flat = lambda X: X[:, ::5].reshape(len(X), -1)
Xtr, Ytr = data["train"]
ridge = Ridge(alpha=1.0).fit(np.hstack([flat(Xtr), Xtr[:, -1]]), Ytr.reshape(len(Ytr), -1))
report("ridge", lambda X: ridge.predict(np.hstack([flat(X), X[:, -1]])).reshape(-1, HORIZON, NT))

class LSTM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.rnn = nn.LSTM(len(COLS), hidden, 2, batch_first=True)
        self.head = nn.Linear(hidden, HORIZON * NT)
    def forward(self, x):
        out = self.head(self.rnn(x)[0][:, -1]).view(-1, HORIZON, NT)
        return out + x[:, -1:, -NT:]     # predict the change from the last value

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTM().to(dev)
opt = torch.optim.Adam(model.parameters(), 1e-3)

def predict(X):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + 512]).to(dev)).cpu().numpy()
                               for i in range(0, len(X), 512)])

best, wait = np.inf, 0
for epoch in range(50):
    model.train()
    for idx in torch.randperm(len(Xtr)).split(128):
        x, y = torch.from_numpy(Xtr[idx.numpy()]).to(dev), torch.from_numpy(Ytr[idx.numpy()]).to(dev)
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    val = ((predict(data["val"][0]) - data["val"][1]) ** 2).mean()
    print(f"epoch {epoch} val_mse {val:.4f}")
    if val < best:
        best, wait = val, 0
        torch.save(model.state_dict(), "lstm.pt")
    else:
        wait += 1
        if wait == 6:
            break
model.load_state_dict(torch.load("lstm.pt"))
report("lstm", predict)
