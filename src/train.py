"""Baselines and models with run-wise splits.
Usage: python src/train.py [lstm|tsmixer] [training seed] [mse|spec|wave|both]
Without the last argument, training is as before (shuffled batches, MSE)."""
import json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import Ridge
from config import *

MODEL = sys.argv[1] if len(sys.argv) > 1 else "lstm"
RUN_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
torch.manual_seed(RUN_SEED)
LOSS = sys.argv[3] if len(sys.argv) > 3 else None
SEG = 256            # consecutive windows, 1 s apart, used for the spectra
TUNE = "TUNE" in os.environ        # tuning: validation only, test data is never scored
if TUNE:
    CFG = json.loads(os.environ["TUNE"])
else:
    best_file = Path("best_config.json")
    CFG = json.loads(best_file.read_text()).get(MODEL, {}) if best_file.exists() else {}
LR, HIDDEN, BLOCKS = CFG.get("lr", 1e-3), CFG.get("hidden", 64), CFG.get("blocks", 2)
if not TUNE:
    print(MODEL, "settings:", LR, HIDDEN, BLOCKS)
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
    if TUNE:
        return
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
feats = lambda X: np.hstack([flat(X), X[:, -1]])
Xv, Yv = data["val"]
ridge = min((Ridge(alpha=a).fit(feats(Xtr), Ytr.reshape(len(Ytr), -1)) for a in (0.01, 0.1, 1, 10, 100)),
            key=lambda m: ((m.predict(feats(Xv)) - Yv.reshape(len(Yv), -1)) ** 2).mean())
print("ridge alpha chosen on validation:", ridge.alpha)
report("ridge", lambda X: ridge.predict(feats(X)).reshape(-1, HORIZON, NT))

class LSTM(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.rnn = nn.LSTM(len(COLS), hidden, 2, batch_first=True)
        self.head = nn.Linear(hidden, HORIZON * NT)
    def forward(self, x):
        out = self.head(self.rnn(x)[0][:, -1]).view(-1, HORIZON, NT)
        return out + x[:, -1:, -NT:]     # predict the change from the last value

class MixerBlock(nn.Module):
    def __init__(self, hidden=HIDDEN, drop=0.1):
        super().__init__()
        n = len(COLS)
        self.n1, self.n2 = nn.LayerNorm(n), nn.LayerNorm(n)
        self.time = nn.Sequential(nn.Linear(LOOKBACK, LOOKBACK), nn.ReLU(), nn.Dropout(drop))
        self.feat = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(hidden, n), nn.Dropout(drop))
    def forward(self, x):
        x = x + self.time(self.n1(x).transpose(1, 2)).transpose(1, 2)   # mix across time
        return x + self.feat(self.n2(x))                                # mix across variables

class TSMixer(nn.Module):
    def __init__(self, blocks=BLOCKS):
        super().__init__()
        self.blocks = nn.Sequential(*[MixerBlock() for _ in range(blocks)])
        self.time_out = nn.Linear(LOOKBACK, HORIZON)
        self.feat_out = nn.Linear(len(COLS), NT)
    def forward(self, x):
        h = self.time_out(self.blocks(x).transpose(1, 2)).transpose(1, 2)
        return self.feat_out(h) + x[:, -1:, -NT:]

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = {"lstm": LSTM, "tsmixer": TSMixer}[MODEL]().to(dev)
opt = torch.optim.Adam(model.parameters(), LR)

def predict(X):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + 512]).to(dev)).cpu().numpy()
                               for i in range(0, len(X), 512)])

def future_wave(names):          # wave elevation at the predicted times, training loss only
    W = []
    for n in names:
        a = ((runs[n][COLS].values - mu) / sd).astype("float32")[:, 0]
        for i in range(0, len(a) - LOOKBACK - HORIZON + 1, STRIDE):
            W.append(a[i + LOOKBACK:i + LOOKBACK + HORIZON])
    return np.stack(W)

def penalties(pred, true, wave):
    # dim 0 is time (1 s steps); each lead time and target is its own long series
    P, T = torch.fft.rfft(pred, dim=0, norm="ortho"), torch.fft.rfft(true, dim=0, norm="ortho")
    W = torch.fft.rfft(wave, dim=0, norm="ortho").unsqueeze(-1)
    spec = ((P.abs() - T.abs()) ** 2).mean()
    cross = ((W.conj() * (P - T)).abs() ** 2).mean() / (W.abs() ** 2).mean()
    return spec, cross

def batches():
    if LOSS is None:
        for idx in torch.randperm(len(Xtr)).split(128):
            yield idx.numpy()
    else:                                # unbroken segments that never cross two runs
        per = len(Xtr) // len(split["train"])
        for _ in range(len(Xtr) // SEG):
            r = int(torch.randint(len(split["train"]), ()))
            start = r * per + int(torch.randint(per - SEG + 1, ()))
            yield np.arange(start, start + SEG)

Wtr = future_wave(split["train"]) if LOSS else None
best, wait = np.inf, 0
for epoch in range(150):
    model.train()
    for idx in batches():
        x, y = torch.from_numpy(Xtr[idx]).to(dev), torch.from_numpy(Ytr[idx]).to(dev)
        opt.zero_grad()
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)
        if LOSS not in (None, "mse"):
            spec, cross = penalties(pred, y, torch.from_numpy(Wtr[idx]).to(dev))
            if LOSS in ("spec", "both"):
                loss = loss + spec
            if LOSS in ("wave", "both"):
                loss = loss + cross
        loss.backward()
        opt.step()
    val = ((predict(data["val"][0]) - data["val"][1]) ** 2).mean()
    print(f"epoch {epoch} val_mse {val:.4f}")
    if val < best:
        best, wait = val, 0
        torch.save(model.state_dict(), f"{MODEL}_{RUN_SEED}{'_tune' if TUNE else ''}_{LOSS}.pt")
    else:
        wait += 1
        if wait == 10:
            break
print("BEST_VAL", best)
model.load_state_dict(torch.load(f"{MODEL}_{RUN_SEED}{'_tune' if TUNE else ''}_{LOSS}.pt"))
report(MODEL, predict)

for part in ("test", "severe"):      # amplitude-spectrum error on long stitched series
    X, Y = data[part]
    pred = predict(X)
    n = len(X) // len(split[part])
    err = np.mean([np.abs(np.abs(np.fft.rfft(pred[k:k + n], axis=0, norm="ortho"))
                          - np.abs(np.fft.rfft(Y[k:k + n], axis=0, norm="ortho"))) ** 2
                   for k in range(0, len(X), n)], axis=(0, 1, 2))
    for j, t in enumerate(TARGETS):
        print(f"{MODEL:12s} {part:6s} {t:9s} spectral_error {err[j]:.5f}")
