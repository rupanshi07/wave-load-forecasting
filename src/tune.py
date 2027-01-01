"""Try settings, scored on validation only. Safe to re-run: finished settings are skipped."""
import csv, itertools, json, os, subprocess, sys
from pathlib import Path

GRID = {"lstm": {"lr": [1e-3, 3e-4], "hidden": [64, 128]},
        "tsmixer": {"lr": [1e-3, 3e-4], "hidden": [64, 128], "blocks": [2, 4]},
        "transformer": {"lr": [1e-3, 3e-4], "hidden": [64, 128]},
        "nhits": {"lr": [1e-3, 3e-4], "hidden": [64, 128]}}
LOG = Path("tuning.csv")

done = {}
if LOG.exists():
    done = {(m, c): float(v) for m, c, v in csv.reader(LOG.open())}
for model, grid in GRID.items():
    for values in itertools.product(*grid.values()):
        cfg = json.dumps(dict(zip(grid, values)))
        if (model, cfg) in done:
            continue
        print("running", model, cfg, flush=True)
        out = subprocess.run([sys.executable, "src/train.py", model, "0"], text=True,
                             capture_output=True, env={**os.environ, "TUNE": cfg})
        lines = [l for l in out.stdout.splitlines() if l.startswith("BEST_VAL")]
        if not lines:
            sys.exit(out.stderr[-2000:])
        done[model, cfg] = float(lines[0].split()[1])
        with LOG.open("a", newline="") as f:
            csv.writer(f).writerow([model, cfg, done[model, cfg]])
        print("  val_mse", done[model, cfg], flush=True)

best = {m: json.loads(min((v, c) for (mm, c), v in done.items() if mm == m)[1]) for m in GRID}
Path("best_config.json").write_text(json.dumps(best, indent=2))
print("Best settings:", best)
