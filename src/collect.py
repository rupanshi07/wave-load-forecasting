"""Convert OpenFAST text .out files to data/<run>.csv.
Usage: python src/collect.py <path to r-test/glue-codes/openfast>
"""
import sys
from pathlib import Path
import pandas as pd
from config import INPUTS, TARGETS, TRANSIENT

def read_out(path):
    lines = path.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.split()[:1] == ["Time"])
    cols = lines[start].split()
    rows = [l.split() for l in lines[start + 2:] if l.strip()]
    return pd.DataFrame(rows, columns=cols).astype(float)

for case in sorted(Path(sys.argv[1]).glob("tsa_*")):
    for out in case.glob("5MW_OC4Semi_WSt_WavesWN.out"):
        df = read_out(out)
        # output names differ in capitals (FairTen1 vs FAIRTEN1)
        wanted = {c.lower(): c for c in INPUTS + TARGETS}
        df = df.rename(columns=lambda c: wanted.get(c.lower(), c))
        missing = [c for c in INPUTS + TARGETS if c not in df]
        if missing:
            if "Time" in df and len(df.columns) > 5:
                print(f"{out.name}: missing {missing}\n  available: {list(df.columns)}")
            continue
        df = df[df.Time >= TRANSIENT][["Time"] + INPUTS + TARGETS]
        df.to_csv(f"data/{case.name}.csv", index=False)
        print("saved", case.name, len(df))
