"""Create, run and collect 8 new test runs (wave seeds 5 and 6) into final_data/.
Usage: python -u src/make_final.py       Safe to re-run: finished runs are skipped."""
import shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from config import INPUTS, TARGETS, TRANSIENT
from make_cases import set_key, BASE, SEA_STATES

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "openfast" / "openfast_x64.exe"
CASES = ROOT / "openfast" / "r-test-4.2.1" / "glue-codes" / "openfast"
OUT = ROOT / "final_data"

def read_out(path):
    lines = path.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.split()[:1] == ["Time"])
    rows = [l.split() for l in lines[start + 2:] if l.strip()]
    return pd.DataFrame(rows, columns=lines[start].split()).astype(float)

def finished(case):
    try:
        return read_out(case / f"{BASE}.out").Time.iloc[-1] >= 2399
    except (OSError, StopIteration, ValueError, IndexError):
        return False

def run(job):
    hs, seed = job
    case = CASES / f"final_hs{hs}_s{seed}"
    if not finished(case):
        # copy the inputs of the matching training case, then change only the wave seed
        shutil.copytree(CASES / f"tsa_hs{hs}_s1", case, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.out", "*.outb", "log.txt", "*.chkp"))
        set_key(case, "WaveSeed(1)", 1000 * hs + seed)
        print("start", case.name, flush=True)
        with open(case / "log.txt", "w") as log:
            subprocess.run([str(EXE), f"{BASE}.fst"], cwd=case, stdout=log, stderr=subprocess.STDOUT)
    if not finished(case):
        print("FAILED (see log.txt)", case.name, flush=True)
        return
    df = read_out(case / f"{BASE}.out")
    wanted = {c.lower(): c for c in INPUTS + TARGETS}
    df = df.rename(columns=lambda c: wanted.get(c.lower(), c))
    df[df.Time >= TRANSIENT][["Time"] + INPUTS + TARGETS].to_csv(OUT / f"{case.name}.csv", index=False)
    print("saved", case.name, flush=True)

OUT.mkdir(exist_ok=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, [(hs, s) for hs, _, _ in SEA_STATES for s in (5, 6)]))
