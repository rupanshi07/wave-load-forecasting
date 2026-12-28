"""Run unfinished cases, several at once. Usage: python src/run_cases.py [number at once]"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "openfast"
EXE = ROOT / "openfast_x64.exe"
CASES = ROOT / "r-test-4.2.1" / "glue-codes" / "openfast"
NAME = "5MW_OC4Semi_WSt_WavesWN"

def finished(case):
    try:
        last = (case / f"{NAME}.out").read_text(errors="ignore").split("\n")
        return float([l for l in last if l.strip()][-1].split()[0]) >= 2399
    except (OSError, ValueError, IndexError):
        return False

def run(case):
    if finished(case):
        print("skip (done)", case.name, flush=True)
        return
    print("start", case.name, flush=True)
    with open(case / "log.txt", "w") as log:
        code = subprocess.run([str(EXE), f"{NAME}.fst"], cwd=case,
                              stdout=log, stderr=subprocess.STDOUT).returncode
    ok = code == 0 and finished(case)
    print("OK" if ok else "FAILED (see log.txt)", case.name, flush=True)

with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
    list(pool.map(run, sorted(CASES.glob("tsa_*"))))
