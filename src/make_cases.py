"""Clone the OC4 semi r-test case for several sea states and seeds.
Usage: python src/make_cases.py <path to r-test/glue-codes/openfast> <path to openfast_x64.exe>
"""
import re, shutil, sys
from pathlib import Path

BASE = "5MW_OC4Semi_WSt_WavesWN"
SEA_STATES = [(2, 8, 8), (4, 10, 11.4), (5, 11, 14), (7, 13, 18)]  # Hs m, Tp s, wind m/s
SEEDS = [1, 2, 3, 4]
TMAX = 2400

def set_key(folder, key, value):
    """Change `value  Key  - comment` lines in every input file of the case."""
    pat = re.compile(rf'^(\s*)("[^"]*"|\S+)(\s+{re.escape(key)}\s)', re.M)
    hits = 0
    for f in list(folder.glob("*.dat")) + list(folder.glob("*.fst")):
        text = f.read_text(errors="ignore")
        new, n = pat.subn(lambda m: f"{m[1]}{value}{m[3]}", text)
        if n:
            f.write_text(new)
            hits += n
    if not hits:
        sys.exit(f"Key {key} not found in {folder}. Check your OpenFAST version's input files.")

def main(root, exe):
    root = Path(root).resolve()
    bat = ["@echo off"]
    for hs, tp, wind in SEA_STATES:
        for seed in SEEDS:
            name = f"tsa_hs{hs}_s{seed}"
            d = root / name   # must sit beside 5MW_Baseline (relative paths)
            shutil.copytree(root / BASE, d, dirs_exist_ok=True)
            # the wind file is shared in 5MW_Baseline, so give each case its own copy
            fst = d / (BASE + ".fst")
            text = fst.read_text()
            m = re.search(r'"([^"]*)"(\s+InflowFile\s)', text)
            if m[1].startswith("../"):
                shutil.copy(d / m[1], d / "InflowWind.dat")
                fst.write_text(text.replace(m[0], '"InflowWind.dat"' + m[2]))
            for key, val in {"TMax": TMAX, "DT_Out": 0.2, "OutFileFmt": 1,
                             "WaveMod": 2, "WaveHs": hs, "WaveTp": tp,
                             "WaveTMax": TMAX, "WaveSeed(1)": 1000 * hs + seed,
                             "HWindSpeed": wind}.items():
                set_key(d, key, val)
            bat.append(f'"{Path(exe).resolve()}" "{d / (BASE + ".fst")}"')
    (root / "run_all.bat").write_text("\n".join(bat))
    print(f"Created {len(bat) - 1} cases. Run {root / 'run_all.bat'}")

if __name__ == "__main__":
    main(*sys.argv[1:3])
