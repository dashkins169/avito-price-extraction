"""Reproduce the fixed V20 solution from the original CSVs."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "v4": ("train_rubert.py", "--version", "4"),
    "v6": ("train_rubert.py", "--version", "6"),
    "qwen1": ("train_qwen.py", "--epoch", "1"),
    "qwen2": ("train_qwen.py", "--epoch", "2"),
    "span": ("train_span_ensemble.py",),
    "finalize": ("finalize.py",),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "check", *STAGES], default="all")
    args = parser.parse_args()
    os.chdir(ROOT)
    for name in ("train", "val", "test"):
        if not (ROOT / "data" / f"{name}.csv").is_file():
            raise FileNotFoundError(f"Place the original {name}.csv in data/")
    if args.stage == "check":
        subprocess.run([sys.executable, "-u", str(ROOT / "src/check_data.py")], check=True)
        return
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"\n=== {stage} ===", flush=True)
        env = os.environ.copy()
        if stage == "finalize":
            env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-u", str(ROOT / "src" / STAGES[stage][0]), *STAGES[stage][1:]],
                       cwd=ROOT, env=env, check=True)
    if "finalize" in stages:
        print("Result:", ROOT / "outputs" / "v20" / "answer.csv")

if __name__ == "__main__":
    main()
