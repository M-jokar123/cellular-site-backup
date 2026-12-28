"""Public workflow. No external data or network requests are required."""

from pathlib import Path
import hashlib, os, subprocess, sys, shutil
import pandas as pd
import argparse

root = Path(__file__).resolve().parent
output = root / "generated"


def run(script, log):
    print("Running", script, flush=True)
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTHONUTF8": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "2",
        "PYTHONOPTIMIZE": "0",
    }
    with (output / log).open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, str(root / script)],
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
        )
    if result.returncode:
        print((output / log).read_text(encoding="utf-8")[-2500:])
        raise RuntimeError(f"{script} failed. See generated/{log}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip numerical simulation and exhaustive two-EV search.",
    )
    args = parser.parse_args()
    output.mkdir(exist_ok=True)
    for row in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = row.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived input differs: {name}")
    for f in [
        "check_workbook",
        "paper_checks",
        "sensitivity",
        "diagram",
        "site_figures",
        "figures",
    ]:
        run(f + ".py", f + ".log")
    if not args.quick:
        run("demo.py", "demo.log")
        run("model/reference/repro/exact_small_reference.py", "exact.log")
        summary = (
            root
            / "model/reference/evidence/final_review/exact/Exact_Reference_Summary.csv"
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(summary),
            pd.read_csv(root / "outputs/reference" / summary.name),
            rtol=1e-8,
            atol=1e-9,
        )
        shutil.copyfile(summary, output / summary.name)
    for n in range(1, 8):
        if not (output / f"Figure_{n}.pdf").read_bytes().startswith(b"%PDF"):
            raise ValueError(n)
    print((output / "paper_checks.log").read_text(encoding="utf-8").strip())
    print("PASS | public checks complete |", output)


if __name__ == "__main__":
    main()
