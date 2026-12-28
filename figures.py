"""Rebuild Figures 5–7 in a temporary working directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os, shutil, sys, subprocess

root = Path(__file__).resolve().parent
target = root / "generated"
target.mkdir(exist_ok=True)
with TemporaryDirectory() as temp:
    for study, scripts, charts in [
        ("transfer", ["checks", "figures"], {5: "01_capacity", 6: "03_consent"}),
        ("nominal", ["visuals"], {7: "F2_threshold"}),
    ]:
        wd = Path(temp) / study
        for source in (root / "model" / study).rglob("*"):
            if source.suffix not in (".csv", ".py"):
                continue
            dst = wd / source.relative_to(root / "model" / study)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dst)
        for script in scripts:
            subprocess.run(
                [sys.executable, script + ".py"],
                cwd=wd,
                env={**os.environ, "MPLBACKEND": "Agg"},
                check=True,
            )
        for number, chart in charts.items():
            for ext in ["pdf", "png"]:
                shutil.copyfile(
                    wd / "plots" / f"{chart}.{ext}", target / f"Figure_{number}.{ext}"
                )
print("Figures 5–7 saved in", target)
