"""Reconstruct the multisite inputs from authorized Italian files and the aligned Slovak counter cache."""

from pathlib import Path
import numpy as np
import pandas as pd
import argparse


def italy(frame):
    day = pd.to_datetime(frame.Data).dt.normalize()
    p = (
        frame.groupby([day, "Ora"])["Energy Consumption"]
        .sum(min_count=1)
        .unstack()
        .to_numpy()
        + 0.45
    )
    if p.shape != (32, 24) or not np.isfinite(p).all():
        raise ValueError("Expected 32 complete hourly days.")
    return np.stack(
        [np.interp(np.arange(96) / 4, np.arange(24), row, period=24) for row in p]
    )


def slovakia(x, ids):
    if len(x) != 6 or any(
        a.shape[:3] != (len(ids), 3, 7968) or a.shape[-1] < 2 for a in x
    ):
        raise ValueError("Expected six aligned site by sector by quarter-hour arrays.")
    valid = np.logical_and.reduce(
        [(np.isfinite(i[..., :2]) & (i[..., :2] > 0)).all((1, 3)) for i in x]
    )
    radio = sum(x[i][..., 0].sum(1) for i in (0, 1, 2)) * 0.004
    baseband = sum(x[i][:, 0, :, 1] for i in (0, 2, 5)) * 0.004
    for i in np.flatnonzero(valid.mean(1) >= 0.90):
        complete = valid[i, 1:-95].reshape(-1, 96).all(1)
        if complete.any():
            for case, p in [("SK", radio + baseband), ("SK_RU045", radio + 0.45)]:
                yield (
                    f"{case}_SK{ids[i]}",
                    p[i, 1:-95].reshape(-1, 96)[complete].astype(float),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    src = args.source
    dest = args.destination.resolve()
    if Path(__file__).resolve().parents[1] in (dest, *dest.parents):
        raise ValueError("Use a destination outside the repository.")
    profiles = {}
    for i in [1, 3, 4, 6, 7, 8, 9]:
        f = src / f"Sito{i}.csv"
        df = pd.read_csv(f) if f.exists() else pd.read_excel(f.with_suffix(".xlsx"))
        profiles[f.stem] = italy(df)
    arrays = {f"IT_{name}": p[:24] for name, p in profiles.items()}
    cache = src / "cache"
    x = [np.load(cache / f"band{i}.npy", mmap_mode="r") for i in range(6)]
    arrays.update(slovakia(x, np.load(cache / "lut.npy")))
    target = pd.read_csv(Path(__file__).parent / "transfer/site_results.csv").set_index(
        "site"
    )
    main_arrays = {k.split("_")[1]: a for k, a in arrays.items() if "RU045" not in k}
    if set(main_arrays) != set(target.index):
        raise ValueError("Different site set")
    for key, p in main_arrays.items():
        np.testing.assert_allclose(
            p.mean(), target.loc[key, "mean_kW"], atol=5.1e-7, rtol=0
        )
    events = pd.read_csv(src / "outages_design.csv")[["start_hour", "duration_h"]]
    if len(events) != 2413:
        raise ValueError("Different incident sample")
    dest.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(dest / "profiles.npz", **profiles)
    np.savez_compressed(dest / "demand.npz", **arrays)
    events.to_csv(dest / "events.csv", index=False)


if __name__ == "__main__":
    main()
