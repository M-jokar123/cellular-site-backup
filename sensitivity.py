"""Alternative duration laws for the six-site stress experiment (Appendix B)."""

from pathlib import Path
import numpy as np
import pandas as pd


def compare(folder):
    ev = pd.read_csv(folder / "duration_candidates.csv")
    stat = pd.read_csv(folder / "stationary_shapes.csv")
    assert len(ev) == 928 and len(stat.site.unique()) == 6
    crf = 0.05 / (1 - 1.05**-10)
    rows = []
    for site, s in stat.groupby("site"):
        for context, d in ev[ev.site == site].groupby("context"):
            h = d.merge(
                s, on=["site", "B"], suffixes=("", "_stat"), validate="many_to_one"
            )
            for law in ["uniform", "lognormal", "weibull"]:
                B = s.loc[0.9 * s.emp + 0.1 * s[law] <= 0.05 + 1e-12, "B"].min()
                u0 = np.minimum(h.shortU, h.emp_stat)
                u24 = np.minimum(
                    h[law] + np.sqrt(np.log(30000 / 0.025) / 8000), h[law + "_stat"]
                )
                bound = h.loc[0.9 * u0 + 0.1 * u24 <= 0.05 + 1e-12, "costU"].min()
                rows.append([site, context, law, B, 300 * B * crf, bound])
    result = pd.DataFrame(
        rows,
        columns=[
            "site",
            "context",
            "law",
            "stationary_kWh",
            "stationary_capital",
            "EV_upper",
        ],
    )
    assert len(result) == 72 and (result.EV_upper < result.stationary_capital).all()
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    target = root / "generated"
    target.mkdir(exist_ok=True)
    table = compare(root / "outputs")
    table.to_csv(target / "duration_sensitivity.csv", index=False)
    print(
        "Duration sensitivity verified for 24 pairs and three alternative distributions."
    )
