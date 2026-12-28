"""Recompute the reported comparisons from site-level aggregates."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from verify import selected, R

root = Path(__file__).resolve().parent
ref = root / "outputs/reference"
out = root / "generated"
out.mkdir(exist_ok=True)


def table(name):
    return pd.read_csv(ref / (name + ".csv"))


def group(pattern):
    return pd.concat(
        [pd.read_csv(x) for x in sorted((root / "model/transfer").glob(pattern))],
        ignore_index=True,
    )


def near(actual, expected, tol=0.005001):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)


def reference():
    f = table("exact_one_call_benchmark")
    j = f.loc[(f.capacity_kwh - 4.25).abs().idxmin()]
    near(
        [
            f.loc[f.no_call_risk <= 0.05, "capacity_kwh"].min(),
            f.loc[f.one_call_min_risk <= 0.05, "capacity_kwh"].min(),
        ],
        [5.25, 4.2],
    )
    near(
        100
        * np.array(
            [
                j.deterministic_calls,
                j.early_calls_battery_sufficient,
                j.randomized_calls,
            ]
        ),
        [31.5, 22.59, 29.13],
    )
    for r in table("Randomized_Request_Budget").itertuples(index=False, name=None):
        budget, kind, B = r
        col = {
            "Deterministic": "deterministic_calls",
            "Randomized": "randomized_calls",
        }[kind]
        near(f.loc[f[col] <= budget + 1e-10, "capacity_kwh"].min(), B, 1e-8)
    q = table("qualification_all_candidates")
    s = table("Table02_Technical_Substitution")
    for r in s.itertuples():
        eligible = q[
            (q.context == r.context)
            & (q.arch == r.arch)
            & (q.n_ev == r.n_ev)
            & (q.risk_upper <= 0.05)
        ]
        near(eligible.capacity_kwh.min(), r.capacity_kwh)
    b = (
        table("Stationary_Exact_Grid")
        .query("q_bar==0 and risk_feasible_exact")
        .sort_values("capacity_kwh")
        .iloc[0]
    )
    near([b.capacity_kwh, b.fixed_cost + 12 * b.episode_cost_exact], [5.5, 218.34])
    direct = table("Risk_Matched_Policies")
    for i, expected in [(1, [158, 252, 0.68, 1.03]), (5, [27, 57, 2.27, 3.98])]:
        z = direct.query("method_id==@i")
        near(np.round(100 * z.requests_mean.agg(["min", "max"])), expected[:2])
        near(100 * z.failure.agg(["min", "max"]), expected[2:])
    p = table("Planning_Decisions").query("q_bar==.1 and outages_per_year==12")
    near(
        [p.stationary_B.min(), p.capacity_kwh.min(), p.capacity_kwh.max()], [56, 20, 32]
    )
    near(100 * p.tail_risk_estimate.agg(["min", "max"]), [31.61, 39.76])
    z = table("Window_Bound_Risks")
    near(
        np.where(
            z.lp_deficit_count == 0,
            0.0,
            beta.ppf(
                z.one_sided_delta, z.lp_deficit_count, z.n - z.lp_deficit_count + 1
            ),
        ),
        z.necessary_risk_lower,
        1e-9,
    )
    w = z.query("context=='commercial' and capacity_kwh==40").iloc[0]
    near([100 * w.prefix_point_same_worlds, 100 * w.necessary_risk_lower], [2.68, 6.02])
    print(
        "Figures 2–4: request frontier, Sito9 qualification and 24-hour costs verified"
    )


def transfer():
    d = group("fixed?.csv")
    assert len(d) == 276 and (d[d.site.str.startswith("SK")].upper <= 0.05).sum() == 0
    assert (
        d[d.site.str.startswith("Sito") & (d.site != "Sito9")].upper <= 0.05
    ).sum() == 14
    scaled = pd.read_csv(root / "outputs/scaled_assessment.csv")
    near(scaled.U, beta.ppf(1 - 0.025 / 30000, scaled.k + 1, scaled.n - scaled.k), 1e-9)
    assert len(scaled) == 276 and (scaled.U <= 0.05).sum() == 254
    eligible = pd.read_csv(root / "outputs/dense.csv").query("U<=0.05")
    sub = eligible.sort_values(["B", "costU"]).drop_duplicates(
        ["site", "context", "policy"]
    )
    assert len(sub) == 96
    near(sub.groupby("policy").costU.mean().loc[[11, 16]], [500.2, 500.6], 0.05)
    q = (
        pd.concat([group(p) for p in ["result??.csv", "extra??.csv", "fixed?.csv"]])
        .query("tail==0 and upper<=0.05")
        .loc[lambda t: t.label.isin(["train", "next", "previous"])]
        .merge(group("stationary.csv"), on=["site", "tail"], validate="many_to_one")
    )
    premium = (
        np.maximum(
            q.fixed,
            q.cost
            - 12
            * (55 + 9.4 * (3.42 * 0.5 + 5) + 0.25 * 0.9 * q.B / 0.95)
            * np.sqrt(np.log(6000 / 0.05) / 40000),
        )
        - q.cost0
    )
    assert len(premium) == 1856 and premium.min() >= 40.65
    t = pd.read_csv(root / "outputs/nominal_minimum.csv")
    a = t.groupby("policy")[["cost", "risk", "EID"]].mean()
    near(a.loc[1, "cost"] - a.loc[11, "cost"], 57.44)
    near(100 * a.risk, [3.48, 3.17, 3.76])
    assert (
        t.loc[t.groupby(["site", "context"]).costU.idxmin()].policy == 11
    ).sum() == 268
    c = group("stress?.csv").groupby("scenario")
    for key, expected in [
        ("ind50", [3.76, 37.53, 275]),
        ("shared50", [4.40, 44.00, 198]),
    ]:
        g = c.get_group(key)
        near(
            [100 * g.risk.median(), 100 * g.risk24.median(), (g.U <= 0.05).sum()],
            expected,
        )
    for k in ["ind30", "shared30"]:
        assert c.get_group(k).risk.median() > 0.06
    cliff = (
        pd.read_csv(root / "model/nominal/threshold.csv")
        .query("site=='Sito9' and epsilon==.05")
        .set_index("q")
    )
    near(cliff.loc[[0.05, 0.051], "B"], [20, 56])
    print(
        f"Figures 5–7: transfer, shared consent and threshold verified. Minimum cost premium EUR {premium.min():.4f}"
    )


def daylong():
    rows = []
    for cap, expected in [
        (1, [276, 23.24, 276, 23]),
        (0.2, [276, 10.10, 276, 9.65]),
        (0.1, [205, 1.40, 177, 0.85]),
        (0.05, [65, -1.92, 54, -2.65]),
    ]:
        df = pd.DataFrame(
            [
                dict(
                    site=s,
                    context=c,
                    arch=r["arch"],
                    risk=float(r["long"]),
                    hours=float(r["longEID"]),
                    **{
                        k: 100 * (1 - float(r["costU"]) / float(R[s, limit][k]))
                        for k in ("Cstat", "Ccont")
                    },
                )
                for (s, c, limit), r in selected.items()
                if limit == cap
            ]
        )
        values = [
            (df.Cstat > 0).sum(),
            df.Cstat.median(),
            (df.Ccont > 0).sum(),
            df.Ccont.median(),
        ]
        near(values, expected)
        rows.append([cap, *values])
        if cap == 1:
            near([100 * df.risk.median(), df.hours.median()], [41.18, 1.39])
        if cap == 0.05:
            near(df.hours.median() * 60, 0.94)
            pos = df[df.Cstat > 0]
            assert pos.site.str.startswith("SK").all()
            assert pos.context.value_counts().to_dict() == {
                "residential": 54,
                "mixed": 10,
                "workplace": 1,
            }
    pd.DataFrame(
        rows,
        columns=[
            "conditional_limit",
            "grid_wins",
            "grid_median_pct",
            "continuous_wins",
            "continuous_median_pct",
        ],
    ).to_csv(out / "table_3.csv", index=False, float_format="%.2f")
    print("Table 3: all counts and margins verified")


def appendix():
    z = table("Exact_Reference_Summary")
    near(z.catalogue_excess_percent.agg(["min", "max"]), [0.09, 29.98])
    for field, cost in [
        ("catalogue_annual_eur", 355.0),
        ("deterministic_annual_eur", 354.95),
    ]:
        near([z.loc[z[field].idxmin(), "capacity_kwh"], z[field].min()], [4.5, cost])
    d = pd.read_csv(root / "model/temporal/hybrid_replay.csv")
    assert len(d) == 84 and (d.hi > 0.05).sum() == 14
    near(
        [100 * d.later.min(), 100 * d.later.max(), 100 * d.hi.max()], [1.07, 4.84, 5.93]
    )
    print("Appendix B: exact two-EV comparison and temporal replay verified")


if __name__ == "__main__":
    reference()
    transfer()
    daylong()
    appendix()
