import pandas as pd, numpy as np, glob


def load(k):
    return pd.read_csv("tables/" + k + ".csv")


def read(k):
    return pd.concat(
        [pd.read_csv(x) for x in glob.glob(k + "?.csv")], ignore_index=True
    )


d = load("nominal_minimum")
assert len(d) == 828
assert (
    d[d.policy == 1].B.values == d.groupby(["site", "context"]).B.min().values
).all()
assert len(load("dense_minimum")) == 96
fine = read("fine")
v = read("long")
stress = read("stress")
assert len(stress) == 664 and len(v) == 928 and len(glob.glob("fine?.csv")) == 4
assert (
    not pd.concat([v, fine])
    .duplicated(["site", "context", "arch", "B", "policy"])
    .any()
)
print("Refinement count", len(fine))
for f in [fine, v, stress, d, load("dense_minimum")]:
    assert f.residual.max() < 1e-6 and np.all(f.costU >= f.cost - 1e-9)
    assert np.all(f.EENS >= 0) and np.all(f.EID >= 0)
    assert np.allclose(
        f.cost,
        f.fixed
        + 12 * (f.calls + 10 * f.accept + 0.5 * f.ev + f.commit + 0.25 * f.grid),
    )
print(
    "Maximum balance residual",
    max(
        x.residual.max()
        for x in [fine, v, stress, read("dense"), read("nom"), read("fill")]
    ),
)
h = load("matched_tail")
assert len(h) == 288 and np.all(h.longU <= h.limit) and np.all(h.U <= 0.05)
print("Nominal mean-load rule")
a = pd.read_csv("site_results.csv").query("case!='SK_RU045'").copy()
g = np.r_[np.arange(0.5, 6.1, 0.5), 7, 8, 10, 12, 16]
a["scaled"] = g[
    np.searchsorted(
        g, 5.5 * a.mean_kW / a.loc[a.site == "Sito9", "mean_kW"].iloc[0] - 1e-8
    )
]
print((a.scaled == a.grid_kWh).sum(), (a.scaled >= a.grid_kWh).sum())
print("threshold at 5%")
print(
    pd.read_csv("threshold.csv")
    .query("epsilon==0.05 and site.str.startswith('SK')", engine="python")
    .groupby("q")
    .B.median()
)
print("PASS")

import pandas as pd

mt = pd.read_csv("tables/matched_tail.csv")
assert (
    len(mt) == 288 and not mt.duplicated(["site", "context", "limit", "search"]).any()
)
print(
    mt.groupby(["search", "limit"]).adv_integer.agg(
        ["size", "median", lambda x: (x > 0).sum()]
    )
)
