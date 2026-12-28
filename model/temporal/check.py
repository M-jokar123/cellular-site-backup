import pandas as pd, numpy as np, glob, os
from pathlib import Path

p = np.load("profiles.npz")
e = pd.read_csv("outages_historical_test.csv")
t = pd.read_csv("events.csv")


def ratio(v, o, B):
    a = o.start_hour.values
    b = a + o.duration_h.values
    C = np.c_[np.zeros(len(v)), np.cumsum(np.tile(v, (1, 2)), 1) / 4]

    def F(x):
        j = np.floor(4 * x).astype(int)
        return C[:, j] + (x - j / 4) * v[:, j % 96]

    return ((F(b) - F(a)) > 0.855 * B + 1e-10).mean()


z = pd.read_csv("nominal_minimum.csv")
rows = []
for s, v in p.items():
    assert np.allclose(v[:24], np.load("demand.npz")["IT_" + s], rtol=0, atol=1e-7)
    g = z[z.site == s]
    B = g.B0.iloc[0]
    assert g.B0.nunique() == 1
    r = [
        ratio(vv, oo, B)
        for vv, oo in [(v[:24], t), (v[24:], t), (v[:24], e), (v[24:], e)]
    ]
    assert abs(r[0] - g.risk0.iloc[0]) < 1e-6
    rows.append([s, B, *r])
a = pd.DataFrame(
    rows, columns=["site", "B", "design", "later_load", "later_outages", "both"]
)
print(a)
a.to_csv("stationary_replay.csv", index=False)
m = pd.read_csv("matched_tail.csv").query("search=='refined'")
assert np.allclose(m.adv_integer, 100 * (1 - m.costU / m.integer_C))
assert (m.U <= 0.05).all() and (m.longU <= m.limit).all()
print(m.groupby("limit").adv_integer.agg(["median", lambda x: (x > 0).sum()]))
