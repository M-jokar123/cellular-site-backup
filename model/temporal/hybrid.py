from common import *

p = np.load("profiles.npz")
e = pd.read_csv("outages_historical_test.csv")
z = pd.read_csv("nominal_minimum.csv")
rows = []
ids = pd.factorize(e.day)[0]
n = ids.max() + 1
wgt = np.random.default_rng(921700).multinomial(n, np.ones(n) / n, size=2000)
denom = wgt @ np.bincount(ids)
for c, ctx in enumerate(CONTEXTS):
    w = make_bank(cfg, ctx, e, np.zeros((1, 1)), 0, 921500 + c, historical=True)
    assert len(w["times"]) == 3185
    day = np.random.default_rng(921600 + c).integers(24, 32, len(w["times"]))
    for s in p.files:
        v = [w["times"], p[s][day], w["books"], w["meta"]]
        for row in z[(z.site == s) & (z.context == ctx)].itertuples():
            r = sim(v, row.B, row.policy)
            assert r[:, 7].max() < 1e-8
            event_mean = r[:, 0].reshape(5, -1).mean(0)
            lo, hi = np.quantile(
                (wgt @ np.bincount(ids, weights=event_mean)) / denom, [0.025, 0.975]
            )
            rows.append(
                [
                    s,
                    ctx,
                    row.policy,
                    row.B,
                    row.risk,
                    r[:, 0].mean(),
                    r[:, 2].mean(),
                    r[:, 7].max(),
                    lo,
                    hi,
                ]
            )
    print(ctx, flush=True)
d = pd.DataFrame(
    rows,
    columns=[
        "site",
        "context",
        "policy",
        "B",
        "design",
        "later",
        "calls",
        "residual",
        "lo",
        "hi",
    ],
)
assert len(d) == 84
d.to_csv("hybrid_replay.csv", index=False)
print(d.groupby("policy").agg({"later": ["min", "mean", "max"], "calls": "mean"}))
print(d[d.later > 0.05])
print((d.hi > 0.05).sum(), d.hi.max(), n)
