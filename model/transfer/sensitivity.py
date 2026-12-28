from experiment import *

set_num_threads(min(4, get_num_threads()))
# Paired checks on the independent training-selected hybrid design, not selected on assessment
for c in range(4):
    d = dict(np.load("banks/%d1.npz" % c))
    z = pd.read_csv("result%d1.csv" % c).query('label=="train" and arch=="Hybrid"')
    assert len(z) == 69
    mask = d["tail"]
    tt = d["times"].copy()
    tt[mask, 1] = 24
    rows = []
    for key, p in data.items():
        site = key.split("_")[1]
        r = z[z.site == site].iloc[0]
        y = p[(d["u"] * len(p)).astype(int)]
        for name, kW in [("base", 3.42), ("upgrade", 5.0), ("derate", 2.736)]:
            q = replay(
                tt,
                y,
                d["books"],
                d["meta"],
                float(r.B),
                5,
                3,
                P[r.policy],
                *T,
                phys_vector(cfg, kW / 3.42),
                0.25,
            )
            x = q[:, 0]
            if name == "base":
                assert x.sum() == r.failures
                base = x
            # Count paired gains and losses
            rows.append(
                [
                    site,
                    CONTEXTS[c],
                    r.B,
                    r.policy,
                    name,
                    x.mean(),
                    x[mask].mean(),
                    int(((base == 1) & (x == 0)).sum()),
                    int(((base == 0) & (x == 1)).sum()),
                    q[:, 2].mean(),
                    q[:, 4].mean(),
                ]
            )
    pd.DataFrame(
        rows,
        columns="site context B policy variant risk risk24 rescued harmed calls energy".split(),
    ).to_csv("port%d.csv" % c, index=False)
    print(c, flush=True)
