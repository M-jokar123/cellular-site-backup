from kernel import *

set_num_threads(min(5, get_num_threads()))
e = pd.read_csv("events.csv")
e["day"] = "2014-01-01"
profiles = dict(np.load("demand.npz"))
cfg = Config()
T = list(np.load("banks/tables.npz").values())
P = policies()
for c in range(4):
    n = 3000
    d = make_bank(cfg, CONTEXTS[c], e, np.zeros((1, 1)), n + 8000, 399333 + c)
    rng = np.random.default_rng(551199 + c)
    tt = d["times"]
    tt[:n, 1] = 24
    u = rng.random(len(tt))
    consent = rng.random((n, 5))
    shock = rng.random((n, 1)) < 0.4
    assert Path("extra%d1.csv" % c).exists()
    z = pd.concat([pd.read_csv(x + "%d1.csv" % c) for x in ("result", "extra")])
    z = (
        z[z.label.isin(["train", "next", "previous"]) & (z.upper <= 0.05)]
        .sort_values("costU")
        .drop_duplicates("site")
    )
    rows = []
    for a in z.itertuples():
        site = a.site
        p = profiles[("SK_" if site.startswith("SK") else "IT_") + site]
        y = p[(u * len(p)).astype(int)]

        def assess(sub, m):
            return replay(
                tt[sub],
                y[sub],
                d["books"][sub],
                m,
                float(a.B),
                5,
                ARCHS.index(a.arch),
                P[a.policy],
                *T,
                phys_vector(cfg),
                0.25,
            )[:, 0]

        short = assess(slice(n, None), d["meta"][n:])
        k = int(short.sum())
        for label, prop, s in [
            ("ind50", 0.5, 0),
            ("shared50", 0.5, 0.4),
            ("ind30", 0.3, 0),
            ("shared30", 0.3, 0.4),
        ]:
            m = d["meta"][:n].copy()
            m[:, :, 2] = (consent < prop / (1 - s)) & (~shock if s else True)
            x = assess(slice(n), m)
            l = int(x.sum())
            if label == "ind50":
                base = x
            if label == "ind30":
                low = x
            ref = low if prop == 0.3 else base
            alpha = 0.05 / (276 * 5 * 2)
            vals = [
                0.9 * f(k, 8000, alpha) + 0.1 * f(l, n, alpha)
                for f in (cp_lower, cp_upper)
            ]
            rows.append(
                [
                    site,
                    a.context,
                    a.arch,
                    a.policy,
                    a.B,
                    label,
                    k,
                    l,
                    0.9 * k / 8000 + 0.1 * l / n,
                    l / n,
                    *vals,
                    int(((ref == 0) & (x == 1)).sum()),
                    int(((ref == 1) & (x == 0)).sum()),
                ]
            )
    pd.DataFrame(
        rows,
        columns="site context arch policy B scenario short_fails long_fails risk risk24 L U harmed rescued".split(),
    ).to_csv("stress%d.csv" % c, index=False)
    print(c, len(rows), flush=True)
