from experiment import *

for c in range(4):
    d = dict(np.load("banks/%d1.npz" % c))
    for tail in [0, 1]:
        f = "result%d%d.csv" % (c, tail)
        z = pd.read_csv(f).query('label=="train"')
        assert len(z) == 207
        rows = []
        for key, p in data.items():
            site = key.split("_")[1]
            tt = d["times"].copy()
            if tail:
                tt[d["tail"], 1] = 24
            bank = [None, [tt, p[(d["u"] * len(p)).astype(int)], d["books"], d["meta"]]]
            bad = d["meta"].copy()
            bad[d["shock"] & d["tail"], :, 2] = 0
            for r in z[z.site == site].itertuples():
                ar = ARCHS.index(r.arch)
                ix = np.where(G == r.B)[0][0]
                if ix > 0:
                    assess(
                        rows, site, tail, c, bank, G[ix - 1], ar, r.policy, "previous"
                    )
                if ar == 3 and tail and r.B < B0.loc[site, tail]:
                    assess(
                        rows,
                        site,
                        tail,
                        c,
                        bank,
                        G[ix + 1],
                        ar,
                        r.policy,
                        "shock_next",
                        bad,
                    )
        pd.DataFrame(rows, columns=cols).to_csv(
            "extra%d%d.csv" % (c, tail), index=False
        )
        print(c, tail, len(rows), flush=True)
