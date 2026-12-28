from long import *

# resolve grid effect near two stricter conditional caps for each policy
for c in range(4):
    d = get(c)
    rows = []
    assert Path("long%d.csv" % c).exists()
    z = pd.read_csv("long%d.csv" % c)
    for site in reps:
        w = strata(d, data[site])
        for (arch, i), v in z[z.site == site].groupby(["arch", "policy"]):
            cache = {int(r.B): r._asdict() for r in v.itertuples()}
            ar = ARCHS.index(arch)
            for cap in [0.05, 0.1, 0.2, 1.0]:
                grid = sorted(cache)
                idx = next(
                    (
                        j
                        for j, B in enumerate(grid)
                        if cache[B]["U"] <= 0.05 and cache[B]["longU"] <= cap
                    ),
                    None,
                )
                if idx is None or idx == 0:
                    continue
                lo = grid[idx - 1]
                hi = grid[idx]
                while hi - lo > 1:
                    B = (hi + lo) // 2
                    if B not in cache:
                        r = sim(w, B, i, 5, ar)
                        a = stack(r, B, ar)
                        cache[B] = a
                        rows.append(
                            dict(
                                site=site,
                                context=CONTEXTS[c],
                                arch=arch,
                                policy=i,
                                B=B,
                                B0=v.B0.iloc[0],
                                **a,
                            )
                        )
                    if cache[B]["U"] <= 0.05 and cache[B]["longU"] <= cap:
                        hi = B
                    else:
                        lo = B
        print(c, site, len(rows), flush=True)
    pd.DataFrame(rows).to_csv("fine%d.csv" % c, index=False)
