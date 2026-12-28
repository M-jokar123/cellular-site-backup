from common import *

set_num_threads(min(4, get_num_threads()))
for c in range(4):
    d = get(c)
    rows = []
    z = pd.concat([pd.read_csv(x + str(c) + ".csv") for x in ["nom", "dense"]])
    for site, p in data.items():
        w = world(d, p)
        short = [q[:1500] for q in w]
        for i in [1, 8, 11]:
            existing = z[(z.site == site) & (z.policy == i)]
            first = existing.loc[existing.U <= 0.05, "B"].min()
            for B in G[G < first]:
                if B in existing.B.values:
                    continue
                kw = dict(
                    site=site,
                    context=CONTEXTS[c],
                    policy=i,
                    B=B,
                    B0=existing.B0.iloc[0],
                    scaled=existing.scaled.iloc[0],
                    pilot=None,
                )
                k = int(sim(short, B, i)[:, 0].sum())
                lo = cp_lower(k, 1500, 0.025 / 30000)
                if lo > 0.05:
                    rows.append(dict(**kw, n=1500, k=k, L=lo, U=1.0))
                else:
                    rows.append(dict(**kw, **stats(sim(w, B, i), B)))
    pd.DataFrame(rows).to_csv("fill%d.csv" % c, index=False)
    print(c, len(rows), flush=True)
