from common import *

start = time.time()
for c in range(4):
    tr = get(c, 0)
    d = get(c)
    rows = []
    for site, p in data.items():
        train = world(tr, p)
        w = world(d, p)
        b0 = refs.loc[(site, 0), "B0"]
        top = G.searchsorted(b0)
        scale = [3, 2.5, 3, 2.5][c] * p.mean() / data["Sito9"].mean()
        si = G.searchsorted(scale - 1e-9)
        for i in [1, 8, 11]:
            lo = -1
            hi = top
            while hi - lo > 1:
                z = (hi + lo) // 2
                if sim(train, G[z], i)[:, 0].mean() <= 0.039:
                    hi = z
                else:
                    lo = z
            probes = set(range(max(0, hi - 1), min(top, hi + 1) + 1)) | {si, top}
            for h in sorted(probes):
                B = G[h]
                r = sim(w, B, i)
                rows.append(
                    dict(
                        site=site,
                        context=CONTEXTS[c],
                        policy=i,
                        B=B,
                        B0=b0,
                        scaled=G[si],
                        pilot=G[hi],
                        **stats(r, B),
                    )
                )
        if site in reps or len(rows) % 150 < 14:
            print(c, site, len(rows), round(time.time() - start, 1), flush=True)
    pd.DataFrame(rows).to_csv("nom%d.csv" % c, index=False)
