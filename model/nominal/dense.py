from common import *

set_num_threads(min(4, get_num_threads()))
start = time.time()
for c in range(4):
    d = get(c)
    rows = []
    old = pd.read_csv("nom%d.csv" % c)
    for site in reps:
        p = data[site]
        w = world(d, p)
        b0 = refs.loc[(site, 0), "B0"]
        scale = [3, 2.5, 3, 2.5][c] * p.mean() / data["Sito9"].mean()
        for i in [1, 8, 11, 16]:
            # Exclude tiny capacities analytically if the most favorable load cannot bridge preparation
            for B in G[(G <= b0) & (G >= p.min() * (0.5 + 30 / 3600) / 0.855)]:
                if ((old.site == site) & (old.B == B) & (old.policy == i)).any():
                    continue
                r = sim(w, B, i)
                rows.append(
                    dict(
                        site=site,
                        context=CONTEXTS[c],
                        policy=i,
                        B=B,
                        B0=b0,
                        scaled=G[G.searchsorted(scale - 1e-9)],
                        pilot=None,
                        **stats(r, B),
                    )
                )
        print(c, site, len(rows), round(time.time() - start, 1), flush=True)
    pd.DataFrame(rows).to_csv("dense%d.csv" % c, index=False)
