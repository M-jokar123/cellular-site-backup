from long import *
from scipy.stats import beta

set_num_threads(min(8, get_num_threads()))
caps = [1.0, 0.2, 0.1, 0.05]
M = 250000


def run():
    import csv

    start = time.time()
    with open("results.csv", "w") as f:
        writer = None
        for c in range(4):
            pilot = get(c, 0)
            d = get(c)
            for site, p in data.items():
                ref = int(refs.loc[(site, 1), "B0"])
                low = max(7, int(np.ceil(0.18 * ref)))
                w = strata(pilot, p, 128, 192)
                v = strata(d, p)
                choices = [[] for cap in caps]
                for ar, i in [(1, 0), (3, 1), (3, 8), (3, 11)]:
                    cache = {}
                    for j, target in enumerate([0.415, 0.155, 0.066, 0.022]):
                        l = low - 1
                        h = ref
                        while h - l > 1:
                            b = (l + h) // 2
                            if b not in cache:
                                r = sim(w, b, i, 5, ar)
                                cache[b] = (
                                    r[:128, 0].sum(),
                                    r[128:, 0].mean(),
                                    capital(b, 5, ar, cfg)
                                    + 12
                                    * (
                                        0.9 * r[:128, [2, 3, 4, 5, 1]].mean(0)
                                        + 0.1 * r[128:, [2, 3, 4, 5, 1]].mean(0)
                                    )
                                    @ np.array([1.0, 10.0, 0.5, 1.0, 0.25]),
                                )
                            u, t, cost = cache[b]
                            if t <= target and u == 0:
                                h = b
                            else:
                                l = b
                        choices[j].append(
                            (
                                cache[h][2]
                                if h in cache
                                else 1e6 + capital(h, 5, ar, cfg),
                                h,
                                ar,
                                i,
                            )
                        )
                done = {}
                for j in [3, 2, 1, 0]:
                    _, B, ar, i = min(choices[j])
                    while True:
                        key = B, ar, i
                        if key not in done:
                            r = sim(v, B, i, 5, ar)
                            a = stats(r[:8000], B, 5, ar, M)
                            b = stats(r[8000:], B, 5, ar, M)
                            rec = dict(
                                site=site,
                                context=CONTEXTS[c],
                                B=B,
                                arch=ARCHS[ar],
                                policy=i,
                                emp=a["risk"],
                                long=b["risk"],
                                shortU=a["U"],
                                longU=b["U"],
                                U=0.9 * a["U"] + 0.1 * b["U"],
                                costU=0.9 * a["costU"] + 0.1 * b["costU"],
                                cost=0.9 * a["cost"] + 0.1 * b["cost"],
                                longEID=b["EID"],
                                longEENS=b["EENS"],
                                residual=max(a["residual"], b["residual"]),
                            )
                            done[key] = rec
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=rec)
                                writer.writeheader()
                            writer.writerow(rec)
                        u = done[key]
                        if (u["U"] <= 0.05 and u["longU"] <= caps[j]) or B >= ref:
                            break
                        B = min(
                            ref,
                            B
                            + max(
                                1,
                                int(
                                    np.ceil(
                                        (
                                            max(
                                                u["longU"] - caps[j],
                                                10 * (u["U"] - 0.05),
                                            )
                                        )
                                        * ref
                                        * 0.22
                                    )
                                ),
                            ),
                        )
                f.flush()
                print(c, site, len(done), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    run()
