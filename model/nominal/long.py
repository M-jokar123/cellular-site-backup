from common import *
from scipy.stats import truncweibull_min, lognorm, weibull_min

set_num_threads(min(5, get_num_threads()))


# stratification with disjoint banks of short and forced long outages
def strata(d, p, ns=8000, nl=4000):
    w = [x[: ns + nl].copy() for x in world(d, p)]
    w[0][ns:, 1] = 24.0
    return w


def stack(r, B, ar, ns=8000, nl=4000, N=5):
    a = stats(r[:ns], B, N, ar)
    b = stats(r[ns:], B, N, ar)
    out = {
        k: 0.9 * a[k] + 0.1 * b[k]
        for k in [
            "risk",
            "U",
            "cost",
            "costU",
            "calls",
            "accept",
            "grid",
            "ev",
            "EENS",
            "EID",
            "commit",
            "fixed",
        ]
    }
    out.update(
        dict(
            emp=a["risk"],
            long=b["risk"],
            longU=b["U"],
            longEID=b["EID"],
            longEENS=b["EENS"],
            shortU=a["U"],
            residual=r[:, 7].max(),
        )
    )
    return out


def survive(dist, t):
    l = dist.cdf(12)
    u = dist.cdf(24)
    return np.clip((u - dist.cdf(t)) / (u - l), 0, 1)


if __name__ == "__main__":
    start = time.time()
    for c in range(4):
        d = get(c)
        rows = []
        for site in reps:
            p = data[site]
            w = strata(d, p)
            ref = refs.loc[(site, 1), "B0"]
            for ar, pol in [(1, 0), (3, 1), (3, 8), (3, 11)]:
                for B in G[(G >= max(7, ref * 0.18)) & (G <= ref)]:
                    r = sim(w, B, pol, 5, ar)
                    a = stack(r, B, ar)
                    z = r[8000:, 11]
                    a.update(
                        uniform=np.clip((24 - z) / 12, 0, 1).mean(),
                        lognormal=survive(lognorm(0.35, scale=16), z).mean(),
                        weibull=survive(weibull_min(2, scale=18), z).mean(),
                    )
                    rows.append(
                        dict(
                            site=site,
                            context=CONTEXTS[c],
                            arch=ARCHS[ar],
                            policy=pol,
                            B=B,
                            B0=ref,
                            **a,
                        )
                    )
            print(c, site, len(rows), round(time.time() - start, 1), flush=True)
        pd.DataFrame(rows).to_csv("long%d.csv" % c, index=False)
