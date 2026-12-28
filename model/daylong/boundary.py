from all import *
import csv, os

set_num_threads(min(3, get_num_threads()))


def refine(c):
    d = get(c)
    pool = pd.read_csv("results.csv")
    with open("boundary%d.csv" % c, "w") as f:
        wr = None
        for s, p in data.items():
            group = pool[(pool.context == CONTEXTS[c]) & (pool.site == s)]
            assert len(group) > 0
            low = max(7, int(np.ceil(0.18 * refs.loc[(s, 1), "B0"])))
            w = strata(d, p)
            cache = {
                (r.B, r.policy): r._asdict() for r in group.itertuples(index=False)
            }

            def assess(B, i):
                nonlocal wr
                if (B, i) not in cache:
                    ar = 1 if i == 0 else 3
                    r = sim(w, B, i, 5, ar)
                    a = stats(r[:8000], B, 5, ar, M)
                    b = stats(r[8000:], B, 5, ar, M)
                    rec = dict(
                        site=s,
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
                    if wr is None:
                        wr = csv.DictWriter(f, fieldnames=rec)
                        wr.writeheader()
                    wr.writerow(rec)
                    cache[B, i] = rec
                return cache[B, i]

            ok = lambda a: a["longU"] <= 0.05 and a["U"] <= 0.05
            viable = [r for r in cache.values() if ok(r)]
            if viable:
                q = min(viable, key=lambda a: a["costU"])
                B = q["B"]
                i = q["policy"]
            else:
                B = int(group.B.max())
                i = 0
                while not ok(assess(B, i)):
                    B += 1
                    assert B <= 112
            while B > low and ok(assess(B - 1, i)):
                B -= 1
            f.flush()
    print("finished", c, flush=True)


if __name__ == "__main__":
    import sys

    for c in map(int, sys.argv[1:]):
        refine(c)
