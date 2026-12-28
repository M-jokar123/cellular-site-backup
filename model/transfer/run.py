from experiment import *

S.to_csv("stationary.csv", index=False)
for c in range(4):
    banks = [dict(np.load("banks/%d%d.npz" % (c, j))) for j in range(2)]
    for tail in [0, 1]:
        rows = []
        for key, p in data.items():
            site = key.split("_")[1]
            ref = B0.loc[site, tail]
            bank = []
            for d in banks:
                tt = d["times"].copy()
                if tail:
                    tt[d["tail"], 1] = 24
                bank.append(
                    [tt, p[(d["u"] * len(p)).astype(int)], d["books"], d["meta"]]
                )
            bad = bank[1][3].copy()
            bad[d["shock"] & d["tail"], :, 2] = 0
            for ar in [1, 2, 3]:
                result = [
                    train(bank, ref, ar, i) for i in ([0] if ar == 1 else [1, 8, 11])
                ]
                _, b, _, pol = min(result)
                assess(rows, site, tail, c, bank, b, ar, pol, "train")
                ix = np.where(G == b)[0][0]
                if b < ref:
                    assess(rows, site, tail, c, bank, G[ix + 1], ar, pol, "next")
                if ar == 3:
                    if tail:
                        assess(rows, site, tail, c, bank, b, ar, pol, "shock", bad)
                    else:
                        assess(
                            rows,
                            site,
                            tail,
                            c,
                            bank,
                            [3, 2.5, 3, 2.5][c],
                            ar,
                            pol,
                            "Sito9",
                        )
            if site == "Sito9" or len(rows) % 50 < 7:
                print(
                    c, tail, site, len(rows), round(time.time() - start, 1), flush=True
                )
            pd.DataFrame(rows, columns=cols).to_csv(
                "result%d%d.csv" % (c, tail), index=False
            )
