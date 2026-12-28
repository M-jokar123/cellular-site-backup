from experiment import *

for c in range(4):
    d = dict(np.load("banks/%d1.npz" % c))
    rows = []
    tail = 0
    ar = 3
    z = (
        pd.read_csv("result%d0.csv" % c)
        .query('label=="Sito9" and site=="Sito9"')
        .iloc[0]
    )
    for key, p in data.items():
        site = key.split("_")[1]
        bank = [
            None,
            [d["times"], p[(d["u"] * len(p)).astype(int)], d["books"], d["meta"]],
        ]
        assess(rows, site, tail, c, bank, z.B, ar, z.policy, "fixedSito9")
    pd.DataFrame(rows, columns=cols).to_csv("fixed%d.csv" % c, index=False)
