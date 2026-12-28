"""Standard library audit of reported aggregates, independent of protected traces."""

from pathlib import Path
import csv, statistics as st

if not __debug__:
    raise RuntimeError("Run without -O so validation checks are enabled.")
p = Path(__file__).parent / "outputs"


def read(f):
    with (p / f).open() as h:
        return list(csv.DictReader(h))


nom = read("nominal_minimum.csv")
key = lambda r: (r["site"], r["context"])
assert len(nom) == 828
N = {(key(r), int(r["policy"])): r for r in nom}
K = set(map(key, nom))
assert len(K) == 276 and len({k[0] for k in K}) == 69
assert all(
    float(N[k, 1]["B"]) == min(float(N[k, i]["B"]) for i in [1, 8, 11]) for k in K
)
for i in [1, 8, 11]:
    print(
        "rule",
        i,
        "mean calls, kWh",
        *[round(st.mean(float(N[k, i][s]) for k in K), 4) for s in ["calls", "B"]],
    )
means = {
    (i, s): st.mean(float(N[k, i][s]) for k in K)
    for i in [1, 11]
    for s in ["calls", "B"]
}
reduction = 100 * (1 - means[11, "calls"] / means[1, "calls"])
extra = means[11, "B"] - means[1, "B"]
assert round(reduction) == 72 and round(extra, 2) == 0.90
print(f"Deadline vs immediate: {reduction:.2f}% fewer requests, {extra:+.2f} kWh")
selected = {}
C = read("results.csv") + sum([read("boundary%d.csv" % i) for i in range(4)], [])
assert len(C) == 1997 and max(float(r["residual"]) for r in C) < 1e-7
R = {(r["site"], float(r["cap"])): r for r in read("reference.csv")}
for cap, wins, continuous in [
    (1, 276, 276),
    (0.2, 276, 276),
    (0.1, 205, 177),
    (0.05, 65, 54),
]:
    best = {}
    for r in C:
        k = key(r)
        if (
            float(r["longU"]) <= cap
            and 0.9 * float(r["shortU"]) + 0.1 * float(r["longU"]) <= 0.05
        ):
            if k not in best or float(r["costU"]) < float(best[k]["costU"]):
                best[k] = r
    assert set(best) == K
    selected.update({(*k, cap): v for k, v in best.items()})

    def margins(col):
        return [
            100 * (1 - float(r["costU"]) / float(R[k[0], cap][col]))
            for k, r in best.items()
        ]

    m = margins("Cstat")
    assert (
        sum(t > 0 for t in m) == wins
        and sum(t > 0 for t in margins("Ccont")) == continuous
    )
    local = sum(t > 0 and r["arch"] == "Local" for t, r in zip(m, best.values()))
    if cap == 0.05:
        assert local == 63
    print(
        "limit",
        cap,
        "positive margins",
        wins,
        "median %",
        round(st.median(m), 2),
        "continuous wins",
        continuous,
        "parked-only wins",
        local,
    )
print("PASS")
