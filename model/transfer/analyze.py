import pandas as pd, numpy as np, glob
from scipy.stats import beta, binomtest
from pathlib import Path


def read(p):
    return pd.concat([pd.read_csv(x) for x in sorted(glob.glob(p))], ignore_index=True)


out = Path("tables")
out.mkdir(exist_ok=True)
s = pd.read_csv("stationary.csv")
d = read("result??.csv")
d = pd.concat([d, read("extra??.csv"), read("fixed?.csv")], ignore_index=True)
d = d.merge(s, on=["site", "tail"], validate="many_to_one")
d["group"] = np.where(d.site.str.startswith("SK"), "SK", "IT")
d["qualified"] = d.upper <= 0.05
d["reduction"] = 100 * (1 - d.B / d.B0)
d["adv"] = 100 * (1 - d.costU / d.cost0)
d["risk_lower_diag"] = beta.ppf(0.05 / 6000, d.failures, d.n - d.failures + 1)
d["risk_lower_diag"] = d.risk_lower_diag.fillna(0)
assert len(d) <= 6000 and d.residual.max() < 1e-6 and (d.costU >= d.cost - 1e-8).all()
K = ["site", "context", "tail"]
A = K + ["arch"]
base = d[d.label.isin(["train", "next", "previous"])]
q = base[base.qualified]
t = q.sort_values(["B", "costU"]).drop_duplicates(A)
e = q.sort_values("costU").drop_duplicates(K)
h = d[d.label == "Sito9"]
shock = d[d.label == "shock"].merge(
    d[(d.label == "train") & (d.arch == "Hybrid") & (d["tail"] == 1)][
        K + ["risk", "upper", "risk24", "qualified"]
    ],
    on=K,
    suffixes=("", "_orig"),
)
port = read("port?.csv")
port["group"] = np.where(port.site.str.startswith("SK"), "SK", "IT")
port["delta_pp"] = (port.harmed - port.rescued) / 200
port["paired_p"] = [
    binomtest(int(w), int(w + l), 0.5).pvalue if w + l else 1
    for w, l in zip(port.rescued, port.harmed)
]
port["adj_p"] = np.minimum(1, port.paired_p * 552)
for name, a in [
    ("assessment", d),
    ("smallest_qualified", t),
    ("lowest_EV_cost_bound", e),
    ("refusal_pairs", shock),
    ("power_pairs", port),
]:
    a.to_csv(out / (name + ".csv"), index=False)
print(
    "assessments, max residual, missing designs",
    len(d),
    d.residual.max(),
    len(base.drop_duplicates(A)) - len(t),
)
print(
    t.groupby(["tail", "group", "arch"])
    .agg(
        n=("B", "size"),
        capacity=("B", "median"),
        reduction=("reduction", "median"),
        adv=("adv", "median"),
        conditional=("risk24", "median"),
    )
    .round(3)
)
print(
    e.groupby(["tail", "group"])
    .agg(
        n=("B", "size"),
        wins=("adv", lambda x: (x > 0).sum()),
        adv=("adv", "median"),
        worst=("adv", "min"),
        best=("adv", "max"),
        cond=("risk24", "median"),
    )
    .round(4)
)
print(
    "Sito9 sizes",
    h.groupby("group").agg(
        n=("risk", "size"),
        passes=("qualified", "sum"),
        med=("risk", "median"),
        above=("risk_lower_diag", lambda x: (x > 0.05).sum()),
    ),
)
print(
    "shock",
    shock[shock.qualified_orig]
    .groupby("group")
    .agg(
        n=("risk", "size"),
        passes=("qualified", "sum"),
        above=("risk_lower_diag", lambda x: (x > 0.05).sum()),
        med=("risk", "median"),
        original=("risk_orig", "median"),
    ),
)
print(
    port.groupby(["group", "variant"]).agg(
        med=("delta_pp", "median"),
        sig=("adj_p", lambda x: (x < 0.05).sum()),
        n=("risk", "size"),
    )
)
print(
    "Sito9",
    t[t.site == "Sito9"].query("arch=='Hybrid'")[
        ["context", "tail", "B", "upper", "costU"]
    ],
)
