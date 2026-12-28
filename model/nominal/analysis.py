import pandas as pd, numpy as np, glob, os
from scipy.stats import beta

os.makedirs("tables", exist_ok=True)


def save(d, k):
    d.to_csv("tables/" + k + ".csv", index=False, float_format="%.10g")


def read(k):
    return pd.concat(
        [pd.read_csv(x) for x in sorted(glob.glob(k + "?.csv"))], ignore_index=True
    )


def choose(d, cols, keys):
    return d.sort_values(cols, kind="stable").drop_duplicates(keys).sort_values(keys)


K = ["site", "context"]
J = K + ["policy"]
d = read("nom")
dense = read("dense")
stat = pd.read_csv("stationary.csv")
cont = pd.read_csv("continuous.csv")
g = 0.05 / (1 - 1.05**-10)
assert np.allclose(stat.risk0, cont.risk)


def join(a, tail):
    s = stat[stat["tail"] == tail].merge(
        cont, on=["site", "tail", "B0"], suffixes=("_ref", "_grid")
    )
    s = s.rename(
        columns={
            "EENS": "stationary_EENS",
            "EID": "stationary_EID",
            "risk": "stationary_risk",
        }
    )
    a = a.merge(s.drop(columns=["B0"]), on="site")
    a["kmax"] = (a.cost0 - a.costU) / g + 500
    a["fmax"] = (a.cost0 - a.costU) / 5 + np.where(
        a.get("arch", "Hybrid") == "Local", 20, 40
    )
    a["saving"] = 100 * (1 - a.costU / a.cost0)
    a["continuous_saving"] = 100 * (1 - a.costU / a.continuous_cost)
    return a


def baseline(a, tag):
    a = join(a, 0)
    # Hoeffding simultaneous lower bound for episode costs
    a["costL"] = np.maximum(
        a.fixed,
        a.cost
        - 12
        * (55 + 9.4 * (5 + 0.5 * 3.42) + 0.25 * 0.9 * a.B / 0.95)
        * np.sqrt(np.log(30000 / 0.05) / 40000),
    )
    a["pass5"] = a.U <= 0.05
    save(a, tag + "_all")
    x = a[a.pass5]
    y = choose(x, ["B", "costU"], J)
    z = choose(x, ["costU"], J)
    v = choose(x, ["B", "costU"], K)
    q = choose(x, ["costU"], K)
    save(y, tag + "_minimum")
    save(z, tag + "_economic")
    save(v, tag + "_capacity_choice")
    save(q, tag + "_cost_choice")
    print(tag, len(a), "min margin", min(x.costL - x.cost0))
    print(
        y.groupby("policy")
        .agg(
            n=("B", "size"),
            meanB=("B", "mean"),
            risk=("risk", "mean"),
            calls=("calls", "mean"),
            cost=("cost", "mean"),
            ens=("EENS", "mean"),
            eid=("EID", "mean"),
        )
        .round(5)
    )
    print(
        "best cap",
        v.policy.value_counts().to_dict(),
        "best cost",
        q.policy.value_counts().to_dict(),
    )
    print("cost by policy", z.groupby("policy").costU.mean().round(1).to_dict())
    for i in [1, 11, 16]:
        h = z[z.policy == i].merge(q, on=K, suffixes=("", "_min"))
        if len(h):
            print(
                i,
                "U improvement",
                (h.costU - h.costU_min).mean(),
                "cap diff",
                (y[y.policy == i].B.to_numpy() - v.B.to_numpy()).mean()
                if len(h) == len(v)
                else "-",
            )
    print(
        "scaled",
        a[(a.policy == 1) & (a.B == a.scaled)].pass5.sum(),
        "advantage",
        len(v),
    )
    return a


fill = read("fill")
allnom = pd.concat([d, dense[dense.policy != 16], fill], ignore_index=True)
assert not allnom.duplicated(J + ["B"]).any()
grid = np.r_[np.arange(0.5, 6.1, 0.5), 7, 8, 10, 12]
for key, h in allnom.groupby(J):
    m = h[h.U <= 0.05].B.min()
    assert set(grid[grid < m]) <= set(h.B)
print("Audited lower grid", len(allnom), len(allnom[allnom.n == 1500]))
save(allnom, "search_audit")
main = baseline(allnom[allnom.n == 20000].copy(), "nominal")
six = baseline(pd.concat([d[d.site.isin(dense.site.unique())], dense]), "dense")
w = read("long")
w = join(w, 1)
if len(w):
    w["pass5"] = w.U <= 0.05
    save(w, "long_all")
    econ = choose(w[w.pass5], ["costU"], K)
    save(econ, "long_choice")
    print(
        "long",
        len(econ),
        econ.policy.value_counts().to_dict(),
        econ[
            [
                "saving",
                "continuous_saving",
                "long",
                "longEENS",
                "longEID",
                "kmax",
                "fmax",
            ]
        ]
        .median()
        .round(3)
        .to_dict(),
        (econ.continuous_saving > 0).sum(),
    )
    caps = []
    for limit in [1, 0.4, 0.3, 0.2, 0.1, 0.05]:
        h = choose(w[w.pass5 & (w.longU <= limit)], ["costU"], K).copy()
        h["limit"] = limit
        caps.append(h)
        print(
            "cap",
            limit,
            len(h),
            (h.saving > 0).sum(),
            (h.continuous_saving > 0).sum(),
            h.B.median(),
            h.saving.median(),
        )
    save(pd.concat(caps), "conditional_limits")
    # 24 h tail, necessary lower limits by empirical order statistic; use F(z) upper from a one-sided DKW band
    bd = pd.read_csv("bounds.csv")
    rows = []
    for (site, ctx, arch), r in bd.groupby(["site", "context", "arch"]):
        pool = pd.concat([w, read("fine")], ignore_index=True)
        sub = pool[
            (pool.site == site)
            & (pool.context == ctx)
            & (pool.arch == arch)
            & (pool.U <= 0.05)
        ]
        if not len(sub):
            continue
        index = int(
            np.floor((0.5 - np.sqrt(np.log(16 / 0.05) / (2 * len(r)))) * len(r))
        )
        pre = np.sort(r.prefix)[index]
        win = np.sort(r.window)[index]
        cap = sub.B.min()
        u = sub.costU.min()
        lb = (win * 300 + 500) * g + (100 if arch == "Local" else 200)
        rows.append(
            [
                site,
                ctx,
                arch,
                pre,
                win,
                cap,
                100 * (1 - win / cap),
                lb,
                u,
                100 * (1 - lb / u),
            ]
        )
    gap = pd.DataFrame(
        rows,
        columns="site context arch prefix LP B gap_pct costLB costUB cost_gap_pct".split(),
    )
    print(gap.round(2).to_string(index=False))
    save(gap, "gaps")
print("max residual", max(d.residual.max(), dense.residual.max(), w.residual.max()))
