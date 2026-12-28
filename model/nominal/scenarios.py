from common import *
import glob
from scipy.special import ndtr

os.makedirs("tables", exist_ok=True)
s = pd.read_csv("stationary_shapes.csv")
fine = sorted(glob.glob("fine?.csv"))
v = pd.read_csv("tables/long_all.csv")
shapes = ["long", "uniform", "lognormal", "weibull"]
a = pd.read_csv("events.csv")
t = a.start_hour.to_numpy()
end = t + a.duration_h.to_numpy()


def reference(p):
    cs = np.c_[np.zeros(len(p)), np.cumsum(np.tile(p, (1, 2)), 1) / 4]

    def F(t):
        j = np.floor(t * 4).astype(int)
        return cs[:, j] + (t - j / 4) * p[:, j % 96]

    return F(end) - F(t), p.sum(1) / 4


rows = []
comp = []
plans = []
for site in reps:
    p = data[site]
    e, day = reference(p)
    base = s[s.site == site]
    for style in ["coarse", "refined"]:
        pool = (
            v
            if style == "coarse"
            else pd.concat([v] + [pd.read_csv(x) for x in fine], ignore_index=True)
        )
        for cap in [1, 0.4, 0.3, 0.2, 0.1, 0.05]:

            def fail(B):
                r = (day > 0.855 * B + 1e-10).mean()
                return (
                    r > cap + 1e-12
                    or 0.9 * (e > 0.855 * B + 1e-10).mean() + 0.1 * r > 0.05 + 1e-12
                )

            b = next(B for B in G if not fail(B))
            lo = 0
            hi = b
            for _ in range(40):
                mid = (lo + hi) / 2
                if fail(mid):
                    lo = mid
                else:
                    hi = mid

            def cost(B):
                return (
                    capital(B, 0, 0, cfg)
                    + 3
                    * (
                        0.9 * np.minimum(e, 0.855 * B).mean()
                        + 0.1 * np.minimum(day, 0.855 * B).mean()
                    )
                    / 0.95**2
                )

            for ctx, g in pool[pool.site == site].groupby("context"):
                ok = g[(g.U <= 0.05) & (g.longU <= cap)]
                if len(ok) == 0:
                    continue
                w = ok.sort_values("costU").iloc[0].to_dict()
                w.update(
                    integer_B=np.ceil(hi - 1e-8),
                    integer_C=cost(np.ceil(hi - 1e-8)),
                    adv_integer=100 * (1 - w["costU"] / cost(np.ceil(hi - 1e-8))),
                    search=style,
                    limit=cap,
                    stationary_B=b,
                    stationary_continuous=hi,
                    grid_C=cost(b),
                    continuous_C=cost(hi),
                    adv_grid=100 * (1 - w["costU"] / cost(b)),
                    adv_cont=100 * (1 - w["costU"] / cost(hi)),
                    K_cont=500 + (cost(hi) - w["costU"]) / crf(cfg),
                    fee_cont=(20 if w["arch"] == "Local" else 40)
                    + (cost(hi) - w["costU"]) / 5,
                )
                plans.append(w)
    # Alternatives: conservative endpoint cost and simultaneous upper estimate via Hoeffding per conditional stratum
    for ctx, group in v[v.site == site].groupby("context"):
        group = group.astype({"B": float})
        h = group.merge(base, on=["site", "B"], suffixes=("", "_s"))
        for col in shapes:
            for q in [
                0.01,
                0.025,
                0.04,
                0.049,
                0.05,
                0.051,
                0.06,
                0.075,
                0.1,
                0.15,
                0.2,
            ]:
                r0 = (1 - q) * base.emp + q * base[col]
                B = base.B[r0 <= 0.05 + 1e-12].min()
                rshort = np.minimum(h.shortU, h.emp_s)
                rlong = np.minimum(
                    h[col] + np.sqrt(np.log(30000 / 0.025) / (2 * 4000)), h[col + "_s"]
                )
                if col == "long":
                    rlong = np.minimum(h.longU, h.long_s)
                R = (1 - q) * rshort + q * rlong
                # cost upper is valid only for q<=0.1: duration monotonic for fixed policies
                ix = (
                    h.costU[R <= 0.05 + 1e-12].idxmin()
                    if (R <= 0.05 + 1e-12).any()
                    else None
                )
                ub = h.costU[ix] if ix is not None and q <= 0.1 else np.nan
                rows.append(
                    [
                        site,
                        ctx,
                        col,
                        q,
                        B,
                        capital(B, 0, 0, cfg),
                        h.B[R <= 0.05 + 1e-12].min(),
                        ub,
                        ub < capital(B, 0, 0, cfg),
                    ]
                )
df = pd.DataFrame(plans)
df.to_csv("tables/matched_tail.csv", index=False)
print(
    df.groupby(["search", "limit"])
    .agg(
        n=("B", "size"),
        g=("adv_grid", lambda x: (x > 0).sum()),
        c=("adv_cont", lambda x: (x > 0).sum()),
        grid=("adv_grid", "median"),
        cont=("adv_cont", "median"),
        EENS24=("longEENS", "median"),
        EID24=("longEID", "median"),
        K=("K_cont", "median"),
        fee=("fee_cont", "median"),
    )
    .round(3)
    .to_string()
)
d = pd.DataFrame(
    rows,
    columns="site context distribution q stationary_B stationary_capital min_cert_EV_B endpoint_costU guaranteed".split(),
)
d.to_csv("tables/distributions.csv", index=False)
print(
    d[d.q == 0.1]
    .groupby("distribution")
    .agg({"guaranteed": "sum", "stationary_B": "median", "min_cert_EV_B": "median"})
)
print(d.query("q<=.1").groupby(["q", "distribution"]).guaranteed.sum().unstack())
