from analyze import *

assert len(s) == 138 and len(e) == 552 and len(t) == 1649 and len(port) == 828
assert not d.duplicated(A + ["label"]).any()
assert len(base.drop_duplicates(A)) == 1656 and (base.n == 20000).all()
assert np.allclose(
    d.cost,
    d.fixed
    + 12 * (d.calls + 10 * d.accepted + 0.5 * d.ev_kWh + d.hours + 0.25 * d.refill),
)
assert np.all((d.calls <= 5) & (d.accepted <= d.calls) & (d.refill >= 0))
nom = q[q["tail"] == 0].copy()
nom["episode_limit"] = 55 + 9.4 * (3.42 * 0.5 + 5) + 0.25 * 0.9 * nom.B / 0.95
nom["costL"] = np.maximum(
    nom.fixed, nom.cost - 12 * nom.episode_limit * np.sqrt(np.log(6000 / 0.05) / 40000)
)
nom["premiumL"] = nom.costL - nom.cost0
nom.to_csv(out / "nominal_lower_cost.csv", index=False)
assert nom.premiumL.min() > 25.97
assert (e[e["tail"] == 1].adv > 0).all()
assert (d[d.label == "Sito9"].groupby("group").qualified.sum().values == [20, 0]).all()
missing = (
    base.drop_duplicates(A)[A]
    .merge(t[A], on=A, how="left", indicator=True)
    .query("_merge=='left_only'")[A]
)
missing.to_csv(out / "unresolved.csv", index=False)
v = e[e["tail"] == 1].copy()
for nu in [6, 12, 24, 48, 96]:
    v[str(nu) + "_margin_EUR"] = (
        v.cost0 + (nu - 12) * 0.25 * v.refill0 - v.fixed - nu * (v.costU - v.fixed) / 12
    )
    print(nu, (v[str(nu) + "_margin_EUR"] > 0).sum())
v.to_csv(out / "fixed_plan_frequency.csv", index=False)
print("direct comparison", len(nom), nom.premiumL.min(), len(d), len(d) * 20000)
print(
    "max risk", t.upper.max(), "tail", v.risk24.median(), v.risk24.min(), v.risk24.max()
)
print("missing", missing)
