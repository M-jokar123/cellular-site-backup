from common import *
from pathlib import Path
import sys

ev = pd.read_csv("events.csv")


def reference():
    rows = []
    for s, p in data.items():
        assert p.max() < 5
        c = np.c_[np.zeros(len(p)), np.cumsum(np.tile(p, (1, 2)), axis=1) / 4]

        def integral(t):
            j = np.floor(t * 4).astype(int)
            return c[:, j] + (t - j / 4) * p[:, j % 96]

        a = ev.start_hour.values
        e = np.sort(
            ((integral(a + ev.duration_h.values) - integral(a)) / 0.855).ravel()
        )
        z = np.sort(p.sum(1) / 4 / 0.855)

        def risk(b):
            r0 = 1 - np.searchsorted(e, b + 1e-10, side="right") / len(e)
            r24 = 1 - np.searchsorted(z, b + 1e-10, side="right") / len(z)
            return 0.9 * r0 + 0.1 * r24, r24

        def cost(b):
            return capital(b, 0, 0, cfg) + 3 * 0.90 / 0.95 * (
                0.9 * np.minimum(b, e).mean() + 0.1 * np.minimum(b, z).mean()
            )

        for cap in [1.0, 0.2, 0.1, 0.05]:

            def ok(b):
                r, t = risk(b)
                return r <= 0.05 + 1e-12 and t <= cap + 1e-12

            lo = 0
            hi = 144
            for _ in range(45):
                mid = (lo + hi) / 2
                if ok(mid):
                    hi = mid
                else:
                    lo = mid
            b = int(np.ceil(hi))
            assert ok(b) and not ok(b - 1) and not ok(hi - 1e-6)
            rows.append([s, cap, b, cost(b), hi, cost(hi), *risk(b)])
    pd.DataFrame(
        rows,
        columns=[
            "site",
            "cap",
            "Bstat",
            "Cstat",
            "Bcont",
            "Ccont",
            "stat_risk",
            "stat_tail",
        ],
    ).to_csv("reference.csv", index=False)


if __name__ == "__main__":
    reference()
    d = pd.concat(
        [
            pd.read_csv(x)
            for x in ["results.csv"] + sorted(Path(".").glob("boundary?.csv"))
        ],
        ignore_index=True,
    )
    ref = pd.read_csv("reference.csv")
    assert d.residual.max() < 1e-7 and np.allclose(d.U, 0.9 * d.shortU + 0.1 * d.longU)
    assert len(d.drop_duplicates(["site", "context", "policy", "B"])) == len(d)
    print("draws", len(d) * 12000, "residual", d.residual.max())
    out = []
    for cap, g in ref.groupby("cap"):
        q = (
            d[(d.U <= 0.05) & (d.longU <= cap)]
            .sort_values("costU")
            .drop_duplicates(["site", "context"])
        )
        q = q.merge(g, on="site")
        q["margin"] = 100 * (1 - q.costU / q.Cstat)
        q["continuous"] = 100 * (1 - q.costU / q.Ccont)
        q["country"] = q.site.str[:2].map({"Si": "IT", "SK": "SK"})
        out.append(q)
    z = pd.concat(out)
    if "--partial" not in sys.argv:
        assert len(z) == 1104 and z.groupby(["site", "context"]).size().eq(4).all()
        assert (
            z.sort_values("cap")
            .groupby(["site", "context"])
            .costU.diff()
            .dropna()
            .le(1e-7)
            .all()
        )
        z.to_csv("matched.csv", index=False)
    for group in [["cap"], ["cap", "country"], ["cap", "context"]]:
        print(
            z.groupby(group)
            .agg(
                n=("B", "size"),
                wins=("margin", lambda a: (a > 0).sum()),
                margin=("margin", "median"),
                cwins=("continuous", lambda a: (a > 0).sum()),
                cmargin=("continuous", "median"),
                p=("long", "median"),
                hours=("longEID", "median"),
                ens=("longEENS", "median"),
            )
            .round(5)
            .to_string()
        )
