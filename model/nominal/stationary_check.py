from common import *
from scipy.special import ndtr

e = pd.read_csv("events.csv")
a = e.start_hour.values
b = a + e.duration_h.values
Q = [0, 0.01, 0.025, 0.04, 0.049, 0.05, 0.051, 0.06, 0.075, 0.10, 0.15, 0.20]
Eps = [0.01, 0.025, 0.05, 0.1]


def survival(t):
    z = np.clip(t, 12, 24)
    return [
        (24 - z) / 12,
        (ndtr(np.log(24 / 16) / 0.35) - ndtr(np.log(z / 16) / 0.35))
        / (ndtr(np.log(24 / 16) / 0.35) - ndtr(np.log(12 / 16) / 0.35)),
        (np.exp(-((z / 18) ** 2)) - np.exp(-((24 / 18) ** 2)))
        / (np.exp(-((12 / 18) ** 2)) - np.exp(-((24 / 18) ** 2))),
    ]


rows = []
details = []
sensitivity = []
for site, p in data.items():
    cs = np.c_[np.zeros(len(p)), np.cumsum(np.tile(p, (1, 2)), 1) / 4]

    def F(t):
        j = np.floor(t * 4).astype(int)
        return cs[:, j] + (t - j / 4) * p[:, j % 96]

    A = F(a)
    energy = F(b) - A
    day = p.sum(1) / 4
    emp = np.sort(energy.ravel())
    days = np.sort(day)

    def fail(B):
        goal = A + 0.855 * B
        f = np.empty_like(goal)
        for i, s in enumerate(cs):
            f[i] = np.interp(goal[i], s, np.arange(len(s)) * 0.25)
        return f - a

    re = 1 - np.searchsorted(emp, 0.855 * G + 1e-10, side="right") / len(emp)
    rt = 1 - np.searchsorted(days, 0.855 * G + 1e-10, side="right") / len(days)
    for ep in Eps:
        for q in Q:
            risk = (1 - q) * re + q * rt
            idx = np.where(risk <= ep + 1e-12)[0][0]
            rows.append([site, q, ep, G[idx], risk[idx], rt[idx]])
    for tail in [0, 1]:
        q = 0.1 * tail
        B = refs.loc[(site, tail), "B0"]
        f = fail(B)

        def risk(x):
            return (1 - q) * (
                1 - emp.searchsorted(0.855 * x, "right") / len(emp)
            ) + q * (1 - days.searchsorted(0.855 * x, "right") / len(days))

        lo = 0
        hi = B + 0.00001
        for _ in range(50):
            mid = (lo + hi) / 2
            if risk(mid) <= 0.05 + 1e-12:
                hi = mid
            else:
                lo = mid
        ens = (1 - q) * np.maximum(energy - 0.855 * B, 0).mean() + q * np.maximum(
            day - 0.855 * B, 0
        ).mean()
        eid = (1 - q) * np.maximum(e.duration_h.values - f, 0).mean() + q * np.maximum(
            24 - f, 0
        ).mean()
        C = (
            capital(hi, 0, 0, cfg)
            + 3
            * (
                (1 - q) * np.minimum(energy, 0.855 * hi).mean()
                + q * np.minimum(day, 0.855 * hi).mean()
            )
            / 0.95**2
        )
        details.append([site, tail, B, hi, risk(B), ens, eid, C])
    if site in reps:
        for j, B in enumerate(G):
            vals = [np.mean(v) for v in survival(fail(B))]
            sensitivity.append([site, B, re[j], rt[j], *vals])
pd.DataFrame(rows, columns="site q epsilon B risk conditional".split()).to_csv(
    "threshold.csv", index=False
)
pd.DataFrame(
    details, columns="site tail B0 continuous risk EENS EID continuous_cost".split()
).to_csv("continuous.csv", index=False)
pd.DataFrame(
    sensitivity, columns="site B emp long uniform lognormal weibull".split()
).to_csv("stationary_shapes.csv", index=False)
