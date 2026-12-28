from kernel import *

set_num_threads(min(8, get_num_threads()))
cfg = Config()
T = list(np.load("banks/tables.npz").values())
P = policies()
G = np.r_[
    np.arange(0.5, 6.1, 0.5),
    7,
    8,
    10,
    12,
    16,
    20,
    24,
    32,
    40,
    48,
    56,
    64,
    np.arange(72, 145, 8),
]
data = {k: v for k, v in np.load("demand.npz").items() if "RU045" not in k}
D = pd.read_csv("site_results.csv").query("case!='SK_RU045'").set_index("site")
ev = pd.read_csv("events.csv")
S = []
for key, p in data.items():
    site = key.split("_")[1]
    a = ev.start_hour.values
    b = a + ev.duration_h.values
    cs = np.c_[np.zeros(len(p)), np.cumsum(np.tile(p, (1, 2)), 1) / 4]

    def F(t):
        j = np.floor(t * 4).astype(int)
        return cs[:, j] + (t - j / 4) * p[:, j % 96]

    E = F(b) - F(a)
    day = p.sum(1) / 4
    for tail in [0, 1]:
        w = tail * 0.1
        for B in G:
            r = (1 - w) * (E > 0.855 * B).mean() + w * (day > 0.855 * B).mean()
            if r <= 0.05:
                break
        assert B == D.loc[site, ["grid_kWh", "mix_grid_kWh"][tail]]
        refill = (
            (1 - w) * np.minimum(E, 0.855 * B).mean()
            + w * np.minimum(day, 0.855 * B).mean()
        ) / 0.95**2
        S.append(
            [
                site,
                tail,
                B,
                r,
                capital(B, 0, 0, cfg) + 3 * refill,
                refill,
                (day > 0.855 * B).mean(),
            ]
        )
S = pd.DataFrame(S, columns="site tail B0 risk0 cost0 refill0 risk24_0".split())
print(S[S.site == "Sito9"], flush=True)
B0 = S.set_index(["site", "tail"]).B0
m = 6000
delta = 0.025 / m
L = np.log(2 * 5 * m / 0.025)


def test(bank, B, ar, pol, j, bad=None):
    tt, lo, bo, me = bank[j]
    if bad is not None:
        me = bad
    return replay(tt, lo, bo, me, float(B), 5, ar, P[pol], *T, phys_vector(cfg), 0.25)


def assess(rows, site, tail, c, bank, B, ar, pol, label, bad=None):
    r = test(bank, B, ar, pol, 1, bad)
    n = len(r)
    assert r[:, 7].max() < 1e-6 and np.isfinite(r).all()
    x = r[:, [2, 3, 4, 5, 1]]
    R = np.array([5, 5, 157.32, 120, 0.9 * B / 0.95])
    if ar == 1 or pol == 0:
        R[[0, 1, 3]] = 0
    assert np.all(x <= R + 1e-6)
    mu = x.mean(0)
    U = np.minimum(
        R, mu + np.sqrt(2 * x.var(0, ddof=1) * L / n) + 7 * R * L / (3 * (n - 1))
    )
    v = np.array([1, 10, 0.5, 1, 0.25])
    fix = capital(B, 5, ar, cfg)
    k = int(r[:, 0].sum())
    mask = bank[1][0][:, 1] == 24
    rows.append(
        [
            site,
            tail,
            CONTEXTS[c],
            ARCHS[ar],
            label,
            pol,
            B,
            n,
            k,
            k / n,
            cp_upper(k, n, delta),
            r[mask, 0].mean() if tail else np.nan,
            mask.sum(),
            fix,
            fix + 12 * (mu @ v),
            fix + 12 * (U @ v),
            *mu,
            r[:, 7].max(),
        ]
    )


def train(bank, ref, ar, pol):
    left = -1
    right = np.where(G == ref)[0][0]
    while right - left > 1:
        mid = (left + right) // 2
        if test(bank, G[mid], ar, pol, 0)[:, 0].mean() <= 0.035:
            left, right = left, mid
        else:
            left = mid
    b = G[right]
    r = test(bank, b, ar, pol, 0)
    return (
        r[:, 0].mean() > 0.04,
        b,
        r[:, [2, 3, 4, 5, 1]].mean(0) @ [1, 10, 0.5, 1, 0.25],
        pol,
    )


cols = "site tail context arch label policy B n failures risk upper risk24 n24 fixed cost costU calls accepted ev_kWh hours refill residual".split()
start = time.time()
