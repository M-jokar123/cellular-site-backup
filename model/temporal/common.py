from kernel import *

cfg = Config()
set_num_threads(min(7, get_num_threads()))
tables = list(np.load("banks/tables.npz").values())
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
data = {
    k.split("_")[1]: v for k, v in np.load("demand.npz").items() if "RU045" not in k
}
refs = pd.read_csv("stationary.csv").set_index(["site", "tail"])
reps = ["Sito6", "Sito9", "Sito8", "SK200", "SK126", "SK33"]


def get(c, j=1):
    return dict(np.load("banks/%d%d.npz" % (c, j)))


def world(d, p):
    return [d["times"], p[(d["u"] * len(p)).astype(int)], d["books"], d["meta"]]


def sim(w, B, i, N=5, arch=3, ph=None):
    return replay(
        *w,
        float(B),
        int(N),
        int(arch),
        P[i],
        *tables,
        phys_vector(cfg) if ph is None else ph,
        0.25,
    )


def stats(r, B, N=5, arch=3, M=30000):
    n = len(r)
    k = int(r[:, 0].sum())
    assert (
        np.isfinite(r).all()
        and r[:, 7].max() < 1e-6
        and np.array_equal(r[:, 0] > 0, r[:, 10] > 0)
    )
    x = r[:, [2, 3, 4, 5, 1]]
    mu = x.mean(0)
    price = np.array([1.0, 10.0, 0.5, 1.0, 0.25])
    f = capital(B, N, arch, cfg)
    cost = x @ price
    R = np.array([N, N, N * 31.464, N * 24, 0.9 * B / 0.95])
    if arch == 1:
        R[[0, 1, 3]] = 0
    assert (x <= R + 1e-7).all()
    log = np.log(2 * 5 * M / 0.025)
    ub = np.minimum(
        R, mu + np.sqrt(2 * x.var(0, ddof=1) * log / n) + 7 * R * log / (3 * (n - 1))
    )
    return dict(
        n=n,
        k=k,
        risk=k / n,
        U=cp_upper(k, n, 0.025 / M),
        L=cp_lower(k, n, 0.025 / M),
        calls=mu[0],
        accept=mu[1],
        ev=mu[2],
        commit=mu[3],
        grid=mu[4],
        fixed=f,
        cost=f + 12 * cost.mean(),
        costU=f + 12 * (ub @ price),
        EENS=r[:, 9].mean(),
        EID=r[:, 10].mean(),
        residual=r[:, 7].max(),
    )
