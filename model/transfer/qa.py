from kernel import *

set_num_threads(min(2, get_num_threads()))
cfg = Config()
T = list(np.load("banks/tables.npz").values())
P = policies()
d = dict(np.load("banks/01.npz"))
data = np.load("demand.npz")


def go(t, p, b, a, pol, meta=None):
    return replay(
        t,
        p,
        d["books"][: len(t)],
        (d["meta"] if meta is None else meta)[: len(t)],
        float(b),
        5,
        a,
        P[pol],
        *T,
        phys_vector(cfg),
        0.25,
    )


for key in ["IT_Sito9", "IT_Sito8", "SK_SK1"]:
    p = data[key]
    y = p[(d["u"] * len(p)).astype(int)]
    tt = d["times"].copy()
    tt[d["tail"], 1] = 24
    a = tt[:, 0]
    b = tt.sum(1)
    cs = np.c_[np.zeros(len(y)), np.cumsum(np.tile(y, (1, 2)), 1) / 4]

    def F(t):
        j = np.floor(t * 4).astype(int)
        idx = np.arange(len(t))
        return cs[idx, j] + (t - j / 4) * y[idx, j % 96]

    e = F(b) - F(a)
    m = d["meta"].copy()
    m[:, :, 2] = 0
    for B in [5.5, 56]:
        r = go(tt, y, B, 0, 0)
        assert np.allclose(r[:, 1], np.minimum(0.855 * B, e) / 0.95**2, atol=1e-7)
        assert np.array_equal(r[:, 0], e > 0.855 * B + 1e-8)
        z = go(tt[:500], y[:500], B, 3, 1, m)
        assert np.allclose(z[:, :2], r[:500, :2]) and z[:, 4].sum() == 0
        z = go(tt[:500], y[:500], B, 1, 0)
        u = go(tt[:500], y[:500], B, 3, 0)
        assert np.allclose(z, u)
    print(
        key,
        "PASS: stationary risk and refill vs independent integration, no consent, local equivalence",
    )
t = np.array([[0.0, 2.0]])
p = np.ones((1, 96)) * 2
args = (
    2.0,
    0.0,
    p[0],
    np.full((5, 8, 2), 1e4),
    np.array([[0, 15, 1, 0.1, 0, 15]] * 5, dtype=float),
    1.0,
    5,
    2,
    P[1],
    *T,
    phys_vector(cfg),
    0.25,
    True,
)
r, trace = episode(*args)
assert r[0] == 1 and r[4] > 0 and r[3] > 0 and r[7] < 1e-8 and r[1] < 0.9 / 0.95
print("PASS: interrupted before late EV, delivery and refill through restoration", r)
print("Python", sys.version, "NumPy", np.__version__, "pandas", pd.__version__)
