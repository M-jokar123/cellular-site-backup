from common import *

d = get(0)
assert len(d["times"]) == 20000 and d["meta"].shape[1] == 10
for site in ["Sito6", "Sito9", "SK126", "SK33"]:
    w = world(d, data[site])
    w[0] = w[0].copy()
    w[0][8000:, 1] = 24
    a = w[0][:, 0]
    b = w[0].sum(1)
    y = w[1]
    cs = np.c_[np.zeros(len(y)), np.cumsum(np.tile(y, (1, 2)), 1) / 4]

    def F(t):
        j = np.floor(t * 4).astype(int)
        idx = np.arange(len(t))
        return cs[idx, j] + (t - j / 4) * y[idx, j % 96]

    e = F(b) - F(a)
    for B in [5.5, 56]:
        r = sim(w, B, 0, 5, 0)
        assert np.allclose(r[:, 9], np.maximum(0, e - 0.855 * B), atol=1e-7)
        assert np.allclose(r[:, 1], np.minimum(0.855 * B, e) / 0.95**2, atol=1e-7)
        assert np.array_equal(r[:, 0], e > 0.855 * B + 1e-8)
        hit = np.array(
            [
                np.interp(t, s, np.arange(len(s)) * 0.25)
                for t, s in zip(F(a) + 0.855 * B, cs)
            ]
        )
        assert np.allclose(r[:, 10], np.maximum(0, b - hit), atol=1e-7)
    for i in [1, 8, 11, 16]:
        z = [q[:300].copy() for q in w]
        z[0][:, 1] = 24
        x = sim(z, 3, i)
        z[0][:, 1] = np.random.default_rng(i).uniform(0.1, 24, len(x))
        r = sim(z, 3, i)
        assert np.array_equal(x[:, 11] < z[0][:, 1], r[:, 0] > 0)
        assert ((x[:, 9:11] + 1e-8) >= r[:, 9:11]).all()
    print(
        site,
        "PASS analytical energy, duration, refill, risk and first-failure coupling",
    )
