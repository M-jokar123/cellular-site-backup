from common import *
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

# hourly optimistic LP in bus kWh. e[k] = stored deliverable energy, 0<=e<=.855B
# withdrawals = max(P-u, eta^2 (P-u)) by convexity after aggregation
H = 24
N = 5
size = 1 + H + H * N
A = np.zeros((4 * H + N, size))
for k in range(H):
    sl = slice(1 + H + k * N, 1 + H + k * N + N)
    for j, h in enumerate([1.0, 0.95**2]):
        row = A[j * H + k]
        row[1 + k] = 1
        row[sl] = -h
        row[k] = -1 if k else -0.855
    A[2 * H + k, 1 + k] = 1
    A[2 * H + k, 0] = -0.855
    A[3 * H + k, sl] = 1
for i in range(N):
    A[4 * H + i, 1 + H + i :: N] = 1
obj = np.zeros(size)
obj[0] = 1
M = csr_matrix(A)


def bound(load, a, book, meta, ar):
    # exact hourly integrated demand
    z = np.r_[load, load, load]
    t = a + np.arange(25)
    k = (4 * t).astype(int)
    D = np.diff(np.r_[0, np.cumsum(z) / 4][k] + z[k] * (t - k / 4))
    B = D.sum() / 0.855
    w = np.zeros((H, N))
    u = np.arange(H)
    for i in range(N):
        if meta[i, 2] < 0.5:
            continue
        if ar == 3:
            # optimistic union of all later windows, ignoring movement, replies and detour
            w[:, i] = np.clip(u + 1 - 0.5 - 30 / 3600, 0, 1)
        else:
            for s, end in book[i]:
                if s >= 24:
                    break
                begin = max(0, s) + 0.5 + 30 / 3600
                w[:, i] += np.maximum(0, np.minimum(end, u + 1) - np.maximum(begin, u))
    E = meta[:, 1] * meta[:, 2]
    h = np.zeros(H)
    avail = 0
    for j in range(H):
        avail += sum(E[i] for i in range(N) if w[j, i] > 0 and not w[:j, i].any())
        h[j] = min(avail, 3.42 * (1 - 0.5 - 30 / 3600 if j == 0 else 1))
        avail -= h[j]
    pref = max(0, np.cumsum(D - h).max() / 0.855)
    if not w.any():
        return B, B
    rhs = np.r_[-D, -D * 0.95**2, np.zeros(H), np.full(H, 3.42), E]
    rhs[3 * H] = 3.42 * (0.5 - 30 / 3600)
    upper = np.r_[B, np.full(H, 0.855 * B), 3.42 * w.flatten()]
    r = linprog(
        obj, A_ub=M, b_ub=rhs, bounds=np.c_[np.zeros(size), upper], method="highs"
    )
    assert r.success
    y = np.minimum(0, r.ineqlin.marginals)
    dual = rhs @ y + np.minimum(obj - M.T @ y, 0) @ upper
    assert -1e-6 < r.fun - dual < 1e-5 and pref <= r.fun + 1e-5, (
        r.fun,
        dual,
        pref,
        E,
        w[0],
    )
    return pref, max(pref, dual - 1e-6)


if __name__ == "__main__":
    rows = []
    for c in [0, 2]:
        d = get(c)
        for site in ["Sito9", "SK126"]:
            p = data[site]
            for ar in [1, 3]:
                for j in range(1200):
                    a = d["times"][j, 0]
                    load = p[int(d["u"][j] * len(p))]
                    l, v = bound(load, a, d["books"][j, :5], d["meta"][j, :5], ar)
                    rows.append([site, CONTEXTS[c], ARCHS[ar], j, l, v])
                print(c, site, ar, flush=True)
    pd.DataFrame(rows, columns="site context arch sample prefix window".split()).to_csv(
        "bounds.csv", index=False
    )
