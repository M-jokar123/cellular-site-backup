from kernel import *
import multiprocessing as mp

cfg = Config()
e = pd.read_csv("events.csv")
e["day"] = "2014-01-01"


def gen(c):
    for j, n in enumerate([1024, 20000]):
        seed = 811730 + 100 * c + j
        d = make_bank(cfg, CONTEXTS[c], e, np.zeros((1, 1)), n, seed)
        r = np.random.default_rng(seed + 10000)
        np.savez(
            "banks/%d%d.npz" % (c, j),
            times=d["times"],
            books=d["books"],
            meta=d["meta"],
            u=r.random(n),
            tail=r.random(n) < 0.10,
            shock=r.random(n) < 0.4,
        )
        print(c, j, flush=True)


if __name__ == "__main__":
    with mp.Pool(4) as p:
        p.map(gen, range(4))
    np.savez("banks/tables.npz", *forecast_tables(cfg), *survival_model(e))
