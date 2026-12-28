from long import *

set_num_threads(min(3, get_num_threads()))
# Task-specific fixed designs for a willingness and infrastructure factorial
for c in range(4):
    d = get(c)
    rows = []
    rng = np.random.default_rng(99881 + c)
    U = rng.random((1500, 10))
    J = rng.random((1500, 1))
    for site in ["Sito9", "SK126"]:
        B = 32 if site == "Sito9" else 64
        w = strata(d, data[site], 3000, 1500)
        meta = w[3].copy()
        for N in [1, 2, 3, 5, 8, 10]:
            for consent in [0.2, 0.3, 0.5, 0.7, 0.9]:
                for s in [0, 0.25, 0.5]:
                    if consent + s > 1:
                        continue
                    w[3][-1500:, :, 2] = (U < consent / (1 - s)) & (J >= s)
                    r = sim(w, B, 11, N)
                    rows.append(
                        dict(
                            site=site,
                            context=CONTEXTS[c],
                            B=B,
                            N=N,
                            p=consent,
                            shock=s,
                            setup=0.5,
                            port=3.42,
                            **stack(r, B, 3, 3000, 1500, N),
                        )
                    )
        w[3][-1500:, :, 2] = U < 0.5
        for setup in [0.25, 0.5, 0.75, 1]:
            for port in [2.736, 3.42, 5.0]:
                if setup == 0.5 and port == 3.42:
                    continue
                ph = phys_vector(cfg)
                ph[4] = setup
                ph[0] = port
                r = sim(w, B, 11, ph=ph)
                rows.append(
                    dict(
                        site=site,
                        context=CONTEXTS[c],
                        B=B,
                        N=5,
                        p=0.5,
                        shock=0,
                        setup=setup,
                        port=port,
                        **stack(r, B, 3, 3000, 1500),
                    )
                )
        print(site, c, len(rows), flush=True)
    pd.DataFrame(rows).to_csv("stress%d.csv" % c, index=False)
