"""Evaluate the load-scaled size directly using the nominal experiment draws."""

from common import (
    CONTEXTS,
    data,
    get,
    world,
    sim,
    stats,
    set_num_threads,
    get_num_threads,
)
import pandas as pd
import numpy as np

set_num_threads(min(2, get_num_threads()))
records = pd.read_csv("tables/nominal_minimum.csv").query("policy==1")
results = []
for i, ctx in enumerate(CONTEXTS):
    draws = get(i)
    for row in records[records.context == ctx].itertuples():
        p = data[row.site]
        cap = row.scaled
        metrics = stats(sim(world(draws, p), cap, 1), cap)
        results.append(
            dict(
                site=row.site,
                context=ctx,
                B=cap,
                policy=1,
                n=metrics["n"],
                k=metrics["k"],
                risk=metrics["risk"],
                U=metrics["U"],
            )
        )
    print(ctx, len(results), flush=True)
d = pd.DataFrame(results)
d.to_csv("scaled_assessment.csv", index=False)
print("Qualified", sum(d.U <= 0.05))
