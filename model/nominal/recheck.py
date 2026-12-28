"""Re-evaluate the reported capacities on the original assessment draws."""

from common import (
    CONTEXTS,
    data,
    get,
    sim,
    stats,
    world,
    set_num_threads,
    get_num_threads,
)
import numpy as np
import pandas as pd

set_num_threads(min(2, get_num_threads()))
records = pd.read_csv("tables/nominal_minimum.csv")
assert len(records) == 828
for i, context in enumerate(CONTEXTS):
    draws = get(i)
    for site, profile in data.items():
        events = world(draws, profile)
        rows = records[(records.site == site) & (records.context == context)]
        assert set(rows.policy) == {1, 8, 11}
        for row in rows.itertuples():
            observed = stats(sim(events, row.B, row.policy), row.B)
            for column in (
                "n",
                "k",
                "risk",
                "U",
                "calls",
                "accept",
                "ev",
                "commit",
                "grid",
                "fixed",
                "cost",
                "costU",
                "EENS",
                "EID",
            ):
                np.testing.assert_allclose(
                    observed[column],
                    getattr(row, column),
                    rtol=2e-8,
                    atol=1e-9,
                    err_msg=f"{site} {context} {row.policy} {column}",
                )
    print(context, 3 * len(data), "designs verified", flush=True)
