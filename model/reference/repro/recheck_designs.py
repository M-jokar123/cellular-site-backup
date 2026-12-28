"""Re-evaluate retained Sito9 designs with authorized measurements."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from revised_engine import engine, base

root = Path(__file__).resolve().parents[1]
out = root / "evidence"
out.mkdir(exist_ok=True)
archive = root.parents[1] / "outputs/reference"
cfg = base.Config(seed=712026, threads=2)
m = engine(cfg)
m.set_num_threads(min(2, m.get_num_threads()))
design, _, train, _, _ = m.load_inputs(
    cfg, out, root / "private/Sito9.csv", root / "private/data.csv"
)
m.analytical_benchmark(cfg, out, train, float(design.mean()))
pd.testing.assert_frame_equal(
    pd.read_csv(out / "exact_one_call_benchmark.csv"),
    pd.read_csv(archive / "exact_one_call_benchmark.csv"),
    rtol=1e-8,
    atol=1e-10,
)
print("One-call benchmark verified", flush=True)
tables = m.forecast_tables(cfg)
policies = m.policies()
for nominal in [True, False]:
    spec = json.loads(
        (
            root
            / (
                "REVISION2_NOMINAL_PROTOCOL.json"
                if nominal
                else "REVISION2_TAIL_PROTOCOL.json"
            )
        ).read_text()
    )
    sm, counts = m.survival_model(train)
    if nominal:
        data = pd.read_csv(archive / "Table02_Technical_Substitution.csv").query(
            "arch>0 and policy_id!=23"
        )
        seed = spec["qualification_seed"]
        n = spec["qualification_worlds"]
        tests = (
            4
            * len(spec["grid_kwh"])
            * (1 + 3 * len(spec["N"]))
            * m.MAX_RETAINED_POLICIES
        )
    else:
        data = pd.read_csv(archive / "Planning_Decisions.csv").query(
            "q_bar==0.1 and outages_per_year==12"
        )
        seed = 420261214
        n = 20000
        tests = (
            2
            * 4
            * len(spec["tail_probability_bounds"])
            * len(spec["capacity_grid_kwh"])
            * (1 + 3 * len(spec["N_grid"]))
        )
        v = [
            np.sort(np.r_[np.repeat(b[:c], 90), np.full(int(c) * 10, 24.0)])
            for b, c in zip(sm, counts)
        ]
        sm = np.full((4, max(map(len, v))), np.inf)
        counts = np.array(list(map(len, v)), np.int64)
        for i, b in enumerate(v):
            sm[i, : len(b)] = b
    for context, rows in data.groupby("context"):
        bank = m.make_bank(cfg, context, train, design, n, seed)
        if not nominal:
            tail = (
                np.random.default_rng(spec["tail_marker_seed"] + seed).random(n) < 0.1
            )
            bank["times"][tail, 1] = 24.0
        for r in rows.itertuples():
            pid = int(r.policy_id)
            y = m.evaluate(
                bank,
                r.capacity_kwh,
                int(r.n_ev),
                int(r.arch),
                policies[pid],
                tables,
                sm,
                counts,
                cfg,
            )
            np.testing.assert_allclose(y[:, 0].mean(), r.model_risk, atol=1e-10)
            np.testing.assert_allclose(
                m.cp_upper(int(y[:, 0].sum()), n, 0.025 / tests),
                r.risk_upper,
                atol=1e-10,
            )
            bound = m.cost_upper_components(
                y, r.n_ev, 0.0125 / (5 * tests), r.capacity_kwh, cfg
            )
            if policies[pid, 0] == 0 or r.arch == 1:
                bound[[0, 1, 3]] = 0
            fixed = m.capital(r.capacity_kwh, r.n_ev, r.arch, cfg)
            np.testing.assert_allclose(
                fixed + 12 * (bound @ m.cost_vector(cfg)),
                r.cost_upper_annual_eur if nominal else r.cost_upper,
                atol=1e-6,
            )
            if not nominal:
                np.testing.assert_allclose(
                    y[tail, 0].mean(), r.tail_risk_estimate, atol=1e-10
                )
        print(
            context,
            len(rows),
            "nominal" if nominal else "stress",
            "verified",
            flush=True,
        )
