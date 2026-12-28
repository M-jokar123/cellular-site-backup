"""Fixed-capacity policy and participation comparisons at the reference site."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
from pathlib import Path
import importlib.util, sys, json, time, resource, hashlib
import numpy as np
import pandas as pd
from scipy.stats import beta
from scipy.optimize import linprog

root = Path(__file__).resolve().parents[1]
path = root / "repro/site_model.py"
from revised_engine import base, engine

protocol = json.loads((root / "HARD_REVIEW_PROTOCOL.json").read_text())
protocol["new_validation_seed"] = 420261217
protocol["cost_scope"] = "Restoration horizon"
out = root / "evidence/revision2/hard_review"
out.mkdir(parents=True, exist_ok=True)
cfg = base.Config(
    seed=712026,
    qualification_seed=420261217,
    train_cases=2048,
    qualification_cases=50000,
    bootstrap_draws=2000,
    threads=4,
)
m = engine(cfg)
m.set_num_threads(min(4, m.get_num_threads()))
t0 = time.perf_counter()
design, held, train, test, input_audit = m.load_inputs(
    cfg, out, root / "private/Sito9.csv", root / "private/data.csv"
)
input_audit["telemetry_semantics"] = (
    "Primary source Section III: hourly power kW; add allocated shares once plus assumed 0.45kW auxiliary."
)
(out / "input_audit.json").write_text(json.dumps(input_audit, indent=2))
tables = m.forecast_tables(cfg)
sm, counts = m.survival_model(train)
catalogue = m.policies()
assert len(catalogue) == 42
tech = pd.read_csv(
    root / "evidence/revision2/nominal/Table02_Technical_Substitution.csv"
)
family = []
training = []
stress = []
censor = []
checks = []
refinement = []


def check(name, value):
    if not bool(value):
        raise AssertionError(name)
    checks.append({"check": name, "passed": True})


# These events are separate from the original design-selection confidence event.
D_POLICY = 0.05 / (2 * 24)
D_STRESS = 0.05 / (2 * 36)


def interval(k, n, d):
    return (
        0.0 if k == 0 else float(beta.ppf(d, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(1 - d, k + 1, n - k)),
    )


for ci, ctx in enumerate(m.CONTEXTS):
    print(ctx, "generating independent comparison worlds", flush=True)
    tr = m.make_bank(cfg, ctx, train, design, 2048, 712127)
    va = m.make_bank(cfg, ctx, train, design, 50000, 420261217)
    representatives = []
    for method in range(6):
        choices = []
        for pid, policy in enumerate(catalogue):
            if int(policy[0]) != method:
                continue
            rr = m.evaluate(tr, 4.0, 5, 3, policy, tables, sm, counts, cfg)
            row = {
                "context": ctx,
                "method_id": method,
                "method": m.METHODS[method],
                "policy_id": pid,
                "training_risk": rr[:, 0].mean(),
                "training_requests": rr[:, 2].mean(),
                "training_episode_cost": rr[:, m.COST_COLS].mean(axis=0)
                @ m.cost_vector(cfg),
            }
            training.append(row)
            choices.append(row)
        ok = [z for z in choices if z["training_risk"] <= 0.0425]
        chosen = (
            min(
                ok,
                key=lambda z: (
                    z["training_requests"],
                    z["training_episode_cost"],
                    z["policy_id"],
                ),
            )
            if ok
            else min(
                choices,
                key=lambda z: (
                    z["training_risk"],
                    z["training_requests"],
                    z["policy_id"],
                ),
            )
        )
        representatives.append(chosen.copy())
    # Representatives are frozen before fresh validation is inspected.
    for chosen in representatives:
        pid = chosen["policy_id"]
        rr = m.evaluate(va, 4.0, 5, 3, catalogue[pid], tables, sm, counts, cfg)
        n = len(rr)
        k = int(rr[:, 0].sum())
        ur = m.cp_upper(k, n, D_POLICY)
        calls = rr[:, 2]
        call_u = min(
            5.0,
            calls.mean()
            + np.sqrt(2 * calls.var(ddof=1) * np.log(2 / D_POLICY) / n)
            + 7 * 5 * np.log(2 / D_POLICY) / (3 * (n - 1)),
        )
        long = va["times"][:, 1] > 2
        family.append(
            {
                **chosen,
                "failure": k / n,
                "risk_upper": ur,
                "requests_mean": calls.mean(),
                "requests_upper": call_u,
                "below_5pct_upper": ur <= 0.05,
                "long_failure": rr[long, 0].mean(),
                "n_long": int(long.sum()),
                "mean_postfailure_hours": np.maximum(
                    va["times"][:, 1] - rr[:, 1], 0
                ).mean(),
                "confidence_event": "Separate 95% joint coverage over 24 risk and 24 request bounds; conditional model only",
            }
        )
        check(
            ctx + f" ledger and quota p{pid}",
            rr[:, 7].max() < 1e-7 and rr[:, 2].max() <= 5,
        )
    # Nine stress laws: same base worlds and frozen original maximum-substitution design.
    d = tech[(tech.context == ctx) & (tech.architecture == "Hybrid")].iloc[0]
    cap = float(d.capacity_kwh)
    pid = int(d.policy_id)
    rng = np.random.default_rng(420261217 + 100 + ci)
    uniforms = rng.random((len(va["times"]), 5))
    shock = rng.random((len(va["times"]), 1)) < 0.2
    for name in [
        "nominal",
        "all_willing",
        "half_willing",
        "shared_lower_marginal",
        "shared_same_marginal",
        "double_response",
        "power_60pct",
        "service_2h",
        "tail_24h",
    ]:
        bank = {k: v.copy() for k, v in va.items()}
        phys = m.phys_vector(cfg)
        if name == "all_willing":
            bank["meta"][:, :, 2] = 1.0
        elif name == "half_willing":
            bank["meta"][:, :, 2] *= uniforms < 0.5
        elif name == "shared_lower_marginal":
            bank["meta"][:, :, 2] *= ~shock
        elif name == "shared_same_marginal":
            bank["meta"][:, :, 2] = ((~shock) & (uniforms < 0.625)).astype(float)
        elif name == "double_response":
            bank["meta"][:, :, 3] *= 2
        elif name == "power_60pct":
            phys[0] *= 0.6
        elif name == "service_2h":
            phys[8] = 2.0
        elif name == "tail_24h":
            bank["times"][uniforms[:, 0] < 0.01, 1] = 24.0
        rr = m.evaluate(
            bank, cap, 5, 3, catalogue[pid], tables, sm, counts, cfg, phys=phys
        )
        k = int(rr[:, 0].sum())
        lo, hi = interval(k, len(rr), D_STRESS)
        w = bank["meta"][:, :, 2]
        corr = np.corrcoef(w, rowvar=False) if w.std() > 0 else np.full((5, 5), np.nan)
        emp_corr = (
            float(np.nanmean(corr[np.triu_indices(5, 1)]))
            if np.isfinite(corr).any()
            else np.nan
        )
        stress.append(
            {
                "context": ctx,
                "condition": name,
                "capacity_kwh": cap,
                "n_ev": 5,
                "policy_id": pid,
                "failure": rr[:, 0].mean(),
                "lower": lo,
                "upper": hi,
                "requests": rr[:, 2].mean(),
                "empirical_willingness": w.mean(),
                "empirical_pair_correlation": emp_corr,
                "theoretical_marginal": 1.0
                if name == "all_willing"
                else 0.25
                if name == "half_willing"
                else 0.4
                if name == "shared_lower_marginal"
                else 0.5,
                "mean_postfailure_hours": np.maximum(
                    bank["times"][:, 1] - rr[:, 1], 0
                ).mean(),
                "n": len(rr),
                "confidence_event": "Separate simultaneous 95% family across 36 stress risks; no original qualification transferred",
            }
        )
        check(ctx + " " + name + " ledger", rr[:, 7].max() < 1e-7)
        if name == "shared_same_marginal":
            check(
                ctx + " same marginal distribution and correlation",
                abs(w.mean() - 0.5) < 0.007 and abs(emp_corr - 0.25) < 0.02,
            )
    # Exposure missing from the first-interruption cost objective, at economic selections.
    econ = pd.read_csv(root / "evidence/revision2/nominal/Table01_Economic_Designs.csv")
    part = econ[econ.context == ctx]
    for _, d in part.iterrows():
        rr = m.evaluate(
            va,
            d.battery_kwh,
            int(d.n_ev),
            m.ARCHS.index(d.architecture),
            catalogue[int(d.policy_id)],
            tables,
            sm,
            counts,
            cfg,
        )
        censor.append(
            {
                "context": ctx,
                "architecture": d.architecture,
                "battery_kwh": d.battery_kwh,
                "n_ev": d.n_ev,
                "mean_postfailure_hours": np.maximum(
                    va["times"][:, 1] - rr[:, 1], 0
                ).mean(),
                "mean_unserved_h": rr[:, 11].mean(),
                "mean_unserved_kwh": rr[:, 10].mean(),
                "failure": rr[:, 0].mean(),
                "scope": "Actual unserved time/energy with automatic recovery; post-first-failure duration separate; no loss price",
            }
        )
    pd.DataFrame(family).to_csv(out / "Risk_Matched_Policies.csv", index=False)
    pd.DataFrame(training).to_csv(out / "Risk_Matched_Training.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "Controlled_Stress.csv", index=False)
    pd.DataFrame(censor).to_csv(out / "Postfailure_Exposure.csv", index=False)
    for dt in [0.125, 0.25, 0.5]:
        rr = m.evaluate(va, cap, 5, 3, catalogue[pid], tables, sm, counts, cfg, dt=dt)
        refinement.append(
            {
                "context": ctx,
                "dt_h": dt,
                "failure": rr[:, 0].mean(),
                "calls": rr[:, 2].mean(),
                "balance_error": rr[:, 7].max(),
            }
        )
    pd.DataFrame(refinement).to_csv(out / "Decision_Interval.csv", index=False)
