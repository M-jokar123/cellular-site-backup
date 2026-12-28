"""Re-select nominal designs with full-horizon costs and stronger exclusions."""

from pathlib import Path
import json, time, resource
import numpy as np, pandas as pd
from revised_engine import base, engine

r = Path(__file__).resolve().parents[1]
out = r / "evidence/revision2/nominal"
out.mkdir(parents=True, exist_ok=True)
p = json.loads((r / "REVISION2_NOMINAL_PROTOCOL.json").read_text())
cfg = base.Config(
    seed=712026,
    qualification_seed=p["qualification_seed"],
    train_cases=p["training_worlds"],
    qualification_cases=p["qualification_worlds"],
    bootstrap_draws=2000,
    threads=4,
)
m = engine(cfg)
m.set_num_threads(min(4, m.get_num_threads()))
t0 = time.perf_counter()
design, held, train, test, audit = m.load_inputs(
    cfg, out, r / "private/Sito9.csv", r / "private/data.csv"
)
audit["telemetry_semantics"] = (
    "Verified hourly radio power kW plus engineering0.45kW auxiliary"
)
(out / "input_audit.json").write_text(json.dumps(audit, indent=2))
tables = m.forecast_tables(cfg)
sm, counts = m.survival_model(train)
sel, qf, orf, tr, banks, cert = m.design_search(
    cfg, out, design, train, tables, sm, counts, np.array(p["grid_kwh"]), p["N"]
)
orf[(orf.arch > 0) & (orf.necessary_risk_lower <= 0.05)].groupby(
    "context"
).capital_annual_eur.min().rename(
    "nominal_EV_fixed_cost_lower_eur_year"
).reset_index().to_csv(out / "Nominal_EV_Cost_Exclusion.csv", index=False)
cat = m.policies()
technical = []
economic = []
cost_scope = []
for ctx in m.CONTEXTS:
    bank = m.make_bank(
        cfg,
        ctx,
        test,
        held,
        len(test) * cfg.holdout_seeds,
        cfg.seed + 95101,
        historical=True,
    )
    for arch in range(4):
        pool = qf[
            (qf.context == ctx)
            & (qf.arch == arch)
            & (qf.status == "qualified feasible")
        ]
        if arch > 0:
            pool = pool[pool.n_ev == 5]
        technical.append(
            pool.sort_values(["capacity_kwh", "cost_upper_annual_eur"])
            .iloc[0]
            .to_dict()
        )
        d = sel[(sel.context == ctx) & (sel.arch == arch)].iloc[0]
        rr = m.evaluate(
            bank,
            d.capacity_kwh,
            int(d.n_ev),
            arch,
            cat[int(d.policy_id)],
            tables,
            sm,
            counts,
            cfg,
        )
        z = {
            "context": ctx,
            "architecture": d.architecture,
            "battery_kwh": d.capacity_kwh,
            "n_ev": d.n_ev,
            "policy_id": d.policy_id,
            "model_risk_upper_percent": 100 * d.risk_upper,
            "annual_cost_upper_eur": d.cost_upper_annual_eur,
        }
        for name, mask in [
            ("all", np.ones(len(rr), bool)),
            ("long", bank["times"][:, 1] > 2),
        ]:
            mean, lo, hi = m.clustered_interval(
                rr[mask, 0], bank["days"][mask], 2000, 712907
            )
            z.update(
                {
                    f"historical_{name}_percent": mean * 100,
                    f"historical_{name}_ci_low": lo * 100,
                    f"historical_{name}_ci_high": hi * 100,
                }
            )
        economic.append(z)
        rr = m.evaluate(
            banks[ctx],
            d.capacity_kwh,
            int(d.n_ev),
            arch,
            cat[int(d.policy_id)],
            tables,
            sm,
            counts,
            cfg,
        )
        cost_scope.append(
            {
                "context": ctx,
                "architecture": d.architecture,
                "mean_stopped_cost": float(
                    rr[:, 13:18].mean(axis=0) @ m.cost_vector(cfg)
                ),
                "mean_restoration_horizon_cost": float(
                    rr[:, m.COST_COLS].mean(axis=0) @ m.cost_vector(cfg)
                ),
                "mean_unserved_kwh": rr[:, 10].mean(),
                "mean_unserved_h": rr[:, 11].mean(),
                "recovery_fraction": (rr[:, 12] > 0).mean(),
                "post_first_interruption_h": np.maximum(
                    banks[ctx]["times"][:, 1] - rr[:, 1], 0
                ).mean(),
            }
        )
pd.DataFrame(technical).to_csv(out / "Table02_Technical_Substitution.csv", index=False)
pd.DataFrame(economic).to_csv(out / "Table01_Economic_Designs.csv", index=False)
pd.DataFrame(cost_scope).to_csv(out / "Cost_Horizon_Comparison.csv", index=False)
m.energy_price_sensitivity(cfg, out, qf)
report = {
    "all_complete": True,
    "protocol": p,
    "certificate": cert,
    "elapsed_seconds": time.perf_counter() - t0,
    "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    "all_risk_upper_bounds_pass": bool((sel.risk_upper <= 0.05).all()),
    "selected_designs": len(sel),
}
(out / "RUN_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n")
print("NOMINAL COMPLETE", report["elapsed_seconds"], flush=True)
