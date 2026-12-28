"""Exact stationary-only risk/cost under the declared finite power/outage law.

No input distribution is changed. Exact rational mixture weights handle the
q=epsilon boundary without Monte Carlo qualification artifacts. Original CSVs
remain archived; current views with the exact reference live under clarity/.
"""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
from fractions import Fraction
import json, time
import numpy as np, pandas as pd
from revised_engine import base, engine

r = Path(__file__).resolve().parents[1]


def main():
    out = r / "evidence/clarity/exact_stationary"
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cfg = base.Config(seed=712026, threads=4, bootstrap_draws=2000)
    m = engine(cfg)
    m.set_num_threads(min(4, m.get_num_threads()))
    design, held, train, test, ia = m.load_inputs(
        cfg, out, r / "private/Sito9.csv", r / "private/data.csv"
    )
    L = len(design)
    times = np.repeat(train[["start_hour", "duration_h"]].to_numpy(), L, axis=0)
    loads = np.tile(design, (len(train), 1))
    n = len(times)
    books = np.empty((n, 0, 8, 2))
    meta = np.empty((n, 0, 6))
    R0 = m.oracle_requirements(
        times,
        loads,
        books,
        meta,
        0,
        0,
        cfg.power_ev_kw,
        cfg.eta_b,
        cfg.setup_h,
        cfg.speed_kmh,
    )
    tailtimes = times.copy()
    tailtimes[:, 1] = 24.0
    R24 = m.oracle_requirements(
        tailtimes,
        loads,
        books,
        meta,
        0,
        0,
        cfg.power_ev_kw,
        cfg.eta_b,
        cfg.setup_h,
        cfg.speed_kmh,
    )
    grid = json.loads((r / "REVISION2_TAIL_PROTOCOL.json").read_text())[
        "capacity_grid_kwh"
    ]
    rows = []
    for q in [0, 0.01, 0.05, 0.1, 0.2]:
        w = Fraction(str(q))
        for B in grid:
            k0 = int((R0 > B + 1e-8).sum())
            k24 = int((R24 > B + 1e-8).sum())
            risk = ((1 - w) * k0 + w * k24) / n
            refill = (
                0.9
                * ((1 - q) * np.minimum(B, R0).mean() + q * np.minimum(B, R24).mean())
                / cfg.eta_b
            )
            rows.append(
                {
                    "q_bar": q,
                    "capacity_kwh": B,
                    "risk_exact": float(risk),
                    "risk_fraction": str(risk),
                    "risk_feasible_exact": risk <= Fraction(1, 20),
                    "nominal_failure_atoms": k0,
                    "tail_failure_atoms": k24,
                    "atoms_per_component": n,
                    "refill_kwh_mean": refill,
                    "fixed_cost": m.capital(B, 0, 0, cfg),
                    "episode_cost_exact": cfg.grid_energy_eur_kwh * refill,
                }
            )
    exact = pd.DataFrame(rows)
    exact.to_csv(out / "Stationary_Exact_Grid.csv", index=False)
    feas = exact[exact.risk_feasible_exact]
    nom = feas[feas.q_bar == 0].sort_values("capacity_kwh").iloc[0]
    B = float(nom.capacity_kwh)
    cost = float(nom.fixed_cost + 12 * nom.episode_cost_exact)
    cat = m.policies()
    ignore = int(
        next(i for i, p in enumerate(cat) if p[0] == 0 and p[3] == 0 and p[4] == 0)
    )
    qf = pd.read_csv(r / "evidence/revision2/nominal/qualification_all_candidates.csv")
    added = []
    for ctx in m.CONTEXTS:
        for arch in range(4):
            for N in [0] if arch == 0 else [1, 2, 3, 5]:
                for _, s in feas[
                    (feas.q_bar == 0) & (feas.capacity_kwh <= 8)
                ].iterrows():
                    z = (
                        qf[
                            (qf.context == ctx)
                            & (qf.arch == arch)
                            & (qf.n_ev == N)
                            & (qf.capacity_kwh == s.capacity_kwh)
                        ]
                        .iloc[0]
                        .to_dict()
                    )
                    fix = m.capital(s.capacity_kwh, N, arch, cfg)
                    annual = fix + 12 * s.episode_cost_exact
                    z.update(
                        policy_id=ignore,
                        status="qualified feasible",
                        necessary_risk_lower=0.0,
                        necessary_risk_point=0.0,
                        model_risk=s.risk_exact,
                        risk_upper=s.risk_exact,
                        capital_annual_eur=fix,
                        cost_upper_annual_eur=annual,
                        cost_mean_annual_eur=annual,
                        model_calls=0.0,
                        model_accepts=0.0,
                        model_ev_kwh=0.0,
                        model_commit_h=0.0,
                        model_grid_refill_kwh=s.refill_kwh_mean,
                        policy="Ignore EV support; exact finite law",
                        certificate_origin="Exact stationary inheritance",
                    )
                    for k in range(5):
                        z[f"component_upper_{k}"] = s.refill_kwh_mean if k == 4 else 0.0
                    added.append(z)
    qf = pd.concat([qf, pd.DataFrame(added)], ignore_index=True)
    qf.to_csv(out / "qualification_all_candidates.csv", index=False)
    tech = []
    for ctx in m.CONTEXTS:
        for arch in range(4):
            z = (
                qf[
                    (qf.context == ctx)
                    & (qf.arch == arch)
                    & (qf.n_ev == (0 if arch == 0 else 5))
                    & (qf.status == "qualified feasible")
                ]
                .sort_values(["capacity_kwh", "cost_upper_annual_eur"])
                .iloc[0]
            )
            tech.append(z)
    pd.DataFrame(tech).to_csv(out / "Table02_Technical_Substitution.csv", index=False)
    bank = m.make_bank(
        cfg, "residential", test, held, len(test) * 5, cfg.seed + 95101, historical=True
    )
    req = m.oracle_requirements(
        bank["times"],
        bank["loads"],
        bank["books"],
        bank["meta"],
        0,
        0,
        cfg.power_ev_kw,
        cfg.eta_b,
        cfg.setup_h,
        cfg.speed_kmh,
    )
    failure = (req > B + 1e-8).astype(float)
    hist = {}
    for name, mask in [
        ("all", np.ones(len(req), bool)),
        ("long", bank["times"][:, 1] > 2),
    ]:
        z = m.clustered_interval(failure[mask], bank["days"][mask], 2000, 712907)
        hist.update(
            {
                f"historical_{name}_percent": 100 * z[0],
                f"historical_{name}_ci_low": 100 * z[1],
                f"historical_{name}_ci_high": 100 * z[2],
            }
        )
    eco = []
    tables = m.forecast_tables(cfg)
    sm, counts = m.survival_model(train)
    for ctx in m.CONTEXTS:
        hb = m.make_bank(
            cfg, ctx, test, held, len(test) * 5, cfg.seed + 95101, historical=True
        )
        for arch in range(4):
            z = (
                qf[
                    (qf.context == ctx)
                    & (qf.arch == arch)
                    & (qf.status == "qualified feasible")
                ]
                .sort_values("cost_upper_annual_eur")
                .iloc[0]
            )
            rr = m.evaluate(
                hb,
                z.capacity_kwh,
                int(z.n_ev),
                arch,
                cat[int(z.policy_id)],
                tables,
                sm,
                counts,
                cfg,
            )
            row = {
                "context": ctx,
                "architecture": m.ARCHS[arch],
                "battery_kwh": z.capacity_kwh,
                "n_ev": int(z.n_ev),
                "policy_id": int(z.policy_id),
                "model_risk_upper_percent": 100 * z.risk_upper,
                "annual_cost_upper_eur": z.cost_upper_annual_eur,
            }
            for name, mask in [
                ("all", np.ones(len(rr), bool)),
                ("long", hb["times"][:, 1] > 2),
            ]:
                point, lo, hi = m.clustered_interval(
                    rr[mask, 0], hb["days"][mask], 2000, 712907
                )
                row.update(
                    {
                        f"historical_{name}_percent": point * 100,
                        f"historical_{name}_ci_low": lo * 100,
                        f"historical_{name}_ci_high": hi * 100,
                    }
                )
            eco.append(row)
    eco = pd.DataFrame(eco)
    eco.to_csv(out / "Table01_Economic_Designs.csv", index=False)
    sens = pd.read_csv(
        r / "evidence/revision2/nominal/energy_price_interface_sensitivity.csv"
    )
    sens.stationary_battery_kwh = B
    sens.stationary_capital_lower_eur = nom.fixed_cost
    newcost = nom.fixed_cost + 12 * sens.grid_price_eur_kwh * nom.refill_kwh_mean
    sens.stationary_cost_mean_eur = newcost
    sens.stationary_cost_upper_eur = newcost
    idle = (
        newcost
        + m.crf(cfg) * sens.incremental_interface_eur
        + np.where(sens.payment_model == "nominal_contract", 20.0, 0.0)
    )
    improve = idle < sens.annual_cost_upper_eur
    for col, val in {
        "architecture": "Local",
        "arch": 1,
        "capacity_kwh": B,
        "n_ev": 1,
        "policy_id": ignore,
        "model_risk": nom.risk_exact,
        "risk_upper": nom.risk_exact,
        "ev_delivered_kwh_per_outage_mean": 0.0,
        "grid_refill_kwh_per_outage_mean": nom.refill_kwh_mean,
    }.items():
        sens.loc[improve, col] = val
    sens.loc[improve, "annual_cost_mean_eur"] = idle[improve]
    sens.loc[improve, "annual_cost_upper_eur"] = idle[improve]
    sens.lower_upper_cost_criterion_winner = np.where(
        sens.annual_cost_upper_eur < newcost, sens.architecture, "Stationary"
    )
    sens.cost_advantage_certified_vs_stationary_lower_bound = (
        sens.annual_cost_upper_eur < nom.fixed_cost
    )
    sens["selection_scope"] = (
        "Original retained EV policies plus exact EV-ignoring inheritance; exact finite-law stationary comparator"
    )
    sens.to_csv(out / "energy_price_interface_sensitivity.csv", index=False)
    pool = pd.read_csv(r / "evidence/revision2/tail_planning/All_Retained_Policies.csv")
    old = pd.read_csv(r / "evidence/revision2/tail_planning/Planning_Decisions.csv")
    selected = []
    for _, row in old.iterrows():
        q = float(row.q_bar)
        nu = float(row.outages_per_year)
        ctx = row.context
        S = feas[feas.q_bar == q].sort_values("capacity_kwh").iloc[0]
        SC = float(S.fixed_cost + nu * S.episode_cost_exact)
        EV = pool[
            (pool.q_bar == q) & (pool.context == ctx) & (pool.arch > 0) & pool.qualified
        ].copy()
        EV["criterion"] = EV.fixed_cost + nu * EV.episode_cost_upper
        d = row.to_dict()
        d.update(
            stationary_B=float(S.capacity_kwh),
            stationary_cost_upper=SC,
            stationary_fixed_cost_lower=float(S.fixed_cost),
            stationary_reference_kind="Exact finite-law risk and cost",
        )
        if len(EV):
            z = EV.loc[EV.criterion.idxmin()]
            d.update(
                EV_cost_upper=float(z.criterion),
                EV_B=float(z.capacity_kwh),
                EV_architecture=z.architecture,
                EV_N=int(z.n_ev),
            )
        if len(EV) and EV.criterion.min() < SC:
            d.update({k: z[k] for k in z.index if k in d})
            d.update(
                cost_upper=float(z.criterion), architecture_ordering_certificate="EV"
            )
        else:
            d.update(
                architecture="Stationary",
                arch=0,
                capacity_kwh=float(S.capacity_kwh),
                n_ev=0,
                policy_id=ignore,
                model_risk=float(S.risk_exact),
                risk_upper=float(S.risk_exact),
                tail_risk_estimate=float(S.tail_failure_atoms / n),
                cost_upper=SC,
                architecture_ordering_certificate="Stationary comparator selected",
                fixed_cost=float(S.fixed_cost),
                necessary_risk_lower=0.0,
                qualified=True,
                stopped_episode_cost_mean=float(S.episode_cost_exact),
                episode_cost_mean=float(S.episode_cost_exact),
                episode_cost_upper=float(S.episode_cost_exact),
                mean_unserved_kwh=np.nan,
                mean_unserved_h=np.nan,
                recovery_fraction=0.0,
            )
            for k in range(5):
                d[f"component_upper_{k}"] = float(S.refill_kwh_mean) if k == 4 else 0.0
        d["scope"] = (
            "Exact finite-law stationary comparator; independently qualified retained EV policies. EV ordering is certified only when its upper cost is below the exact stationary minimum on the tested grid."
        )
        selected.append(d)
    pd.DataFrame(selected).to_csv(out / "Planning_Decisions.csv", index=False)
    # Independent scalar quarter-boundary integration checks the analytical
    # no-EV replay on 200 support atoms; sorting the finite requirement values
    # also verifies the nominal risk quantile used for sizing.
    for i in np.linspace(0, n - 1, 200, dtype=int):
        t = 0.0
        E = 0.0
        onset, T = times[i]
        while t < T - 1e-10:
            end = min(T, (np.floor((onset + t) * 4 + 1e-9) + 1) / 4 - onset)
            E += m.load_at(loads[i], onset, t) * (end - t)
            t = end
        assert abs(R0[i] - E / (0.9 * cfg.eta_b)) < 1e-8
    assert (
        B == 5.5
        and nom.risk_exact < 0.05
        and exact[(exact.q_bar == 0) & (exact.capacity_kwh == 5)].risk_exact.iloc[0]
        > 0.05
    )
    audit = {
        "all_passed": True,
        "exact_atoms_per_component": n,
        "nominal_B_kwh": B,
        "nominal_risk": float(nom.risk_exact),
        "nominal_cost_eur_year": cost,
        "nominal_fixed_eur_year": float(nom.fixed_cost),
        "nominal_refill_kwh_mean": float(nom.refill_kwh_mean),
        "historical": hist,
        "independent_scalar_checks": 200,
        "input_law_changed": False,
        "exact_ignore_EV_policy_id": ignore,
        "added_exact_inheritance_rows": len(added),
        "confidence_scope": "Finite input law is summed exactly; no Monte Carlo confidence margin is needed for stationary risk/cost. Input-model uncertainty remains. EV confidence bounds are unchanged.",
        "q_equals_epsilon_handled_with_rational_weights": True,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (out / "STATIONARY_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
