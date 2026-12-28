"""Independent qualification of the finite-storage/local-window bound."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import json, time, hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np, pandas as pd
from revised_engine import base, engine
from window_storage_bound import storage_lp, offer_windows

r = Path(__file__).resolve().parents[1]


def batch(args):
    times, loads, books, meta, phys = args
    ans = []
    for i in range(len(times)):
        z = storage_lp(times[i], loads[i], books[i], meta[i], 5, 1, phys, True)
        ans.append(
            [z["lower_kwh"], z["primal_kwh"], z["dual_gap"], z["primal_residual"]]
        )
    return np.array(ans)


def main():
    out = r / "evidence/clarity/window_bound"
    out.mkdir(parents=True, exist_ok=True)
    p = json.loads((r / "repro/window_bound_protocol.json").read_text())
    cfg = base.Config(threads=4)
    m = engine(cfg)
    m.set_num_threads(min(4, m.get_num_threads()))
    phys = m.phys_vector(cfg)
    start = time.perf_counter()
    checks = []

    def ck(name, v):
        if not bool(v):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True})

    design, held, train, test, ia = m.load_inputs(
        cfg, out, r / "private/Sito9.csv", r / "private/data.csv"
    )
    ia["telemetry_semantics"] = (
        "Measured radio-equipment electrical power in kW; assumed auxiliary demand added separately."
    )
    (out / "input_audit.json").write_text(json.dumps(ia, indent=2) + "\n")
    original = pd.read_csv(r / "evidence/revision2/tail_planning/Necessary_Bounds.csv")
    active = original.copy()
    allv = []
    summary = []
    tables = m.forecast_tables(cfg)
    sm, counts = m.survival_model(train)
    cat = m.policies()
    delta = 0.0125 / 6240
    # Independent deterministic examples: no available EV, and early EV energy
    # stranded before a long late demand interval. Ideal efficiencies simplify
    # the exact answers without changing the general model.
    ideal = phys.copy()
    ideal[2] = 1.0
    ideal[3] = 0.0
    ideal[4] = 0.0
    times = np.array([0.0, 4.0])
    profile = np.ones(24)
    book = np.full((5, 8, 2), 1e4)
    meta = np.zeros((5, 6))
    book[0, 0] = [0.0, 1.0]
    meta[0] = [0, 10, 1, 0, 0, 10]
    z = storage_lp(times, profile, book, meta, 5, 1, ideal, True)
    ck(
        "early_EV_then_gap_exact_3_over09",
        abs(z["primal_kwh"] - 3 / 0.9) < 1e-8 and z["lower_kwh"] <= 3 / 0.9,
    )
    meta[:, 2] = 0.0
    z = storage_lp(times, profile, book, meta, 5, 1, ideal, True)
    ck(
        "no_EV_exact_4_over09",
        abs(z["primal_kwh"] - 4 / 0.9) < 1e-8 and z["lower_kwh"] <= 4 / 0.9,
    )
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        for ctx in m.CONTEXTS:
            n = p["worlds_per_context"]
            b = m.make_bank(cfg, ctx, train, design, n, p["qualification_seed"])
            tail = (
                np.random.default_rng(p["tail_marker_seed"]).random(n)
                < p["tail_probability"]
            )
            b["times"][tail, 1] = 24.0
            prefix = m.oracle_requirements(
                b["times"],
                b["loads"],
                b["books"],
                b["meta"],
                1,
                5,
                cfg.power_ev_kw,
                cfg.eta_b,
                cfg.setup_h,
                cfg.speed_kmh,
            )
            jobs = [
                (
                    b["times"][a : a + 125],
                    b["loads"][a : a + 125],
                    b["books"][a : a + 125],
                    b["meta"][a : a + 125],
                    phys,
                )
                for a in range(0, n, 125)
            ]
            v = np.concatenate(list(pool.map(batch, jobs)))
            combined = np.maximum(prefix, v[:, 0])
            ck(ctx + " LP dominance in ideal optimum", (v[:, 1] >= prefix - 1e-7).all())
            ck(
                ctx + " conservative dual",
                ((v[:, 0] <= v[:, 1] + 1e-8) & (v[:, 2] >= -1e-8)).all(),
            )
            ck(ctx + " small dual gaps", v[:, 2].max() < 1e-4)
            ck(ctx + " small residuals", v[:, 3].max() < 1e-6)
            # Actual trajectories must remain inside granted windows. This
            # checks offer-window construction independently of the LP solve.
            for j in np.flatnonzero(tail)[:20]:
                rr, trace = m.episode(
                    b["times"][j, 1],
                    b["times"][j, 0],
                    b["loads"][j],
                    b["books"][j],
                    b["meta"][j],
                    64.0,
                    5,
                    1,
                    cat[0],
                    *tables,
                    sm,
                    counts,
                    phys,
                    0.25,
                    True,
                )
                for row in trace:
                    if row[2] > 1e-8:
                        i = int(row[7])
                        ws = offer_windows(
                            b["books"][j, i],
                            b["meta"][j, i],
                            1,
                            cfg.setup_h,
                            cfg.speed_kmh,
                            cfg.switch_h,
                            float(phys[9]),
                            24.0,
                        )
                        ck(
                            ctx + " actual source window " + str(j) + " " + str(row[0]),
                            any(a - 1e-8 <= row[0] < d + 1e-8 for a, d in ws),
                        )
                ck(
                    ctx + " actual feasible trace above bound " + str(j),
                    not rr[0] and combined[j] <= 64.0 + 1e-7,
                )
            old_ex = []
            new_ex = []
            for B in p["capacity_grid_kwh"]:
                k = int((combined > B + 1e-8).sum())
                lo = m.cp_lower(k, n, delta)
                mask = (
                    (active.context == ctx)
                    & (active.q_bar == 0.1)
                    & (active.arch == 1)
                    & (active.n_ev == 5)
                    & (active.capacity_kwh == B)
                )
                ck(ctx + " unique replacement " + str(B), int(mask.sum()) == 1)
                active.loc[mask, "necessary_risk_lower"] = lo
                allv.append(
                    {
                        "context": ctx,
                        "capacity_kwh": B,
                        "n_ev": 5,
                        "architecture": "Local",
                        "lp_deficit_count": k,
                        "n": n,
                        "necessary_risk_lower": lo,
                        "necessary_risk_point": k / n,
                        "one_sided_delta": delta,
                        "prefix_point_same_worlds": float((prefix > B + 1e-8).mean()),
                    }
                )
                old = original.loc[mask, "necessary_risk_lower"].iloc[0]
                if old > 0.05:
                    old_ex.append(B)
                if lo > 0.05:
                    new_ex.append(B)
            retained = pd.read_csv(
                r / "evidence/revision2/tail_planning/All_Retained_Policies.csv"
            )
            qualified = retained[
                (retained.context == ctx)
                & (retained.q_bar == 0.1)
                & (retained.arch == 1)
                & (retained.n_ev == 5)
                & retained.qualified
            ]
            first = float(qualified.capacity_kwh.min())
            ck(
                ctx + " no conflict with qualified local design",
                max(new_ex, default=0) < first,
            )
            summary.append(
                {
                    "context": ctx,
                    "superseded_prefix_exclusion_through_kwh": max(old_ex, default=0),
                    "window_exclusion_through_kwh": max(new_ex, default=0),
                    "first_qualified_local_kwh": first,
                    "tail_mean_gain_kwh": float((combined - prefix)[tail].mean()),
                    "tail_max_gain_kwh": float((combined - prefix)[tail].max()),
                    "max_dual_gap_kwh": float(v[:, 2].max()),
                    "tail_worlds": int(tail.sum()),
                }
            )
            pd.DataFrame(
                {
                    "prefix_kwh": prefix,
                    "window_dual_kwh": v[:, 0],
                    "combined_kwh": combined,
                    "is_24h": tail,
                    "lp_primal_kwh": v[:, 1],
                    "dual_gap_kwh": v[:, 2],
                }
            ).to_csv(out / f"World_Values_{ctx}.csv", index=False)
            pd.DataFrame(summary).to_csv(out / "Window_Bound_Summary.csv", index=False)
            pd.DataFrame(allv).to_csv(out / "Window_Bound_Risks.csv", index=False)
            print("WINDOW", ctx, summary[-1], flush=True)
    active.to_csv(out / "Necessary_Bounds_Active.csv", index=False)
    count = int(
        ((original.q_bar == 0.1) & (original.arch == 1) & (original.n_ev == 5)).sum()
    )
    ck("96 oracle tests replaced", count == 96)
    ck("unchanged test-family size", len(active) == len(original) == 6240)
    audit = {
        "all_passed": True,
        "protocol": p,
        "checks": checks,
        "checks_count": len(checks),
        "lp_worlds": 4 * p["worlds_per_context"],
        "replacement_oracle_tests": count,
        "retained_oracle_tests": 6240 - count,
        "one_sided_oracle_delta": delta,
        "family_budget": 0.025 + 0.0125 + 6240 * delta,
        "independent_new_lower_bounds": True,
        "policy_risk_cost_tests_reused_unchanged": True,
        "elapsed_seconds": time.perf_counter() - start,
        "universal_algorithmic_novelty_claim": False,
        "original_engine_sha256": hashlib.sha256(
            (r / "repro/revised_engine.py").read_bytes()
        ).hexdigest(),
    }
    (out / "WINDOW_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("WINDOW COMPLETE", audit["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
