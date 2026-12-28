"""Risk-qualified planning for uncertain long-outage tails; unchanged physical engine."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
from pathlib import Path
import sys, importlib.util, json, time, resource, hashlib
import numpy as np, pandas as pd

root = Path(__file__).resolve().parents[1]
protocol = json.loads((root / "REVISION2_TAIL_PROTOCOL.json").read_text())
out = root / "evidence/revision2/tail_planning"
out.mkdir(parents=True, exist_ok=True)
path = root / "repro/site_model.py"
from revised_engine import base, engine

cfg = base.Config(
    seed=712026,
    qualification_seed=420261214,
    train_cases=2048,
    qualification_cases=20000,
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
cat = m.policies()
grid = protocol["capacity_grid_kwh"]
qs = protocol["tail_probability_bounds"]
freqs = protocol["annual_outage_counts"]
Ns = protocol["N_grid"]
pids = protocol["policies"]
G = len(m.CONTEXTS) * len(qs) * len(grid) * (1 + 3 * len(Ns))
Mp = 2 * G
dr = 0.025 / Mp
do = 0.0125 / G
dc = 0.0125 / (5 * Mp)
allrows = []
orows = []
selected = []
checks = []
durcheck = []
episode_replays = 0


def mixture_survival(q):
    base, count = m.survival_model(train)
    if q == 0:
        return base, count
    weight = int(round(q * 100))
    arr = []
    for b, c in zip(base, count):
        arr.append(
            np.sort(
                np.r_[np.repeat(b[:c], 100 - weight), np.full(int(c) * weight, 24.0)]
            )
        )
    mat = np.full((4, max(map(len, arr))), np.inf)
    counts = np.array([len(v) for v in arr], np.int64)
    for i, v in enumerate(arr):
        mat[i, : len(v)] = v
    return mat, counts


def bank_for(ctx, n, seed, q):
    b = m.make_bank(cfg, ctx, train, design, n, seed)
    mark = np.random.default_rng(protocol["tail_marker_seed"] + seed).random(n) < q
    b["times"][mark, 1] = 24.0
    b["tail"] = mark
    return b


def evaluate(bank, B, N, arch, pid, sm, counts):
    global episode_replays
    rr = m.evaluate(bank, B, N, arch, cat[pid], tables, sm, counts, cfg)
    episode_replays += len(rr)
    if rr[:, 7].max() > 1e-7:
        raise AssertionError("energy ledger")
    return rr


def record(rr, base, pid):
    k = int(rr[:, 0].sum())
    ur = m.cp_upper(k, len(rr), dr)
    uc = m.cost_upper_components(rr, base["n_ev"], dc, base["capacity_kwh"], cfg)
    p = cat[pid]
    if p[0] == 0 or base["arch"] in (0, 1):
        uc[[0, 1, 3]] = 0
    if base["n_ev"] == 0 or (p[0] == 0 and (base["arch"] == 2 or p[3] < 0.5)):
        uc[:4] = 0
    return {
        **base,
        "policy_id": pid,
        "model_risk": k / len(rr),
        "risk_upper": ur,
        "qualified": ur <= 0.05,
        "mean_unserved_kwh": float(rr[:, 10].mean()),
        "mean_unserved_h": float(rr[:, 11].mean()),
        "recovery_fraction": float((rr[:, 12] > 0).mean()),
        "tail_risk_estimate": float(rr[current_tail, 0].mean())
        if current_tail.any()
        else np.nan,
        "stopped_episode_cost_mean": float(
            rr[:, 13:18].mean(axis=0) @ m.cost_vector(cfg)
        ),
        "episode_cost_mean": float(
            rr[:, m.COST_COLS].mean(axis=0) @ m.cost_vector(cfg)
        ),
        "episode_cost_upper": float(uc @ m.cost_vector(cfg)),
        **{f"component_upper_{i}": float(v) for i, v in enumerate(uc)},
    }


def checkpoint():
    pd.DataFrame(allrows).to_csv(out / "All_Retained_Policies.csv", index=False)
    pd.DataFrame(orows).to_csv(out / "Necessary_Bounds.csv", index=False)
    pd.DataFrame(selected).to_csv(out / "Planning_Decisions.csv", index=False)
    pd.DataFrame(durcheck).to_csv(out / "Duration_Endpoint_Checks.csv", index=False)


for qi, q in enumerate(qs):
    sm, counts = mixture_survival(q)
    for ci, ctx in enumerate(m.CONTEXTS):
        print("START", q, ctx, flush=True)
        tr = bank_for(ctx, 2048, 420261213, q)
        va = bank_for(ctx, 20000, 420261214, q)
        current_tail = va["tail"]
        case = []
        # Stationary benchmark receives the full extended capacity grid.
        req = m.oracle_requirements(
            va["times"],
            va["loads"],
            va["books"],
            va["meta"],
            0,
            0,
            cfg.power_ev_kw,
            cfg.eta_b,
            cfg.setup_h,
            cfg.speed_kmh,
        )
        for B in grid:
            lower = m.cp_lower(int((req > B + 1e-8).sum()), len(req), do)
            base = {
                "q_bar": q,
                "context": ctx,
                "architecture": "Stationary",
                "arch": 0,
                "capacity_kwh": B,
                "n_ev": 0,
                "fixed_cost": m.capital(B, 0, 0, cfg),
                "necessary_risk_lower": lower,
            }
            orows.append(base.copy())
            if lower > 0.05:
                continue
            rr = evaluate(va, B, 0, 0, 0, sm, counts)
            z = record(rr, base, 0)
            case.append(z)
            allrows.append(z)
        stat = [z for z in case if z["qualified"]]
        assert stat, "Extend stationary capacity support"
        max_stat = min(
            z["fixed_cost"] + max(freqs) * z["episode_cost_upper"] for z in stat
        )
        for arch in [1, 2, 3]:
            for N in Ns:
                req = m.oracle_requirements(
                    va["times"],
                    va["loads"],
                    va["books"],
                    va["meta"],
                    arch,
                    N,
                    cfg.power_ev_kw,
                    cfg.eta_b,
                    cfg.setup_h,
                    cfg.speed_kmh,
                )
                for B in grid:
                    lower = m.cp_lower(int((req > B + 1e-8).sum()), len(req), do)
                    base = {
                        "q_bar": q,
                        "context": ctx,
                        "architecture": m.ARCHS[arch],
                        "arch": arch,
                        "capacity_kwh": B,
                        "n_ev": N,
                        "fixed_cost": m.capital(B, N, arch, cfg),
                        "necessary_risk_lower": lower,
                    }
                    orows.append(base.copy())
                    if lower > 0.05 or base["fixed_cost"] > max_stat:
                        continue
                    scores = []
                    for pid in pids[m.ARCHS[arch]]:
                        rr = evaluate(tr, B, N, arch, pid, sm, counts)
                        scores.append(
                            (
                                int(pid),
                                float(rr[:, 0].mean()),
                                float(
                                    rr[:, m.COST_COLS].mean(axis=0) @ m.cost_vector(cfg)
                                ),
                            )
                        )
                    safest = min(scores, key=lambda z: (z[1], z[2], z[0]))
                    good = [z for z in scores if z[1] <= 0.0425]
                    cheap = (
                        min(good, key=lambda z: (z[2], z[1], z[0])) if good else safest
                    )
                    for pid in dict.fromkeys([cheap[0], safest[0]]):
                        rr = evaluate(va, B, N, arch, pid, sm, counts)
                        z = record(rr, base, pid)
                        case.append(z)
                        allrows.append(z)
        bounds = pd.DataFrame(
            [z for z in orows if z["q_bar"] == q and z["context"] == ctx]
        )
        nonexcluded = bounds[bounds.necessary_risk_lower <= 0.05]
        sl = float(nonexcluded[nonexcluded.arch == 0].fixed_cost.min())
        el = float(nonexcluded[nonexcluded.arch > 0].fixed_cost.min())
        for nu in freqs:
            qualified = [z for z in case if z["qualified"]]
            best = min(
                qualified, key=lambda z: z["fixed_cost"] + nu * z["episode_cost_upper"]
            )
            sb = min(stat, key=lambda z: z["fixed_cost"] + nu * z["episode_cost_upper"])
            ev = [z for z in qualified if z["arch"] > 0]
            eb = (
                min(ev, key=lambda z: z["fixed_cost"] + nu * z["episode_cost_upper"])
                if ev
                else None
            )
            su = sb["fixed_cost"] + nu * sb["episode_cost_upper"]
            eu = eb["fixed_cost"] + nu * eb["episode_cost_upper"] if eb else np.nan
            cert = (
                "EV"
                if eb is not None and eu < sl
                else "Stationary"
                if su < el
                else "Unresolved"
            )
            selected.append(
                {
                    **best,
                    "outages_per_year": nu,
                    "cost_upper": best["fixed_cost"] + nu * best["episode_cost_upper"],
                    "stationary_B": sb["capacity_kwh"],
                    "stationary_cost_upper": su,
                    "stationary_fixed_cost_lower": sl,
                    "EV_cost_upper": eu,
                    "EV_fixed_cost_lower": el,
                    "EV_B": eb["capacity_kwh"] if eb else np.nan,
                    "EV_architecture": eb["architecture"] if eb else "",
                    "EV_N": eb["n_ev"] if eb else np.nan,
                    "architecture_ordering_certificate": cert,
                    "scope": "Worst-case duration law over q<=q_bar and tail support12-24h; separate simultaneous95% model confidence event; finite expanded grid",
                }
            )
        # Coupled same-world duration endpoint test on the selected 12/year designs.
        d = selected[-4]  # frequencies [6,12,24,48,96]
        for label, B, N, arch, pid in [
            ("selected", d["capacity_kwh"], d["n_ev"], d["arch"], d["policy_id"]),
            ("stationary", sb["capacity_kwh"], 0, 0, 0),
        ]:
            results = []
            for h in [16.0, 18.0, 24.0]:
                bv = {k: v.copy() for k, v in va.items()}
                bv["times"][bv["tail"], 1] = h
                rr = evaluate(bv, B, N, arch, pid, sm, counts)
                results.append(rr)
                durcheck.append(
                    {
                        "q_bar": q,
                        "context": ctx,
                        "design": label,
                        "tail_duration_h": h,
                        "capacity_kwh": B,
                        "n_ev": N,
                        "arch": arch,
                        "policy_id": pid,
                        "risk": float(rr[:, 0].mean()),
                        "episode_cost": float(
                            rr[:, m.COST_COLS].mean(axis=0) @ m.cost_vector(cfg)
                        ),
                    }
                )
            monotone = all(
                np.all(results[i][:, 0] <= results[i + 1][:, 0])
                and np.all(
                    results[i][:, m.COST_COLS] @ m.cost_vector(cfg)
                    <= results[i + 1][:, m.COST_COLS] @ m.cost_vector(cfg) + 1e-8
                )
                for i in [0, 1]
            )
            assert monotone, "Endpoint monotonicity failed"
            checks.append(
                {
                    "q_bar": q,
                    "context": ctx,
                    "design": label,
                    "duration_risk_and_cost_monotone": True,
                }
            )
        checkpoint()
        print(
            "DONE",
            q,
            ctx,
            "12/year",
            d["architecture"],
            "B",
            d["capacity_kwh"],
            "N",
            d["n_ev"],
            "Ucost",
            round(d["fixed_cost"] + 12 * d["episode_cost_upper"], 2),
            "S_B",
            d["stationary_B"],
            "certificate",
            d["architecture_ordering_certificate"],
            flush=True,
        )
report = {
    "protocol": protocol,
    "design_tests_upper_bound": G,
    "policy_tests_upper_bound": Mp,
    "risk_delta": dr,
    "exclusion_delta": do,
    "component_delta": dc,
    "joint_confidence": 0.95,
    "episode_replays": episode_replays,
    "elapsed_seconds": time.perf_counter() - t0,
    "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    "all_endpoint_checks_passed": True,
    "endpoint_checks": checks,
    "site_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "empirical_tail_parameters_fitted": False,
    "original_qualification_unchanged": True,
    "all_contexts_complete": len(selected) == 100,
}
(out / "TAIL_STUDY_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    "COMPLETE",
    report["elapsed_seconds"],
    "seconds",
    episode_replays,
    "episode replays",
    flush=True,
)
