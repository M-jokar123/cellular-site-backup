"""Exhaustive same-information reference on a declared finite two-EV problem.

The physical integrator is generated directly from episode_v9, replacing only
its request-decision hook. No energy or cost equation is changed. All latent
worlds are summed exactly, rather than sampled. This is a reduced reference,
not an exact solver for the full uncertain-mobility model.
"""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import inspect, json, hashlib, time, itertools
import numpy as np, pandas as pd
from scipy.optimize import linprog
from numba import njit, prange
import revised_engine as re

r = Path(__file__).resolve().parents[1]
out = r / "evidence/final_review/exact"
out.mkdir(parents=True, exist_ok=True)
protocol = json.loads((r / "repro/final_review_protocol.json").read_text())[
    "exact_reference"
]
cfg = re.base.Config(threads=4)
m = re.engine(cfg)
m.set_num_threads(min(4, m.get_num_threads()))


@njit
def tree_request(
    t,
    B,
    cap,
    onset,
    profile,
    meta,
    bookings,
    E,
    requested,
    consent,
    pending,
    mobile_ready,
    mobile_end,
    active,
    sw,
    n,
    policy,
    localtab,
    awaytab,
    sm,
    counts,
    phys,
):
    if pending >= 0:
        return -1
    first = int(policy[7])
    second = 1 - first
    if not requested[first]:
        return first if t >= policy[8] - 1e-9 else -1
    if requested[second] or consent[first] < 0:
        return -1
    due = policy[9] if consent[first] == 1 else policy[10]
    return second if t >= due - 1e-9 else -1


tree_episode = re.episode_v9
dur = np.array(protocol["durations_h"])
dp = np.array(protocol["duration_probabilities"])
dt = protocol["request_interval_h"]
worlds = [(T, a, b) for T in dur for a, b in itertools.product([0, 1], repeat=2)]
weights = np.repeat(dp / 4, 4)
assert abs(weights.sum() - 1) < 1e-12
times = np.array([[0.0, w[0]] for w in worlds])
loads = np.full((len(worlds), 24), protocol["load_kw"])
books = np.full((len(worlds), 2, 8, 2), 1e4)
meta = np.zeros((len(worlds), 2, 6))
for j, (_, a, b) in enumerate(worlds):
    meta[j, :, 1] = protocol["pledges_bus_kwh"]
    meta[j, :, 2] = [a, b]
    meta[j, :, 3] = protocol["reply_h"]
    meta[j, :, 5] = protocol["pledges_bus_kwh"]
local = np.full((3, 96, 97, 2), 24.0)
away = np.full((3, 96, 2), 24.0)
sm = np.tile(np.repeat(dur, np.rint(dp * 100).astype(int)), (4, 1))
counts = np.full(4, sm.shape[1], dtype=np.int64)
phys = m.phys_vector(cfg)
prices = m.cost_vector(cfg)


@njit(parallel=True)
def all_trees(
    candidates,
    cap,
    times,
    loads,
    books,
    meta,
    weights,
    local,
    away,
    sm,
    counts,
    phys,
    prices,
    dt,
):
    ans = np.zeros((len(candidates), 4))
    for k in prange(len(candidates)):
        for j in range(len(times)):
            a, _ = tree_episode(
                times[j, 1],
                0.0,
                loads[j],
                books[j],
                meta[j],
                cap,
                2,
                2,
                candidates[k],
                local,
                away,
                sm,
                counts,
                phys,
                dt,
                False,
                tree_request,
            )
            cost = (
                a[2] * prices[0]
                + a[3] * prices[1]
                + a[4] * prices[2]
                + a[5] * prices[3]
                + a[9] * prices[4]
            )
            ans[k, 0] += weights[j] * a[0]
            ans[k, 1] += weights[j] * cost
            ans[k, 2] += weights[j] * a[2]
            ans[k, 3] = max(ans[k, 3], a[7])
    return ans


def candidates(cap):
    # A first request at/after battery exhaustion is forbidden by the operating
    # convention; it is equivalent to never requesting. No earlier observation
    # besides survival is available, so the first decision is a fixed timer.
    first_times = np.arange(
        0.0, min(dur.max(), 0.9 * cap * cfg.eta_b / protocol["load_kw"]) - 1e-10, dt
    )
    rows = []
    for i in [0, 1]:
        for t in first_times:
            seconds = np.r_[
                np.arange(t + protocol["reply_h"], dur.max() - 1e-10, dt), 100.0
            ]
            for yes, no in itertools.product(seconds, repeat=2):
                rows.append([0, 0, 0, 0, 1, 0, 1, i, t, yes, no])
    rows.append([0, 0, 0, 0, 1, 0, 1, 0, 100, 100, 100])
    return np.array(rows, float)


def pair_min(risk, cost, eps):
    best = float(np.min(cost[risk <= eps + 1e-12], initial=np.inf))
    pair = None
    # At most two pure trees are needed. Only Pareto-efficient trees matter.
    order = np.lexsort((cost, risk))
    ids = []
    last = np.inf
    for i in order:
        if cost[i] < last - 1e-10:
            ids.append(i)
            last = cost[i]
    for i in ids:
        for j in ids:
            if risk[i] < eps - 1e-12 and risk[j] > eps + 1e-12:
                w = (risk[j] - eps) / (risk[j] - risk[i])
                v = w * cost[i] + (1 - w) * cost[j]
                if v < best:
                    best = v
                    pair = (int(i), int(j), float(w))
    return best, pair


start = time.perf_counter()
summary = []
checks = []
cat = m.policies()
catrows = []
for cap in protocol["capacities_kwh"]:
    cs = candidates(cap)
    v = all_trees(
        cs,
        cap,
        times,
        loads,
        books,
        meta,
        weights,
        local,
        away,
        sm,
        counts,
        phys,
        prices,
        dt,
    )
    assert v[:, 3].max() < 1e-7
    ids = np.flatnonzero(v[:, 0] <= 0.05 + 1e-12)
    bid = int(ids[np.argmin(v[ids, 1])]) if len(ids) else -1
    sol = linprog(
        v[:, 1],
        A_ub=[v[:, 0]],
        b_ub=[0.05],
        A_eq=[np.ones(len(v))],
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    pair, ps = pair_min(v[:, 0], v[:, 1], 0.05)
    assert (not sol.success and not np.isfinite(pair)) or (
        sol.success and abs(sol.fun - pair) < 1e-7
    )
    # Compare the production catalogue on exactly the same finite worlds.
    cv = []
    for pid, p in enumerate(cat):
        rr = m.evaluate(
            {"times": times, "loads": loads, "books": books, "meta": meta},
            cap,
            2,
            2,
            p,
            (local, away),
            sm,
            counts,
            cfg,
        )
        risk = weights @ rr[:, 0]
        cost = weights @ (rr[:, m.COST_COLS] @ prices)
        calls = weights @ rr[:, 2]
        cv.append((risk, cost, calls))
        catrows.append(
            {
                "capacity_kwh": cap,
                "policy_id": pid,
                "method_id": int(p[0]),
                "risk": risk,
                "episode_cost_eur": cost,
                "requests": calls,
            }
        )
        # Every production policy has an equivalent observation tree in this
        # reduced problem; exhaustive optimum cannot exceed a feasible one.
        if risk <= 0.05 + 1e-12:
            assert bid >= 0 and v[bid, 1] <= cost + 1e-7
    cv = np.array(cv)
    feas = np.flatnonzero(cv[:, 0] <= 0.05 + 1e-12)
    cid = int(feas[np.argmin(cv[feas, 1])]) if len(feas) else -1
    # Selected trees use precisely the original integrator body. Also verify
    # a no-call tree against the unchanged production never-call policy.
    no = m.evaluate(
        {"times": times, "loads": loads, "books": books, "meta": meta},
        cap,
        2,
        2,
        cat[0],
        (local, away),
        sm,
        counts,
        cfg,
    )
    assert np.allclose(
        v[-1, :3],
        [
            weights @ no[:, 0],
            weights @ (no[:, m.COST_COLS] @ prices),
            weights @ no[:, 2],
        ],
        atol=1e-9,
    )
    det = v[bid, 1] if bid >= 0 else np.nan
    cc = cv[cid, 1] if cid >= 0 else np.nan
    fixed = m.capital(cap, 2, 2, cfg)
    summary.append(
        {
            "capacity_kwh": cap,
            "enumerated_trees": len(cs),
            "deterministic_optimum_episode_eur": det,
            "deterministic_optimum_risk": v[bid, 0] if bid >= 0 else np.nan,
            "deterministic_tree": cs[bid, 7:].tolist() if bid >= 0 else [],
            "randomized_optimum_episode_eur": sol.fun if sol.success else np.nan,
            "randomized_support": int(np.sum(sol.x > 1e-8)) if sol.success else 0,
            "catalogue_episode_eur": cc,
            "catalogue_risk": cv[cid, 0] if cid >= 0 else np.nan,
            "catalogue_policy_id": cid,
            "catalogue_excess_percent": 100 * (cc / det - 1)
            if bid >= 0 and cid >= 0
            else np.nan,
            "deterministic_annual_eur": fixed + 12 * det,
            "catalogue_annual_eur": fixed + 12 * cc,
            "lp_pair_check": True,
            "ledger_max": float(v[:, 3].max()),
        }
    )
    pd.DataFrame(
        np.c_[cs[:, 7:], v[:, :3]],
        columns=[
            "first_ev",
            "first_h",
            "second_after_yes_h",
            "second_after_no_h",
            "risk",
            "episode_cost_eur",
            "requests",
        ],
    ).to_csv(out / f"All_Trees_B{cap:g}.csv", index=False)
    print("Exact B", cap, "trees", len(cs), "det", det, "catalogue", cc, flush=True)
pd.DataFrame(summary).to_csv(out / "Exact_Reference_Summary.csv", index=False)
pd.DataFrame(catrows).to_csv(out / "Catalogue_Exact_Values.csv", index=False)
audit = {
    "all_passed": True,
    "protocol": protocol,
    "worlds": len(worlds),
    "world_probability_sum": float(weights.sum()),
    "exact_expectations_not_monte_carlo": True,
    "enumeration_scope": "All deterministic grid-adapted request trees in the declared two-EV reduction, with fixed automatic source control",
    "lp_scope": "Exact finite-law optimum over pre-outage randomizations of enumerated trees; at most two supports",
    "checks": [
        "energy ledgers",
        "never-call production equivalence at each capacity",
        "exhaustive optimum <= every feasible catalogue policy",
        "LP = independent exhaustive Pareto pair mixtures",
    ],
    "physical_source_sha256": hashlib.sha256(
        inspect.getsource(re.episode_v9.py_func).encode()
    ).hexdigest(),
    "elapsed_seconds": time.perf_counter() - start,
    "no_full_model_optimality_claim": True,
}
(out / "EXACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
print("EXACT COMPLETE", audit["elapsed_seconds"], flush=True)
