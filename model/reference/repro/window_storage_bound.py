"""Necessary reserve from optimistic EV windows and finite stationary storage.

This is a linear relaxation, not an implementable dispatch policy. It grants
future information, fractional port sharing and all feasible request windows.
Only initial EV pledges, available windows, port power and storage physics
remain. A residual-penalized Lagrangian value is a conservative lower bound.
"""

from pathlib import Path
import math, warnings
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from revised_engine import base


def offer_windows(book, meta, arch, setup, speed, transfer, traction_bus, T):
    if meta[2] < 0.5 or meta[1] <= 1e-9:
        return []
    windows = []
    delay = float(meta[3])
    radius = float(meta[4])
    pledge = float(meta[1])

    def add(a, b):
        a = max(0.0, a)
        b = min(T, b)
        if b > a + 1e-10:
            windows.append((a, b))

    for a, d in book:
        if a >= 1e3:
            break
        if d <= 0:
            continue
        if arch in (1, 3):
            add(max(0.0, a) + setup + transfer, d)
        if arch in (2, 3):
            add(max(0.0, a, delay) + setup + transfer, d)
    if arch in (2, 3):
        previous = -72.0
        for k in range(len(book) + 1):
            a = min(96.0, book[k, 0]) if k < len(book) else 96.0
            if a > previous:
                peak = min(radius, speed * (a - previous) / 2.0)
                idle_start = previous + peak / speed
                idle_end = a - peak / speed
                reply = max(0.0, delay, idle_start)
                ready = reply + peak / speed + setup + transfer
                end = idle_end - peak / speed
                if reply < idle_end and pledge > 2 * peak * traction_bus + 1e-9:
                    add(ready, end)
            if k >= len(book) or book[k, 0] >= 96.0:
                break
            previous = max(previous, book[k, 1])
    windows.sort()
    merged = []
    for a, b in windows:
        if merged and a <= merged[-1][1] + 1e-10:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def storage_lp(times, profile, books, meta, n, arch, phys, return_details=False):
    onset, T = map(float, times)
    pe, pb, eta, transfer, setup, response, speed = map(float, phys[:7])
    windows = [
        offer_windows(
            books[i], meta[i], arch, setup, speed, transfer, float(phys[9]), T
        )
        for i in range(n)
    ]
    points = [0.0, T]
    k = math.floor(onset * 4.0 + 1e-9) + 1
    while k / 4.0 - onset < T - 1e-10:
        points.append(k / 4.0 - onset)
        k += 1
    for ws in windows:
        for a, b in ws:
            points.extend([a, b])
    points = np.unique(points)
    span = np.diff(points)
    mid = (points[:-1] + points[1:]) / 2
    power = np.array([base.load_at(profile, onset, float(t)) for t in mid])
    K = len(span)
    assert np.all(power <= pb + 1e-9), (
        "A stationary-feasible box requires site power <= battery rating"
    )
    cap_safe = float(math.ceil(float(power @ span) / (0.9 * eta)) + 1)
    # x = [nameplate capacity, internal inventory at all boundaries,
    #      charging powers, discharging powers, eligible EV powers].
    ie = 1
    ic = ie + K + 1
    idc = ic + K
    iu = idc + K
    slots = []
    for i, ws in enumerate(windows):
        for k, t in enumerate(mid):
            if any(a <= t < b for a, b in ws):
                slots.append((i, k))
    nv = iu + len(slots)
    c = np.zeros(nv)
    c[0] = 1.0
    Aeq = lil_matrix((1 + 2 * K, nv))
    beq = np.zeros(1 + 2 * K)
    Aeq[0, ie] = 1.0
    Aeq[0, 0] = -0.9
    for k, h in enumerate(span):
        Aeq[1 + k, ie + k + 1] = 1.0
        Aeq[1 + k, ie + k] = -1.0
        Aeq[1 + k, ic + k] = -eta * h
        Aeq[1 + k, idc + k] = h / eta
        Aeq[1 + K + k, ic + k] = -1.0
        Aeq[1 + K + k, idc + k] = 1.0
        beq[1 + K + k] = power[k]
    Aub = lil_matrix((K + 1 + n + K, nv))
    bub = np.zeros(K + 1 + n + K)
    for k in range(K + 1):
        Aub[k, ie + k] = 1.0
        Aub[k, 0] = -0.9
    for i in range(n):
        bub[K + 1 + i] = meta[i, 1]
    bub[K + 1 + n :] = pe
    for j, (i, k) in enumerate(slots):
        Aeq[1 + K + k, iu + j] = 1.0
        Aub[K + 1 + i, iu + j] = span[k]
        Aub[K + 1 + n + k, iu + j] = 1.0
    Aeq = Aeq.tocsr()
    Aub = Aub.tocsr()
    M = np.r_[
        cap_safe, np.full(K + 1, cap_safe), np.full(2 * K, pb), np.full(len(slots), pe)
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        sol = linprog(
            c,
            A_ub=Aub,
            b_ub=bub,
            A_eq=Aeq,
            b_eq=beq,
            bounds=np.c_[np.zeros(nv), M],
            method="highs",
            options={
                "threads": 1,
                "dual_feasibility_tolerance": 1e-8,
                "primal_feasibility_tolerance": 1e-8,
            },
        )
    if not sol.success:
        raise RuntimeError("Necessary relaxation failed: " + sol.message)
    lam = sol.eqlin.marginals
    mu = np.minimum(sol.ineqlin.marginals, 0.0)
    residual = c - Aeq.T @ lam - Aub.T @ mu
    # Any lambda and nonpositive mu give a Lagrangian lower bound when each
    # x_j is in [0,M_j]. Penalize stationarity residuals instead of trusting
    # a nominal primal objective as an exclusion certificate.
    eps = np.finfo(float).eps
    nnz = np.diff(Aeq.tocsc().indptr) + np.diff(Aub.tocsc().indptr)
    gam = (2 * nnz + 16) * eps
    error = gam * (1.0 + abs(Aeq).T @ abs(lam) + abs(Aub).T @ abs(mu))
    rl = residual - error
    obj = float(beq @ lam + bub @ mu)
    objerr = (
        (2 * (len(beq) + len(bub)) + 16)
        * eps
        * (1.0 + abs(beq) @ abs(lam) + abs(bub) @ abs(mu))
    )
    penalty = np.minimum(rl, 0.0) * M
    lower = (
        obj
        - objerr
        + float(penalty.sum())
        - (2 * nv + 16) * eps * (1.0 + abs(penalty).sum())
        - 1e-6
    )
    lower = max(0.0, float(np.nextafter(lower, -np.inf)))
    detail = {
        "lower_kwh": lower,
        "primal_kwh": float(sol.fun),
        "dual_gap": float(sol.fun - lower),
        "variables": nv,
        "segments": K,
        "primal_residual": float(
            max(np.max(abs(Aeq @ sol.x - beq)), np.max(Aub @ sol.x - bub), 0.0)
        ),
        "windows": windows,
    }
    assert lower <= sol.fun + 1e-7 and detail["primal_residual"] < 1e-6
    return detail if return_details else lower
