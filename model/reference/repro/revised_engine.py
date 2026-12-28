"""Restoration-horizon resource accounting and stronger necessary bound.
No new requests after first failure; outstanding offers and natural access continue.
Frozen source and data remain unchanged. Actual unserved energy is never priced.
"""

from pathlib import Path
import sys, importlib.util, math
import numpy as np
import site_model as base

njit = base.njit
prange = base.prange
load_at = base.load_at
location = base.location
choose_request = base.choose_request
local_forecast = base.local_forecast


@njit(cache=True)
def episode_v9(
    T,
    onset,
    profile,
    bookings,
    meta,
    cap,
    n,
    arch,
    policy,
    localtab,
    awaytab,
    sm,
    counts,
    phys,
    dt,
    save_trace=False,
    request_rule=choose_request,
):
    """Exact piecewise-constant-load event integration; policies update on
    a regular decision grid. Physical events do not disclose their future time."""
    pe, pb, eta, transfer, setup, response, speed, paccept = phys[:8]
    active = -1
    sw = 0.0
    B = 0.9 * cap
    Bmax = B
    t = 0.0
    decision = 0.0
    E = meta[:n, 1].copy()
    initial = E.copy()
    requested = np.zeros(n, np.bool_)
    consent = np.full(n, -1, np.int64)
    mobile_ready = np.full(n, 1e6)
    mobile_end = np.full(n, -1.0)
    local_enabled = (arch == 1 or arch == 3) and policy[3] > 0.5
    calls_enabled = (arch == 2 or arch == 3) and policy[4] > 0.5
    # Architecture access overrides a generic catalogue row. In particular a
    # call-only architecture must request a currently present driver, rather
    # than mistakenly treating that driver as an automatically local resource.
    control_policy = policy.copy()
    control_policy[3] = 1.0 if local_enabled else 0.0
    control_policy[4] = 1.0 if calls_enabled else 0.0
    pending = -1
    reply = 1e6
    req = acc = 0.0
    evbus = disbus = chbus = demand = commith = detour_reserve_bus = 0.0
    first = 0.0
    failure = False
    first_failure = T
    unserved = 0.0
    unserved_h = 0.0
    restorations = 0.0
    was_unmet = False
    prefix = np.zeros(5)
    balance = 0.0
    iterations = 0
    rows = 0
    trace = np.empty((3000 if save_trace else 0, 10))
    for step in range(12000):
        iterations += 1
        if t >= T - 1e-10:
            break
        # Release an exhausted accepted vehicle instead of charging standby
        # time until its originally promised deadline. Its return-drive reserve
        # was already set aside at acceptance, so early return is feasible.
        for i in range(n):
            if mobile_ready[i] < 1e5 and E[i] <= 1e-9 and mobile_end[i] > t:
                mobile_end[i] = t
        # Consent becomes visible at presence, or after a remote reply.
        if local_enabled:
            for i in range(n):
                dist, moving, nm, bk = location(t, bookings[i], meta[i, 4], speed)
                if bk >= 0 and consent[i] < 0:
                    consent[i] = int(meta[i, 2])
        if pending >= 0 and t >= reply - 1e-10:
            i = pending
            consent[i] = int(meta[i, 2])
            pending = -1
            reply = 1e6
            dist, moving, nm, bk = location(t, bookings[i], meta[i, 4], speed)
            r = t + dist / speed + setup
            end = nm - dist / speed
            if phys[8] > 0:
                end = min(end, r + phys[8])  # explicitly declared stress cap only
            detour = 2 * dist * phys[9]
            if (
                consent[i] == 1
                and not moving
                and E[i] > detour + 1e-9
                and end > r + transfer
            ):
                E[i] -= detour
                detour_reserve_bus += detour
                mobile_ready[i] = r
                mobile_end[i] = end
                acc += 1
        # Observed battery energy and currently available EVs drive every action.
        if t >= decision - 1e-10:
            if calls_enabled and not failure:
                i = request_rule(
                    t,
                    B,
                    Bmax,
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
                    control_policy,
                    localtab,
                    awaytab,
                    sm,
                    counts,
                    phys,
                )
                if i >= 0:
                    requested[i] = True
                    pending = i
                    reply = t + max(1e-8, meta[i, 3])
                    req += 1
                    if req == 1:
                        first = t
            decision = t + dt
        ready = np.full(n, 1e6)
        end = np.full(n, -1.0)
        forecast = np.full(n, 1e6)
        for i in range(n):
            if mobile_end[i] > t + 1e-10:
                ready[i] = mobile_ready[i]
                end[i] = mobile_end[i]
                forecast[i] = end[i]
            elif local_enabled and consent[i] == 1:
                dist, moving, nm, bk = location(t, bookings[i], meta[i, 4], speed)
                if bk >= 0:
                    a = bookings[i, bk, 0]
                    ready[i] = max(0.0, a) + setup
                    end[i] = nm
                    forecast[i] = local_forecast(
                        t, onset, a, int(meta[i, 0]), int(policy[2]), localtab
                    )
        valid = (
            active >= 0
            and E[active] > 1e-9
            and ready[active] <= t + 1e-10
            and end[active] > t + 1e-10
        )
        if not valid:
            chosen = -1
            score = 1e20
            for i in range(n):
                if E[i] > 1e-9 and ready[i] <= t + 1e-10 and end[i] > t + 1e-10:
                    value = forecast[i] if int(policy[5]) == 0 else -E[i]
                    if value < score:
                        score = value
                        chosen = i
            if chosen != active:
                active = chosen
                sw = t + transfer if chosen >= 0 else t
        p = load_at(profile, onset, t)
        evp = 0.0
        if active >= 0 and sw <= t + 1e-10:
            evp = min(pe, p + (pb if B < Bmax - 1e-9 else 0.0))
        needed = max(0.0, p - evp)
        bp = min(needed, pb) if B > 1e-9 else 0.0
        charge = max(0.0, evp - p)
        shortfall = max(0.0, needed - bp)
        if shortfall > 1e-9 and not failure:
            failure = True
            first_failure = t
            prefix = np.array([req, acc, evbus, commith, max(0.0, Bmax - B) / eta])
        if was_unmet and shortfall <= 1e-9:
            restorations += 1
        was_unmet = shortfall > 1e-9
        stop = min(T, decision)
        quarter = (math.floor((onset + t) * 4.0 + 1e-9) + 1) / 4.0 - onset
        stop = min(stop, quarter)
        if pending >= 0 and reply > t + 1e-10:
            stop = min(stop, reply)
        if sw > t + 1e-10:
            stop = min(stop, sw)
        for i in range(n):
            if ready[i] > t + 1e-10 and ready[i] < 1e5:
                stop = min(stop, ready[i])
            if end[i] > t + 1e-10:
                stop = min(stop, end[i])
            if local_enabled:
                for k in range(bookings.shape[1]):
                    a, d = bookings[i, k, 0], bookings[i, k, 1]
                    if a > t + 1e-10:
                        stop = min(stop, a)
                    if d > t + 1e-10:
                        stop = min(stop, d)
        if bp > 1e-9:
            stop = min(stop, t + B * eta / bp)
        if charge > 1e-9:
            stop = min(stop, t + (Bmax - B) / (eta * charge))
        if evp > 1e-9:
            stop = min(stop, t + E[active] / evp)
        span = stop - t
        if span < 1e-11:
            t += 1e-9
            B = 0.0 if B < 1e-8 else B
            continue
        if save_trace and rows < len(trace):
            trace[rows] = np.array(
                [t, B, evp, bp, p, req, acc, float(active), np.sum(E), sw]
            )
            rows += 1
        for i in range(n):
            if mobile_ready[i] < 1e5 and mobile_end[i] > t:
                # Committed from accepted reply through grid/failure, including travel/prep.
                commith += min(span, max(0.0, mobile_end[i] - t))
        old = B
        B = min(Bmax, max(0.0, B + eta * charge * span - bp * span / eta))
        balance = max(balance, abs((B - old) - (eta * charge - bp / eta) * span))
        if evp > 0:
            E[active] = max(0.0, E[active] - evp * span)
        evbus += evp * span
        disbus += bp * span
        chbus += charge * span
        demand += p * span
        unserved += shortfall * span
        unserved_h += span if shortfall > 1e-9 else 0.0
        t = stop
    else:
        raise RuntimeError("Physical integrator exhausted event limit")
    # Resources are accounted through grid restoration; first-failure metrics remain separate.
    balance = max(
        balance,
        abs(disbus + evbus + unserved - chbus - demand),
        abs(np.sum(initial - E) - evbus - detour_reserve_bus),
    )
    grid_refill = max(0.0, Bmax - B) / eta
    if not failure:
        prefix = np.array([req, acc, evbus, commith, grid_refill])
    metrics = np.array(
        [
            1.0 if failure else 0.0,
            first_failure,
            req,
            acc,
            evbus,
            commith,
            first if req else -1.0,
            balance,
            float(iterations),
            grid_refill,
            unserved,
            unserved_h,
            float(restorations),
            prefix[0],
            prefix[1],
            prefix[2],
            prefix[3],
            prefix[4],
        ]
    )
    if save_trace and rows < len(trace):
        trace[rows] = np.array(
            [
                t,
                B,
                0.0,
                0.0,
                load_at(profile, onset, t),
                req,
                acc,
                float(active),
                np.sum(E),
                sw,
            ]
        )
        rows += 1
    return metrics, trace[:rows]


@njit(cache=True, parallel=True)
def replay_v9(
    times,
    loads,
    books,
    meta,
    cap,
    n,
    arch,
    policy,
    localtab,
    awaytab,
    sm,
    counts,
    phys,
    dt,
):
    result = np.empty((len(times), 18))
    for j in prange(len(times)):
        result[j], _ = episode_v9(
            times[j, 1],
            times[j, 0],
            loads[j],
            books[j],
            meta[j],
            cap,
            n,
            arch,
            policy,
            localtab,
            awaytab,
            sm,
            counts,
            phys,
            dt,
            False,
        )
    return result


@njit(cache=True)
def optimistic_ready(book, meta, arch, setup, speed, transfer, traction_bus):
    local = 1e6
    remote = 1e6
    pledge = meta[1]
    delay = meta[3]
    radius = meta[4]
    if meta[2] < 0.5 or pledge <= 1e-9:
        return 1e6
    for k in range(book.shape[0]):
        a, d = book[k]
        if a >= 1e3:
            break
        if d <= 0:
            continue
        r = max(0.0, a) + setup + transfer
        if d > r:
            local = min(local, r)
        reply = max(0.0, a, delay)
        r = reply + setup + transfer
        if d > r:
            remote = min(remote, r)
    previous = -72.0
    for k in range(book.shape[0] + 1):
        a = min(96.0, book[k, 0]) if k < book.shape[0] else 96.0
        if a > previous:
            peak = min(radius, speed * (a - previous) / 2.0)
            idle_start = previous + peak / speed
            idle_end = a - peak / speed
            reply = max(0.0, delay, idle_start)
            r = reply + peak / speed + setup + transfer
            end = idle_end - peak / speed
            if reply < idle_end and end > r and pledge > 2 * peak * traction_bus + 1e-9:
                remote = min(remote, r)
        if k >= book.shape[0] or book[k, 0] >= 96.0:
            break
        previous = max(previous, book[k, 1])
    return (
        local
        if arch == 1
        else remote
        if arch == 2
        else min(local, remote)
        if arch == 3
        else 1e6
    )


@njit(cache=True, parallel=True)
def tight_oracle(
    times, loads, books, meta, arch, n, pe, eta, setup, speed, transfer, traction_bus
):
    ans = np.empty(len(times))
    for j in prange(len(times)):
        T = times[j, 1]
        onset = times[j, 0]
        R = np.full(n, 1e6)
        used = np.zeros(n, np.bool_)
        for i in range(n):
            R[i] = optimistic_ready(
                books[j, i], meta[j, i], arch, setup, speed, transfer, traction_bus
            )
        t = 0.0
        pool = 0.0
        output = 0.0
        demand = 0.0
        required = 0.0
        for step in range(2000):
            if t >= T - 1e-10:
                break
            for i in range(n):
                if not used[i] and R[i] <= t + 1e-10:
                    pool += meta[j, i, 1]
                    used[i] = True
            rate = pe if pool > 1e-9 else 0.0
            stop = min(T, (math.floor((onset + t) * 4.0 + 1e-9) + 1) / 4.0 - onset)
            for i in range(n):
                if not used[i] and R[i] > t + 1e-10:
                    stop = min(stop, R[i])
            if rate > 0:
                stop = min(stop, t + pool / rate)
            if stop <= t + 1e-11:
                t += 1e-9
                continue
            span = stop - t
            demand += load_at(loads[j], onset, t) * span
            output += rate * span
            pool = max(0.0, pool - rate * span)
            t = stop
            required = max(required, demand - output)
        else:
            raise RuntimeError("Fluid bound exceeded event limit")
        ans[j] = max(0.0, required) / (0.9 * eta)
    return ans


def engine(cfg):
    base.episode = episode_v9
    base.replay = replay_v9

    def bound(*args):
        return tight_oracle(*args, cfg.switch_h, cfg.traction_kwh_km * base.EV_ETA)

    base.oracle_requirements = bound
    return base
