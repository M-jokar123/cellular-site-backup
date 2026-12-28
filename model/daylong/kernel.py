"""Multisite kernel adapted from RAN V8.1. Run replay.sh. Current experiment settings are in common.py and scenario scripts, not the legacy configuration defaults."""

import os

for _key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"
import argparse, base64, hashlib, html, json, math, platform, shutil, sys, time, textwrap
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm, beta as beta_dist
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyArrowPatch
from numba import njit, prange, set_num_threads, get_num_threads

HERE = Path(__file__).resolve().parent
VERSION = "8.1.0-clarified"
CONTEXTS = ("residential", "workplace", "commercial", "mixed")
ARCHS = ("Stationary", "Local", "On-call", "Hybrid")
COLORS = ("#626E7D", "#3378A5", "#B66417", "#207C6B")
METHODS = (
    "Never call",
    "Immediate",
    "Fixed delay",
    "SoC threshold",
    "Reserve deadline",
    "Guarded lookahead",
)
EV_ETA = 0.92 * 0.95
NMAX = 10
HMAX = 24.0
WORK_W = np.array([0.20, 0.38, 0.03, 0.10, 0.02, 0.02, 0.07, 0.18])
WORK_M = np.array(
    [
        [8.23, 4.83],
        [7.67, 8.47],
        [17.60, 14.06],
        [13.75, 2.81],
        [15.72, 19.97],
        [21.13, 8.54],
        [12.33, 5.50],
        [7.65, 10.03],
    ]
)
WORK_C = np.array(
    [
        [[0.9712881, 0.1067833], [0.1067833, 3.04631808]],
        [[1.29978141, -0.23482241], [-0.23482241, 1.12172684]],
        [[5.13208749, -5.14764533], [-5.14764533, 7.19472071]],
        [[6.81292893, -0.36802233], [-0.36802233, 1.77298274]],
        [[13.36962643, -4.27822762], [-4.27822762, 5.8774549]],
        [[0.04726944, -0.04947566], [-0.04947566, 0.06546445]],
        [[1.32665871, 0.47643928], [0.47643928, 4.3962794]],
        [[1.25573887, -0.90669518], [-0.90669518, 3.43151423]],
    ]
)
WORK_L = np.linalg.cholesky(WORK_C)


@dataclass
class Config:
    seed: int = 712026
    qualification_seed: int = 91863119
    train_cases: int = 256
    qualification_cases: int = 8000
    holdout_seeds: int = 5
    bootstrap_draws: int = 1000
    risk: float = 0.05
    confidence_delta: float = 0.05
    auxiliary_kw: float = 0.45
    dt_h: float = 0.25
    eta_b: float = 0.95
    power_b_kw: float = 5.0
    power_ev_kw: float = 3.6 * 0.95
    setup_h: float = 0.5
    switch_h: float = 30 / 3600
    response_max_h: float = 0.25
    participation: float = 0.5
    radius_km: float = 10.0
    speed_kmh: float = 41.0
    traction_kwh_km: float = 0.161
    battery_eur_kwh: float = 300.0
    interface_eur: float = 500.0
    discount_rate: float = 0.05
    life_years: int = 10
    annual_frequency: float = 12.0
    request_eur: float = 1.0
    accepted_eur: float = 10.0
    bus_energy_eur_kwh: float = 0.5
    commitment_eur_h: float = 1.0
    long_threshold_h: float = 2.0
    threads: int = 4


def log(s):
    print(time.strftime("%H:%M:%S") + " | " + s, flush=True)


def locate_input(name, supplied=None):
    for p in ([Path(supplied)] if supplied else []) + [
        HERE / "data" / name,
        HERE / name,
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Put {name} in {HERE / 'data'}.")


def load_inputs(cfg, out, telemetry_path=None, outage_path=None):
    tp = locate_input("Sito9.csv", telemetry_path)
    op = locate_input("data.csv", outage_path)
    raw = pd.read_csv(tp)
    raw["timestamp"] = pd.to_datetime(raw["Data"])
    raw[["band", "sector"]] = raw["SETTORE"].str.extract(
        r"^(LTE800|LTE1800|LTE2100|NR3700)\s+Cella\s+([123])$"
    )
    if raw[["band", "sector"]].isna().any().any():
        raise ValueError("Unexpected telemetry carriers/sectors")
    if raw.duplicated(["timestamp", "band", "sector"]).any():
        raise ValueError("Duplicate telemetry keys")
    if not raw.groupby("timestamp").size().eq(12).all():
        raise ValueError("Incomplete site telemetry")
    if (
        not np.isfinite(raw["Energy Consumption"]).all()
        or (raw["Energy Consumption"] < 0).any()
    ):
        raise ValueError("Invalid energy")
    site = raw.groupby("timestamp")["Energy Consumption"].sum() + cfg.auxiliary_kw
    series = pd.DataFrame({"timestamp": site.index, "load_kw": site.values})
    series["day"] = series.timestamp.dt.normalize()
    series["hour"] = series.timestamp.dt.hour
    daily = series.pivot(index="day", columns="hour", values="load_kw").sort_index()
    if daily.isna().any().any():
        raise ValueError("Incomplete hourly day")
    split = daily.index[int(0.75 * len(daily))]
    design = daily.loc[daily.index < split]
    held = daily.loc[daily.index >= split]
    rows = pd.read_csv(op, usecols=["date", "time", "length"])
    rows["day"] = pd.to_datetime(rows.date, format="%d/%m/%Y", errors="raise")
    rows["start_hour"] = (
        pd.to_timedelta(rows.time.str.strip(), errors="raise").dt.total_seconds() / 3600
    )
    rows["duration_h"] = (
        pd.to_timedelta(rows.length, errors="coerce").dt.total_seconds() / 3600
    )
    positive = rows.loc[rows.duration_h > 0].copy()
    keys = ["day", "start_hour", "duration_h"]
    events = positive.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    ods = np.sort(events.day.unique())
    boundary = ods[int(0.8 * len(ods))]
    train = events.loc[events.day < boundary].reset_index(drop=True)
    test = events.loc[events.day >= boundary].reset_index(drop=True)
    if events.duration_h.max() > HMAX:
        raise ValueError("Extend reserved mobility horizon before using outages >24h")
    train.to_csv(out / "outages_design.csv", index=False)
    test.to_csv(out / "outages_historical_test.csv", index=False)
    design.to_csv(out / "telemetry_design_days.csv")
    held.to_csv(out / "telemetry_historical_test_days.csv")
    audit = {
        "telemetry_rows": len(raw),
        "telemetry_design_days": len(design),
        "telemetry_test_days": len(held),
        "telemetry_split": str(split.date()),
        "positive_supply_point_rows": len(positive),
        "incident_proxies": len(events),
        "outage_design_proxies": len(train),
        "outage_test_proxies": len(test),
        "outage_split": str(pd.Timestamp(boundary).date()),
        "max_duration_h": float(events.duration_h.max()),
        "telemetry_semantics": "Assumes Energy Consumption is per-cell kWh over one hour; sums 12 rows and adds 0.45 kW auxiliary. Meter documentation was not supplied.",
        "warning": "Incident proxies are not independently validated BS incidents. Historical test was used in earlier development. Telemetry and outages are unpaired.",
        "input_sha256": {
            tp.name: hashlib.sha256(tp.read_bytes()).hexdigest(),
            op.name: hashlib.sha256(op.read_bytes()).hexdigest(),
        },
    }
    (out / "input_audit.json").write_text(json.dumps(audit, indent=2))
    return design.to_numpy(float), held.to_numpy(float), train, test, audit


@njit(cache=True)
def load_at(profile, onset, t):
    h = (math.floor((onset + t) * 4.0 + 1e-9) / 4.0) % 24.0
    i = int(h)
    f = h - i
    return profile[int(math.floor((onset + t) * 4.0 + 1e-9)) % 96]


def schedules(rng, kind, onset, group):
    """Latent local bookings; overlaps merged, no duplicated vehicle."""
    intervals = []
    for day in range(-2, 4):
        if kind == 1:
            if rng.random() >= 5 / 7:
                continue  # inherited synthetic daily frequency
            a, d = WORK_M[group] + WORK_L[group] @ rng.normal(size=2)
            a = float(np.clip(a, 0, 23.999))
            d = float(np.clip(d, 0.25, 24))
        elif kind == 0:
            a = float(np.clip(rng.normal(17.1, 1.3), 0, 23.999))
            end = float(np.clip(rng.normal(8.9, 1.3), 0, 23.999))
            d = float(np.clip(24 + end - a, 0.25, 24))
        else:
            a = float(rng.uniform(8, 22))
            s2 = np.log1p((1.093 / 1.537) ** 2)
            d = float(min(24, rng.lognormal(np.log(1.537) - s2 / 2, np.sqrt(s2))))
        a += 24 * day - onset
        intervals.append((a, a + d))
    merged = []
    for a, d in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(d, merged[-1][1]))
        else:
            merged.append((a, d))
    # Explicit remote-before/after-horizon sentinels. Eight bookings suffice.
    return merged


@njit(cache=True)
def location(t, bookings, radius, speed):
    """Public current distance/motion; private next-movement time returned
    ONLY to the physical offer evaluator, not to the operating policy."""
    prev = -72.0
    nxt = 96.0
    for k in range(bookings.shape[0]):
        a, d = bookings[k, 0], bookings[k, 1]
        if a <= t < d:
            return 0.0, False, d, k
        if d <= t:
            prev = max(prev, d)
        if a > t:
            nxt = min(nxt, a)
    peak = min(radius, speed * max(0.0, nxt - prev) / 2)
    out_end = prev + peak / speed
    return_start = nxt - peak / speed
    if t < out_end:
        return max(0.0, speed * (t - prev)), True, out_end, -1
    if t >= return_start:
        return max(0.0, speed * (nxt - t)), True, nxt, -1
    return peak, False, return_start, -1


def make_bank(cfg, context, events, profiles, n, seed, historical=False, stress=None):
    rng = np.random.default_rng(seed)
    idx = (
        np.tile(np.arange(len(events)), cfg.holdout_seeds)
        if historical
        else rng.integers(len(events), size=n)
    )
    n = len(idx)
    ep = events.iloc[idx]
    times = np.c_[ep.start_hour.to_numpy(), ep.duration_h.to_numpy()]
    loads = profiles[rng.integers(len(profiles), size=n)].copy()
    books = np.full((n, NMAX, 8, 2), 1e4)
    books[:, :, :, 1] = 1e4
    meta = np.zeros(
        (n, NMAX, 6)
    )  # kind, pledged bus energy, willing, response delay, radius, raw optimistic energy
    # Same per-case world seed in every architecture, capacity and policy.
    for j in range(n):
        for i in range(NMAX):
            kind = (
                int(rng.random() < 0.5)
                if context == "mixed"
                else CONTEXTS.index(context)
            )

            group = int(rng.choice(8, p=WORK_W)) if kind == 1 else 0
            b = schedules(rng, kind, times[j, 0], group)
            if b:
                books[j, i, : len(b)] = np.asarray(b).reshape(-1, 2)
            radius = float(rng.uniform(0, cfg.radius_km))
            soc = float(rng.beta(5, 2))
            # Owner reserves ALL planned normal round trips in the 24h study.
            # An actual emergency detour is deducted only upon acceptance.
            # Only the resulting energy pledge is
            # public; future booking endpoints remain hidden.
            trips = sum(0 < d < HMAX for a, d in b) + 1
            reserved = 2 * radius * cfg.traction_kwh_km * trips
            energy = max(0.0, (soc - 0.4) * 60 - reserved) * EV_ETA
            willing = float(rng.random() < cfg.participation)
            meta[j, i] = (
                kind,
                energy,
                willing,
                rng.uniform(0, cfg.response_max_h),
                radius,
                max(0.0, (soc - 0.4) * 60) * EV_ETA,
            )
    if stress == "lower participation":
        meta[:, :, 2] *= rng.random((n, NMAX)) < 0.5
    elif stress == "common-cause refusal":
        meta[:, :, 2] *= rng.random((n, 1)) >= 0.2
    elif stress == "longer response":
        meta[:, :, 3] *= 2
    elif stress == "24 h tail":
        times[rng.random(n) < 0.01, 1] = 24.0
    days = pd.to_datetime(ep.day).astype("int64").to_numpy()
    return {
        "times": times,
        "loads": loads,
        "books": books,
        "meta": meta,
        "days": days,
        "event": idx,
    }


def forecast_tables(cfg):
    """Forecast approximations trained on a separate synthetic mobility bank.
    These tables inform actions; they are NOT assumed to be safety bounds."""
    rng = np.random.default_rng(cfg.seed + 19)
    local = np.zeros((3, 96, 97, 2))
    z = np.arange(0, 24.00001, 0.125)
    for kind in range(3):
        for ai in range(96):
            a = ai / 4
            if kind == 1:
                terms = []
                for g in range(8):
                    va = WORK_C[g, 0, 0]
                    co = WORK_C[g, 0, 1]
                    md = WORK_M[g, 1] + co / va * (a - WORK_M[g, 0])
                    sd = np.sqrt(WORK_C[g, 1, 1] - co * co / va)
                    sf = np.where(
                        z < 0.25, 1.0, np.where(z >= 24, 0.0, 1 - ndtr((z - md) / sd))
                    )
                    terms.append(
                        WORK_W[g] * norm.pdf(a, WORK_M[g, 0], np.sqrt(va)) * sf
                    )
                sf = np.sum(terms, axis=0)
            elif kind == 0:
                sf = np.where(
                    z < 0.25,
                    1.0,
                    np.where(z >= 24, 0.0, 1 - ndtr((z - (32.9 - a)) / 1.3)),
                )
            else:
                s2 = np.log1p((1.093 / 1.537) ** 2)
                sf = np.where(
                    z <= 0,
                    1.0,
                    np.where(
                        z >= 24,
                        0.0,
                        1
                        - ndtr(
                            (np.log(np.maximum(z, 1e-30)) - (np.log(1.537) - s2 / 2))
                            / np.sqrt(s2)
                        ),
                    ),
                )
            for ag in range(97):
                age = ag / 4
                den = float(np.interp(age, z, sf))
                for qi, q in enumerate((0.25, 0.5)):
                    inds = np.flatnonzero((z >= age) & (sf <= den * (1 - q)))
                    local[kind, ai, ag, qi] = max(
                        0.125,
                        (z[inds[0]] if len(inds) and den > 1e-200 else age + 0.25)
                        - age,
                    )
    # Residual idle-away duration, conditional only on current clock and kind.
    away = np.zeros((3, 96, 2))
    samples = [[[] for _ in range(96)] for __ in range(3)]
    for kind in range(3):
        for k in range(12000):
            onset = float(rng.uniform(0, 24))
            g = int(rng.choice(8, p=WORK_W)) if kind == 1 else 0
            b = schedules(rng, kind, onset, g)
            ar = np.full((8, 2), 1e4)
            if b:
                ar[: len(b)] = np.asarray(b).reshape(-1, 2)
            r = float(rng.uniform(0, cfg.radius_km))
            dist, moving, nm, bk = location(0.0, ar, r, cfg.speed_kmh)
            if bk < 0 and not moving:
                samples[kind][min(95, int(onset * 4))].append(nm)
        pooled = np.concatenate([x for x in samples[kind] if x])
        for clock in range(96):
            # Pool a +/- 30 min neighborhood; circular clock.
            vals = sum([samples[kind][(clock + d) % 96] for d in (-2, -1, 0, 1, 2)], [])
            if len(vals) < 10:
                vals = list(pooled)
            away[kind, clock] = np.quantile(vals, [0.25, 0.5])
    return local, away


def survival_model(train):
    bins = []
    for g in range(4):
        a = train.loc[(train.start_hour // 6).clip(0, 3) == g, "duration_h"].to_numpy(
            float
        )
        if len(a) < 20:
            a = train.duration_h.to_numpy(float)
        bins.append(np.sort(a))
    mat = np.full((4, max(map(len, bins))), np.inf)
    counts = np.array(list(map(len, bins)), np.int64)
    for g, a in enumerate(bins):
        mat[g, : len(a)] = a
    return mat, counts


@njit(cache=True)
def surv(t, onset, sm, counts):
    g = min(3, int(onset / 6))
    n = counts[g]
    return (n - np.searchsorted(sm[g, :n], t, side="right")) / n


@njit(cache=True)
def local_forecast(t, onset, a, kind, qi, table):
    ai = int(((onset + a) % 24) * 4) % 96
    ag = min(96, max(0, int((t - a) * 4)))
    return t + table[kind, ai, ag, qi]


@njit(cache=True)
def forecast_end(
    t, B, cap, energies, ready, ends, active, sw, p, pe, pb, eta, transfer, priority
):
    """Virtual physical rollout using a snapshot forecast, constant CURRENT
    load and no unobserved future arrivals. Returns time to first failure."""
    now = t
    E = energies.copy()
    limit = t + HMAX
    for _ in range(400):
        if t >= limit - 1e-9:
            return HMAX
        valid = (
            active >= 0
            and E[active] > 1e-9
            and ready[active] <= t + 1e-9
            and ends[active] > t + 1e-9
        )
        if not valid:
            chosen = -1
            score = 1e10
            for i in range(len(E)):
                if E[i] > 1e-9 and ready[i] <= t + 1e-9 and ends[i] > t + 1e-9:
                    val = ends[i] if priority == 0 else -E[i]
                    if val < score:
                        chosen = i
                        score = val
            if chosen != active:
                active = chosen
                sw = t + transfer if chosen >= 0 else t
        evp = 0.0
        if active >= 0 and t >= sw - 1e-9:
            evp = min(pe, p + (pb if B < cap - 1e-9 else 0.0))
        discharge = max(0.0, p - evp)
        charge = max(0.0, evp - p)
        if discharge > pb + 1e-8 or (discharge > 1e-9 and B <= 1e-9):
            return max(0.0, t - now)
        stop = limit
        for i in range(len(E)):
            if ready[i] > t + 1e-9:
                stop = min(stop, ready[i])
            if ends[i] > t + 1e-9:
                stop = min(stop, ends[i])
        if sw > t + 1e-9:
            stop = min(stop, sw)
        if discharge > 1e-9:
            stop = min(stop, t + B * eta / discharge)
        if charge > 1e-9:
            stop = min(stop, t + (cap - B) / (eta * charge))
        if evp > 1e-9:
            stop = min(stop, t + E[active] / evp)
        dt = stop - t
        if dt < 1e-10:
            t += 1e-9
            B = 0.0 if B < 1e-8 else B
            continue
        B = min(cap, max(0.0, B + eta * charge * dt - discharge * dt / eta))
        if evp > 0:
            E[active] = max(0.0, E[active] - evp * dt)
        t = stop
    return max(0.0, t - now)  # conservative truncated forecast; not a certificate


@njit(cache=True)
def choose_request(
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
    """Only observed histories enter the choice. Future true booking endpoints,
    willingness and response times are NEVER read in this controller."""
    method = int(policy[0])
    parameter = policy[1]
    qi = int(policy[2])
    allowlocal = policy[3] > 0.5
    if method == 0 or policy[4] < 0.5 or pending >= 0:
        return -1
    pe, pb, eta, transfer, setup, response, speed, paccept = phys[:8]
    p = load_at(profile, onset, t)
    rdy = np.full(n, 1e6)
    ends = np.full(n, -1.0)
    snapshot = np.zeros(n)
    best = -1
    bestscore = 1e20
    delays = np.zeros(n)
    stays = np.zeros(n)
    for i in range(n):
        # Current presence and motion are public; actual next-movement time is
        # discarded. Current local arrival is an observed historical event.
        distance, moving, private_next, bk = location(t, bookings[i], meta[i, 4], speed)
        kind = int(meta[i, 0])
        clock = int(((onset + t) % 24) * 4) % 96
        if mobile_ready[i] < 1e5 and mobile_end[i] > t:
            rdy[i] = mobile_ready[i]
            ends[i] = mobile_end[i]
            snapshot[i] = E[i]
        elif allowlocal and bk >= 0 and consent[i] == 1 and E[i] > 1e-9:
            arrival = bookings[i, bk, 0]
            rdy[i] = max(0.0, arrival) + setup
            ends[i] = local_forecast(t, onset, arrival, kind, qi, localtab)
            snapshot[i] = E[i]
        if requested[i] or moving or consent[i] == 0 or E[i] <= 1e-9:
            continue
        if bk >= 0 and allowlocal:
            continue  # already available through local contract
        delay = response * (0.75 if qi == 0 else 0.5) + distance / speed + setup
        if bk >= 0:
            duration = (
                local_forecast(t, onset, bookings[i, bk, 0], kind, qi, localtab)
                - t
                - delay
            )
        else:
            duration = (
                awaytab[kind, clock, qi] - 2 * distance / speed - setup - response * 0.5
            )
        delays[i] = delay
        stays[i] = max(0.0, duration)
        score = delay - 0.025 * min(E[i], pe * stays[i])
        if score < bestscore:
            best = i
            bestscore = score
    if best < 0:
        return -1
    if method == 1:
        return best
    if method == 2:
        return best if t >= parameter - 1e-9 else -1
    if method == 3:
        return best if B <= parameter * cap + 1e-9 else -1
    h0 = forecast_end(
        t,
        B,
        cap,
        snapshot,
        rdy,
        ends,
        active,
        sw,
        p,
        pe,
        pb,
        eta,
        transfer,
        int(policy[5]),
    )
    if method == 4:
        return best if h0 <= delays[best] + parameter + 1e-9 else -1
    denom = surv(t, onset, sm, counts)
    if denom <= 1e-12:
        return best if h0 <= delays[best] + 0.5 else -1
    # Readiness guard: a one-offer forecast must not repeatedly postpone action
    # past the next decision opportunity when its own predicted tail risk is
    # material. This is a conservative candidate-policy component, NOT a proof
    # of true conditional safety; qualification still tests the complete law.
    tail = surv(t + h0, onset, sm, counts) / denom
    observed_distance, _, _, _ = location(t, bookings[best], meta[best, 4], speed)
    worst_ready = response + observed_distance / speed + setup
    if h0 <= worst_ready + 0.25 + 1e-9 and parameter * tail > 1.0:
        return best
    base = parameter * surv(t + h0, onset, sm, counts) / denom
    chosen = -1
    chosen_wait = 1e9
    for i in range(n):
        distance, moving, private_next, bk = location(t, bookings[i], meta[i, 4], speed)
        if (
            requested[i]
            or moving
            or consent[i] == 0
            or E[i] <= 1e-9
            or (bk >= 0 and allowlocal)
        ):
            continue
        if stays[i] <= 0:
            continue
        prob = 1.0 if consent[i] == 1 else paccept
        waits = np.array(
            [0.0, max(0.0, h0 - delays[i] - 0.25), max(0.0, (h0 - delays[i]) * 0.5)]
        )
        for k in range(3):
            w = waits[k]
            R = rdy.copy()
            D = ends.copy()
            V = snapshot.copy()
            R[i] = t + w + delays[i]
            D[i] = R[i] + max(0.0, stays[i] - w)
            V[i] = max(0.0, E[i] - 2 * distance * phys[9]) * policy[6]
            h1 = forecast_end(
                t, B, cap, V, R, D, active, sw, p, pe, pb, eta, transfer, int(policy[5])
            )
            # Fixed global multiplier, never a restarted epsilon budget.
            obj = (
                surv(t + w, onset, sm, counts)
                + parameter
                * (
                    (1 - prob) * surv(t + h0, onset, sm, counts)
                    + prob * surv(t + h1, onset, sm, counts)
                )
            ) / denom
            if obj < base - 1e-10:
                base = obj
                chosen = i
                chosen_wait = w
    return chosen if chosen_wait < 1e-8 else -1


@njit(cache=True)
def episode(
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
    ens = eid = 0.0
    onset_fail = 99.0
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
                i = choose_request(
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
        bp = max(0.0, p - evp)
        charge = max(0.0, evp - p)
        if bp > pb + 1e-8:
            raise ValueError("load over B rating")
        if bp > 1e-9 and B <= 1e-9:
            failure = True
            bp = 0.0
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
        shed = max(0.0, p + charge - evp - bp)
        if shed > 1e-8:
            onset_fail = min(t, onset_fail)
            ens += span * shed
            eid += span
        if save_trace and rows < len(trace):
            trace[rows] = np.array(
                [t, B, evp, bp, p, req, acc, float(active), np.sum(E), sw]
            )
            rows += 1
        for i in range(n):
            if mobile_ready[i] < 1e5 and mobile_end[i] > t:
                # Committed from accepted reply through restoration, including travel/prep.
                commith += min(span, max(0.0, mobile_end[i] - t))
        old = B
        B = min(Bmax, max(0.0, B + eta * charge * span - bp * span / eta))
        balance = max(balance, abs((B - old) - (eta * charge - bp / eta) * span))
        if evp > 0:
            E[active] = max(0.0, E[active] - evp * span)
        evbus += evp * span
        disbus += bp * span
        chbus += charge * span
        demand += (p - shed) * span
        t = stop
    else:
        raise RuntimeError("Physical integrator exhausted event limit")
    # Delivery and commitment until restoration.
    balance = max(
        balance,
        abs(disbus + evbus - chbus - demand),
        abs(np.sum(initial - E) - evbus - detour_reserve_bus),
    )
    metrics = np.array(
        [
            1.0 if failure else 0.0,
            (Bmax - B) / eta,
            req,
            acc,
            evbus,
            commith,
            first if req else -1.0,
            balance,
            float(iterations),
            ens,
            eid,
            onset_fail,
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
def replay(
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
    result = np.empty((len(times), 12))
    for j in prange(len(times)):
        r, _ = episode(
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
        result[j] = r
    return result


def policies():
    # method, parameter, local forecast quantile index, local allowed,
    # requests allowed, source priority (0 forecast deadline, 1 energy), pledge fraction
    rows = [[0, 0, 0, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0, 1]]
    rows += [[2, d, 0, 1, 1, 0, 1] for d in (0.5, 1.0, 1.5, 2.0)]
    rows += [[3, s, 0, 1, 1, 0, 1] for s in (0.25, 0.5, 0.75)]
    rows += [[4, b, 0, 1, 1, 0, 1] for b in (0.0, 0.25, 0.5)]
    rows += [
        [5, lam, q, 1, 1, 0, 0.75] for lam in (8.0, 64.0, 512.0, 1e6) for q in (0, 1)
    ]
    # Hybrid can reproduce call-only and local-only; these are real alternatives.
    rows += [
        [4, 0.25, 0, 0, 1, 0, 1],
        [5, 512, 0, 0, 1, 0, 0.75],
        [0, 0, 0, 1, 0, 1, 1],
    ]
    # Close the library under ignoring local access. Every call-only policy,
    # not just two selected examples, is an admissible hybrid alternative.
    for r in list(rows):
        if r[3] > 0.5:
            q = list(r)
            q[3] = 0
            if not any(np.array_equal(q, x) for x in rows):
                rows.append(q)
    return np.array(rows, float)


def policy_label(p):
    s = METHODS[int(p[0])]
    if p[0] in (2, 3, 4, 5):
        s += f" {p[1]:g}"
    if p[0] == 5:
        s += f" q{(0.25, 0.5)[int(p[2])]:g}"
    if p[3] < 0.5:
        s += " / ignore local"
    if p[5] > 0.5:
        s += " / largest energy"
    return s


def cp_upper(k, n, delta):
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def cp_lower(k, n, delta):
    return 0.0 if k <= 0 else float(beta_dist.ppf(delta, k, n - k + 1))


def cost_vector(cfg):
    return np.array(
        [
            cfg.request_eur,
            cfg.accepted_eur,
            cfg.bus_energy_eur_kwh,
            cfg.commitment_eur_h,
        ]
    )


def crf(cfg):
    r = cfg.discount_rate
    y = cfg.life_years
    return 1 / y if r == 0 else r * (1 + r) ** y / ((1 + r) ** y - 1)


def capital(cap, n, arch, cfg, fees=(0.0, 20.0, 30.0, 40.0)):
    return (
        crf(cfg)
        * (cfg.battery_eur_kwh * cap + (cfg.interface_eur if arch and n else 0))
        + n * fees[arch]
    )


def cost_upper_components(metrics, n, delta):
    """One-sided empirical Bernstein on four bounded nonnegative quantities.
    Bound applies only to the iid conditional model bank, with explicit range."""
    x = metrics[:, [2, 3, 4, 5]]
    N = len(x)
    ranges = np.array([n, n, n * 60 * 0.6 * EV_ETA, n * HMAX], float)
    # A structurally zero quantity needs no statistical bound.
    if np.max(x[:, 0], initial=0) == 0:
        # Only safe to tighten if caller establishes never-call structure.
        pass
    v = np.var(x, axis=0, ddof=1)
    l = np.log(2 / delta)
    return np.minimum(
        ranges,
        np.mean(x, axis=0) + np.sqrt(2 * v * l / N) + 7 * ranges * l / (3 * (N - 1)),
    )


def phys_vector(cfg, pe_scale=1.0, stay_cap=0.0):
    return np.array(
        [
            cfg.power_ev_kw * pe_scale,
            cfg.power_b_kw,
            cfg.eta_b,
            cfg.switch_h,
            cfg.setup_h,
            cfg.response_max_h,
            cfg.speed_kmh,
            cfg.participation,
            stay_cap,
            cfg.traction_kwh_km * EV_ETA,
        ],
        float,
    )


def evaluate(bank, cap, n, arch, policy, tables, sm, counts, cfg, phys=None, dt=None):
    return replay(
        bank["times"],
        bank["loads"],
        bank["books"],
        bank["meta"],
        float(cap),
        int(n),
        int(arch),
        policy,
        *tables,
        sm,
        counts,
        phys_vector(cfg) if phys is None else phys,
        cfg.dt_h if dt is None else dt,
    )
