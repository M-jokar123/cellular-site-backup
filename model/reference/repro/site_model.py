"""Site demand, dispatch rules and sizing search. Use revised_engine.engine for replay."""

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

try:
    from numba import njit, prange, set_num_threads, get_num_threads
except ImportError:
    if "--plots-only" not in sys.argv:
        raise SystemExit(
            "Install dependencies: python -m pip install -r requirements.txt; use --plots-only to render saved results without Numba."
        )

    # No numerical optimizer or plant replay is run in this branch.
    def njit(*args, **kwargs):
        def decorate(f):
            return f

        return decorate

    prange = range

    def set_num_threads(n):
        pass

    def get_num_threads():
        return 1


HERE = Path(__file__).resolve().parent
VERSION = "8.3.0-energy-sensitivity"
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
NMAX = 5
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
    grid_energy_eur_kwh: float = 0.25
    long_threshold_h: float = 2.0
    threads: int = 4


COST_COLS = np.array([2, 3, 4, 5, 9])
N_COST = 5
ENERGY_TARIFF_ANCHORS = (0.0, 0.25, 0.5, 1.0, 2.0)
MAX_RETAINED_POLICIES = 2 + len(ENERGY_TARIFF_ANCHORS)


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
    return profile[i] * (1 - f) + profile[(i + 1) % 24] * f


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
            if kind == 2:
                kind = 2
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
            cfg.grid_energy_eur_kwh,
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


def cost_upper_components(metrics, n, delta, cap, cfg):
    """One-sided empirical Bernstein on five bounded nonnegative quantities.
    Bound applies only to the iid conditional model bank, with explicit range."""
    x = metrics[:, COST_COLS]
    N = len(x)
    ranges = np.array(
        [n, n, n * 60 * 0.6 * EV_ETA, n * HMAX, 0.9 * cap / cfg.eta_b], float
    )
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


# Bound by revised_engine.engine before design evaluation.
replay = oracle_requirements = None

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


def design_search(cfg, out, design_profiles, train, tables, sm, counts, grid, ns):
    catalogue = policies()
    rows = []
    training = []
    oracle_rows = []
    chosen = {}
    banks = {}
    runs = 0
    worst_balance = 0.0
    # Upper bound on ALL policy/model evaluations fixed before qualification is read.
    M = len(CONTEXTS) * len(grid) * (1 + 3 * len(ns)) * MAX_RETAINED_POLICIES
    Mor = len(CONTEXTS) * len(grid) * (1 + 3 * len(ns))
    risk_delta = cfg.confidence_delta * 0.5 / M
    lower_delta = cfg.confidence_delta * 0.25 / Mor
    component_delta = cfg.confidence_delta * 0.25 / (N_COST * M)
    pd.DataFrame(
        [
            {
                "policy_id": i,
                "label": policy_label(p),
                **{f"field_{k}": v for k, v in enumerate(p)},
            }
            for i, p in enumerate(catalogue)
        ]
    ).to_csv(out / "policy_catalogue.csv", index=False)
    for ci, ctx in enumerate(CONTEXTS):
        log(f"{ctx}: generating independent training / qualification banks")
        # Identical outage/load draws across contexts; mobility differs by context.
        tr = make_bank(
            cfg, ctx, train, design_profiles, cfg.train_cases, cfg.seed + 101
        )
        va = make_bank(
            cfg,
            ctx,
            train,
            design_profiles,
            cfg.qualification_cases,
            cfg.qualification_seed,
        )
        banks[ctx] = va
        for arch in range(4):
            # N=0 in an EV-labelled architecture is the stationary-only alias.
            # Keep that option in the global choice through arch=0, and compare
            # actual EV services with N>=1 rather than four identical aliases.
            for n in [0] if arch == 0 else [v for v in ns if v > 0]:
                req = oracle_requirements(
                    va["times"],
                    va["loads"],
                    va["books"],
                    va["meta"],
                    arch,
                    n,
                    cfg.power_ev_kw,
                    cfg.eta_b,
                    cfg.setup_h,
                    cfg.speed_kmh,
                )
                for cap in grid:
                    lower = cp_lower(
                        int(np.sum(req > cap + 1e-8)), len(req), lower_delta
                    )
                    oracle_point = float(np.mean(req > cap + 1e-8))
                    base = {
                        "context": ctx,
                        "architecture": ARCHS[arch],
                        "arch": arch,
                        "capacity_kwh": cap,
                        "n_ev": n,
                        "necessary_risk_lower": lower,
                        "necessary_risk_point": oracle_point,
                        "capital_annual_eur": capital(cap, n, arch, cfg),
                    }
                    oracle_rows.append(base.copy())
                    if lower > cfg.risk:
                        rows.append(
                            {
                                **base,
                                "policy_id": -1,
                                "status": "certified infeasible",
                                "model_risk": np.nan,
                                "risk_upper": np.nan,
                                "cost_upper_annual_eur": np.nan,
                            }
                        )
                        continue
                    if arch == 0 or n == 0:
                        ids = [0]
                    elif arch == 1:
                        ids = [
                            i
                            for i, p in enumerate(catalogue)
                            if p[0] == 0 and p[3] > 0.5
                        ]
                    elif arch == 2:
                        ids = []
                        seen = set()
                        for i, p in enumerate(catalogue):
                            key = p.copy()
                            key[3] = 0.0
                            key = tuple(key)
                            if key not in seen:
                                ids.append(i)
                                seen.add(key)
                    else:
                        ids = list(range(len(catalogue)))
                    scores = []
                    for pid in ids:
                        p = catalogue[pid]
                        # Call-only alternatives are irrelevant to a local-only architecture.
                        rr = evaluate(tr, cap, n, arch, p, tables, sm, counts, cfg)
                        runs += len(rr)
                        op = float(np.mean(rr[:, COST_COLS], axis=0) @ cost_vector(cfg))
                        record = {
                            **base,
                            "policy_id": pid,
                            "policy": policy_label(p),
                            "train_risk": float(rr[:, 0].mean()),
                            "train_calls": float(rr[:, 2].mean()),
                            "train_episode_eur": op,
                            **{
                                name: float(value)
                                for name, value in zip(
                                    (
                                        "train_requests",
                                        "train_accepts",
                                        "train_ev_kwh",
                                        "train_commit_h",
                                        "train_grid_refill_kwh",
                                    ),
                                    rr[:, COST_COLS].mean(axis=0),
                                )
                            },
                        }
                        training.append(record)
                        scores.append(record)
                        worst_balance = max(worst_balance, float(rr[:, 7].max()))
                    sf = pd.DataFrame(scores)
                    good = sf.loc[sf.train_risk <= max(0.0, cfg.risk - 0.0075)]
                    safest = sf.sort_values(
                        ["train_risk", "train_episode_eur", "policy_id"]
                    ).iloc[0]
                    cheapest = (
                        good.sort_values(["train_episode_eur", "train_risk"]).iloc[0]
                        if len(good)
                        else safest
                    )
                    keep = list(
                        dict.fromkeys([int(cheapest.policy_id), int(safest.policy_id)])
                    )
                    tariff_pool = good if len(good) else sf
                    for energy_price in ENERGY_TARIFF_ANCHORS:
                        ecost = (
                            energy_price * tariff_pool.train_ev_kwh
                            + cfg.grid_energy_eur_kwh
                            * tariff_pool.train_grid_refill_kwh
                        )
                        pick = (
                            tariff_pool.assign(energy_only_training_cost=ecost)
                            .sort_values(
                                ["energy_only_training_cost", "train_risk", "policy_id"]
                            )
                            .iloc[0]
                        )
                        if int(pick.policy_id) not in keep:
                            keep.append(int(pick.policy_id))
                    assert len(keep) <= MAX_RETAINED_POLICIES
                    for pid in keep:
                        p = catalogue[pid]
                        rr = evaluate(va, cap, n, arch, p, tables, sm, counts, cfg)
                        runs += len(rr)
                        k = int(rr[:, 0].sum())
                        upper = cp_upper(k, len(rr), risk_delta)
                        mean = rr[:, COST_COLS].mean(axis=0)
                        uc = cost_upper_components(rr, n, component_delta, cap, cfg)
                        if p[0] == 0 or arch in (0, 1) or n == 0:
                            uc[[0, 1, 3]] = 0.0
                        if n == 0 or (p[0] == 0 and (arch == 2 or p[3] < 0.5)):
                            uc[:4] = 0.0
                        costmean = base["capital_annual_eur"] + cfg.annual_frequency * (
                            mean @ cost_vector(cfg)
                        )
                        costup = base["capital_annual_eur"] + cfg.annual_frequency * (
                            uc @ cost_vector(cfg)
                        )
                        row = {
                            **base,
                            "policy_id": pid,
                            "policy": policy_label(p),
                            "status": "qualified feasible"
                            if upper <= cfg.risk
                            else "unresolved",
                            "model_risk": k / len(rr),
                            "risk_upper": upper,
                            "model_calls": mean[0],
                            "model_accepts": mean[1],
                            "model_ev_kwh": mean[2],
                            "model_commit_h": mean[3],
                            "model_grid_refill_kwh": mean[4],
                            "cost_mean_annual_eur": costmean,
                            "cost_upper_annual_eur": costup,
                            **{f"component_upper_{j}": v for j, v in enumerate(uc)},
                        }
                        rows.append(row)
                        worst_balance = max(worst_balance, float(rr[:, 7].max()))
                        if row["status"] == "qualified feasible":
                            key = (ctx, arch)
                            if (
                                key not in chosen
                                or costup < chosen[key]["cost_upper_annual_eur"]
                            ):
                                chosen[key] = row.copy()
        # Certificate inheritance: the hybrid can execute every local-only or
        # call-only action sequence on the SAME physical worlds. Risk and all
        # episode-cost components are identical; only its known contract fee
        # changes. Reusing these bounds introduces no extra statistical test.
        hybrids = {
            (r["capacity_kwh"], r["n_ev"]): r
            for r in oracle_rows
            if r["context"] == ctx and r["arch"] == 3
        }
        originals = [
            r.copy()
            for r in rows
            if r["context"] == ctx and r["arch"] in (1, 2) and r["policy_id"] >= 0
        ]
        for src in originals:
            pp = catalogue[int(src["policy_id"])].copy()
            if src["arch"] == 2:
                pp[3] = 0.0
            alias = next(i for i, p in enumerate(catalogue) if np.array_equal(p, pp))
            key = (src["capacity_kwh"], src["n_ev"])
            base = hybrids[key]
            if any(
                r["context"] == ctx
                and r["arch"] == 3
                and r["capacity_kwh"] == key[0]
                and r["n_ev"] == key[1]
                and r["policy_id"] == alias
                for r in rows
            ):
                continue
            mean = np.array(
                [
                    src["model_calls"],
                    src["model_accepts"],
                    src["model_ev_kwh"],
                    src["model_commit_h"],
                    src["model_grid_refill_kwh"],
                ]
            )
            uc = np.array([src[f"component_upper_{j}"] for j in range(N_COST)])
            row = {
                **src,
                **base,
                "architecture": "Hybrid",
                "arch": 3,
                "policy_id": alias,
                "policy": policy_label(pp),
                "cost_mean_annual_eur": base["capital_annual_eur"]
                + cfg.annual_frequency * (mean @ cost_vector(cfg)),
                "cost_upper_annual_eur": base["capital_annual_eur"]
                + cfg.annual_frequency * (uc @ cost_vector(cfg)),
                "certificate_origin": ARCHS[int(src["arch"])]
                + " exact policy inheritance",
            }
            rows.append(row)
            if row["status"] == "qualified feasible":
                k = (ctx, 3)
                if (
                    k not in chosen
                    or row["cost_upper_annual_eur"] < chosen[k]["cost_upper_annual_eur"]
                ):
                    chosen[k] = row.copy()
        log(
            f"{ctx}: {sum(k[0] == ctx for k in chosen)} architectures have a qualified design"
        )
        # Checkpoints contain fully completed contexts, no truncated result masquerades as final.
        pd.DataFrame(rows).to_csv(out / "qualification_all_candidates.csv", index=False)
        pd.DataFrame(training).to_csv(out / "training_all_candidates.csv", index=False)
    qf = pd.DataFrame(rows)
    orf = pd.DataFrame(oracle_rows)
    selected = pd.DataFrame(chosen.values()).sort_values(["context", "arch"])
    if len(selected) != 4 * len(CONTEXTS):
        raise RuntimeError(
            "Capacity grid did not produce all qualified architecture controls. Extend grid or qualification size."
        )
    selected.to_csv(out / "selected_qualified_designs.csv", index=False)
    orf.to_csv(out / "necessary_bound_all_designs.csv", index=False)
    gaps = []
    for ctx in CONTEXTS:
        sub = orf[(orf.context == ctx) & (orf.necessary_risk_lower <= cfg.risk)]
        lo = float(sub.capital_annual_eur.min())
        best = (
            selected[selected.context == ctx]
            .sort_values("cost_upper_annual_eur")
            .iloc[0]
        )
        gaps.append(
            {
                "context": ctx,
                "global_grid_cost_lower_eur_year": lo,
                "feasible_policy_cost_upper_eur_year": best.cost_upper_annual_eur,
                "remaining_gap_eur_year": best.cost_upper_annual_eur - lo,
                "best_architecture": best.architecture,
                "bound_scope": "Finite tested design grid; unrestricted causal control within declared model; operating costs nonnegative.",
            }
        )
    pd.DataFrame(gaps).to_csv(out / "global_cost_bounds.csv", index=False)
    certificate = {
        "policy_tests_upper_limit": M,
        "oracle_tests_upper_limit": Mor,
        "one_sided_policy_delta": risk_delta,
        "one_sided_oracle_delta": lower_delta,
        "cost_component_delta": component_delta,
        "family_delta": cfg.confidence_delta,
        "candidate_policy_optimality": "Exact comparison only among evaluated candidates; no unrestricted controller optimum claimed.",
        "conditional_scope": "iid draws from frozen empirical outage/load + synthetic EV model; not field or distribution-free calibration.",
        "episode_replays_design": runs,
        "max_energy_balance_error_kwh": worst_balance,
    }
    (out / "qualification_certificate.json").write_text(
        json.dumps(certificate, indent=2)
    )
    return selected, qf, orf, pd.DataFrame(training), banks, certificate


def exact_one_call_joint(T, A, D, C, b, epsilon, weights=None):
    """Exact latest feasible deterministic call for a finite joint law.
    Complexity O(n log n); no independence assumptions. No-call and infeasible
    are explicit outcomes. It solves the analytical timer-only special case."""
    T = np.asarray(T, float)
    A = np.asarray(A, bool)
    D = np.asarray(D, float)
    C = np.asarray(C, float)
    w = (
        np.ones(len(T)) / len(T)
        if weights is None
        else np.asarray(weights, float) / np.sum(weights)
    )
    if (
        not (len(T) == len(A) == len(D) == len(C) == len(w))
        or np.any(D < 0)
        or np.any(C < 0)
        or np.any(w < 0)
    ):
        raise ValueError("Invalid joint law")
    s = float(w[T > b].sum())
    if s <= epsilon + 1e-14:
        return {"status": "no call needed", "tau": np.inf, "risk": s, "calls": 0.0}
    rescue = A & (b < T) & (T <= b + C) & (D <= b)
    if float(w[rescue].sum()) < s - epsilon - 1e-14:
        return {
            "status": "infeasible",
            "tau": np.nan,
            "risk": s - float(w[rescue].sum()),
            "calls": np.nan,
        }
    order = np.argsort(D[rescue], kind="stable")
    delays = D[rescue][order]
    cum = np.cumsum(w[rescue][order])
    k = int(np.searchsorted(cum, s - epsilon - 1e-14, side="left"))
    q = float(delays[min(k, len(delays) - 1)])
    tau = max(0.0, b - q)
    h = float(w[rescue & (D <= q + 1e-13)].sum())
    return {
        "status": "feasible call",
        "tau": tau,
        "risk": s - h,
        "calls": float(w[T > tau].sum()),
    }


def analytical_benchmark(cfg, out, train, meanload):
    """Independent exact one-call finite-law identities. Not the full system."""
    T = np.sort(train.duration_h.to_numpy(float))
    p = cfg.participation
    delay = 1.0
    service = 3.0

    def S(x):
        return np.mean(T > x)

    rows = []
    for cap in np.arange(0.5, 8.001, 0.05):
        b = 0.9 * cap * cfg.eta_b / meanload
        s = S(b)
        r = (1 - p) * s + p * S(b + service) if b >= delay else s
        latest = max(0.0, b - delay)
        forced_call = S(latest) if b >= delay else np.nan
        need = s > cfg.risk + 1e-14
        feasible = r <= cfg.risk + 1e-14 and b >= delay
        call = 0.0 if not need else forced_call if feasible else np.nan
        delta = s - r
        q = (s - cfg.risk) / delta if delta > 1e-14 else np.inf
        if s <= cfg.risk:
            q = 0.0
        rows.append(
            {
                "capacity_kwh": cap,
                "autonomy_h": b,
                "no_call_risk": s,
                "one_call_min_risk": r,
                "latest_safe_request_h": latest,
                "deterministic_calls": call,
                "early_calls_battery_sufficient": 0.0
                if not need
                else max(0.0, S(latest) - s)
                if feasible
                else np.nan,
                "randomized_calls": 0.0
                if not need
                else q * forced_call
                if 0 <= q <= 1
                else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "exact_one_call_benchmark.csv", index=False)
    budgets = []
    for budget in np.arange(0, 1.001, 0.025):
        feasible = frame[
            (frame.no_call_risk <= cfg.risk)
            | (
                (frame.one_call_min_risk <= cfg.risk)
                & (frame.deterministic_calls <= budget)
            )
        ]
        best = feasible.sort_values("capacity_kwh").iloc[0]
        budgets.append(
            {
                "request_budget": budget,
                "capacity_kwh": best.capacity_kwh,
                "bus_autonomy_h": best.autonomy_h,
            }
        )
    pd.DataFrame(budgets).to_csv(out / "exact_call_budget_capacity.csv", index=False)
    # General DEPENDENT finite joint law checked by a different event formula.
    rng = np.random.default_rng(cfg.seed + 331)
    Tj = rng.lognormal(0, 1, 3000)
    A = rng.random(3000) < (0.2 + 0.6 * (Tj > 1))
    D = 0.2 + 0.6 * rng.random(3000) + 0.1 * (Tj > 3)
    C = 0.2 + 2 * rng.random(3000)
    discrepancies = 0
    for b in (0.3, 1.0, 2.0, 4.0):
        for tau in np.linspace(0, b, 17):
            H = np.mean((A) & (D <= b - tau) & (b < Tj) & (Tj <= b + C))
            risk = np.mean(Tj > b) - H
            physical = np.where(A & (tau + D <= b), b + C, b)
            discrepancies += int(abs(risk - np.mean(Tj > physical)) > 1e-12)
    if discrepancies:
        raise AssertionError("Dependent analytical benchmark mismatch")
    jointrows = []
    for b in np.arange(0.25, 6.001, 0.25):
        for epsilon in (0.01, 0.05, 0.1):
            jointrows.append(
                {
                    "autonomy_h": b,
                    "risk_target": epsilon,
                    **exact_one_call_joint(Tj, A, D, C, b, epsilon),
                }
            )
    pd.DataFrame(jointrows).to_csv(
        out / "exact_dependent_joint_frontier.csv", index=False
    )
    return frame, {
        "dependent_worlds": 3000,
        "policy_capacity_pairs": 68,
        "discrepancies": discrepancies,
        "special_case": "Constant power, one call, no preparation/charging surplus/switching beyond prescribed ready delay, adequate EV power.",
    }


def energy_price_sensitivity(cfg, out, qf):
    """Reprice and reselect all retained qualified policy/designs.

    Shared component bounds cover every nonnegative tariff vector. Availability
    and behavior are held fixed; this is not an estimated price-response law.
    """
    out = Path(out)
    valid = qf[qf.status == "qualified feasible"].copy()
    if "model_grid_refill_kwh" not in valid:
        raise ValueError("Candidate table is missing the site refill ledger.")
    rows = []
    thresholds = []
    prices = np.round(np.linspace(0, 2, 81), 6)
    interfaces = (0.0, 100.0, 200.0, 400.0)
    for ctx in CONTEXTS:
        allc = valid[valid.context == ctx].copy()
        ev = allc[allc.arch > 0].reset_index(drop=True)
        battery = allc[allc.arch == 0].reset_index(drop=True)
        eu = ev[[f"component_upper_{j}" for j in range(N_COST)]].to_numpy(float)
        em = ev[
            [
                "model_calls",
                "model_accepts",
                "model_ev_kwh",
                "model_commit_h",
                "model_grid_refill_kwh",
            ]
        ].to_numpy(float)
        bu = battery[[f"component_upper_{j}" for j in range(N_COST)]].to_numpy(float)
        bm = battery[
            [
                "model_calls",
                "model_accepts",
                "model_ev_kwh",
                "model_commit_h",
                "model_grid_refill_kwh",
            ]
        ].to_numpy(float)
        ecap = crf(cfg) * cfg.battery_eur_kwh * ev.capacity_kwh.to_numpy(float)
        bcap = crf(cfg) * cfg.battery_eur_kwh * battery.capacity_kwh.to_numpy(float)
        for grid_price in (0.0, 0.25, 0.5):
            bcostu = bcap + cfg.annual_frequency * grid_price * bu[:, 4]
            ib = int(np.argmin(bcostu))
            br = battery.iloc[ib]
            bcostm = bcap[ib] + cfg.annual_frequency * grid_price * bm[ib, 4]
            # This deterministic lower bound supports a conservative cost ordering.
            b_lower = float(bcap[ib])
            for model in ("energy_only", "nominal_contract"):
                fee = (
                    np.zeros(len(ev))
                    if model == "energy_only"
                    else ev.n_ev.to_numpy(float)
                    * np.array([0.0, 20.0, 30.0, 40.0])[ev.arch.to_numpy(int)]
                )
                for energy_price in prices:
                    cv = (
                        np.array([0.0, 0.0, energy_price, 0.0, grid_price])
                        if model == "energy_only"
                        else np.array(
                            [
                                cfg.request_eur,
                                cfg.accepted_eur,
                                energy_price,
                                cfg.commitment_eur_h,
                                grid_price,
                            ]
                        )
                    )
                    zero_u = ecap + fee + cfg.annual_frequency * (eu @ cv)
                    j = int(np.argmin(zero_u))
                    er = ev.iloc[j]
                    max_inc = (b_lower - zero_u[j]) / crf(cfg)
                    if model == "energy_only":
                        thresholds.append(
                            {
                                "context": ctx,
                                "grid_price_eur_kwh": grid_price,
                                "ev_energy_price_eur_kwh": energy_price,
                                "incremental_interface_threshold_eur": max_inc,
                                "positive_threshold": max_inc > 0,
                                "ev_architecture": er.architecture,
                                "battery_kwh": er.capacity_kwh,
                                "n_ev": er.n_ev,
                                "policy_id": er.policy_id,
                                "risk_upper": er.risk_upper,
                                "ev_cost_upper_at_existing_interface": zero_u[j],
                                "stationary_capital_lower_eur_year": b_lower,
                                "stationary_cost_upper_eur_year": bcostu[ib],
                            }
                        )
                    for interface in interfaces:
                        valueu = float(zero_u[j] + crf(cfg) * interface)
                        valuem = float(
                            ecap[j]
                            + fee[j]
                            + cfg.annual_frequency * (em[j] @ cv)
                            + crf(cfg) * interface
                        )
                        rows.append(
                            {
                                "context": ctx,
                                "payment_model": model,
                                "grid_price_eur_kwh": grid_price,
                                "ev_energy_price_eur_kwh": energy_price,
                                "incremental_interface_eur": interface,
                                "architecture": er.architecture,
                                "arch": er.arch,
                                "capacity_kwh": er.capacity_kwh,
                                "n_ev": er.n_ev,
                                "policy_id": er.policy_id,
                                "model_risk": er.model_risk,
                                "risk_upper": er.risk_upper,
                                "annual_cost_mean_eur": valuem,
                                "annual_cost_upper_eur": valueu,
                                "ev_delivered_kwh_per_outage_mean": em[j, 2],
                                "grid_refill_kwh_per_outage_mean": em[j, 4],
                                "stationary_battery_kwh": br.capacity_kwh,
                                "stationary_cost_mean_eur": bcostm,
                                "stationary_cost_upper_eur": bcostu[ib],
                                "stationary_capital_lower_eur": b_lower,
                                "lower_upper_cost_criterion_winner": er.architecture
                                if valueu < bcostu[ib]
                                else "Stationary",
                                "cost_advantage_certified_vs_stationary_lower_bound": valueu
                                < b_lower,
                                "selection_scope": "Minimum upper cost over retained independently risk-qualified designs; fixed behavior; not unrestricted optimality.",
                            }
                        )
    frame = pd.DataFrame(rows)
    threshold = pd.DataFrame(thresholds)
    assert (frame.risk_upper <= cfg.risk + 1e-12).all()
    assert (frame.annual_cost_upper_eur + 1e-9 >= frame.annual_cost_mean_eur).all()
    frame.to_csv(out / "energy_price_interface_sensitivity.csv", index=False)
    threshold.to_csv(out / "conservative_interface_break_even.csv", index=False)
    # The legacy registration/request sensitivity remains complementary.
    (out / "ENERGY_SENSITIVITY_PROTOCOL.json").write_text(
        json.dumps(
            {
                "risk_target": cfg.risk,
                "loss_of_communication_monetized": False,
                "incremental_interface_cost_eur": list(interfaces),
                "interface_cost_is_one_off": True,
                "ev_energy_price_range_eur_kwh": [0, 2],
                "site_grid_price_cases_eur_kwh": [0, 0.25, 0.5],
                "primary_plot_site_grid_price_eur_kwh": cfg.grid_energy_eur_kwh,
                "energy_only_zero_fees": [
                    "annual enrollment",
                    "request",
                    "acceptance",
                    "commitment",
                ],
                "energy_only_still_pays": [
                    "battery annual capital",
                    "incremental interface annual capital",
                    "EV-delivered bus energy",
                    "site grid refill energy",
                ],
                "energy_price_is_all_in_EV_service_payment": True,
                "EV_degradation_travel_not_charged_twice": True,
                "availability_responds_to_price": False,
                "conditional_availability_not_a_contract_acceptance_prediction": True,
                "risk_and_component_bounds_simultaneous_across_retained_candidates": True,
                "tariff_selection_retrained_on_training": list(ENERGY_TARIFF_ANCHORS),
                "qualification_seed": cfg.qualification_seed,
            },
            indent=2,
        )
    )
    return frame, threshold


def clustered_interval(values, days, draws, seed):
    values = np.asarray(values, float)
    days = np.asarray(days)
    _, inv = np.unique(days, return_inverse=True)
    m = inv.max() + 1
    sums = np.bincount(inv, weights=values)
    sizes = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(m, size=(draws, m))
    means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return float(np.mean(values)), *np.quantile(means, [0.025, 0.975])
