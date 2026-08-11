"""
Headless scenario analysis for server_simulator.py.

Runs three experiments and prints stats tables:
  A. Steady-state summary of the 8 dashboard scenarios.
  B. Load sweep (arrival multiplier) on the Baseline scenario.
  C. Failure injection (disk / NIC TX / CPU) on Baseline with recovery.

Usage:  python scenario_analysis.py
"""

import numpy as np

from server_simulator import ServerDynamicsSimulator, FailureEvent

WORK = {
    "GET":     (1.0, 1.0, 0.01, 4 / 1024, 0.5),
    "AUTH":    (3.0, 0.1, 0.02, 0.5 / 1024, 5.0),
    "UPLOAD":  (0.5, 5.0, 0.5, 1 / 1024, 1.0),
    "AI_TASK": (50.0, 1.0, 0.01, 0.5 / 1024, 50.0),
    "STREAM":  (1.0, 1.0, 0.01, 0.25, 0.5),
}

# ----------------------------------------------------------------------------
# Behavioral scenario catalog: deliberate PASS (healthy) and FAIL (saturated)
# cases across every bottleneck resource, plus time-varying-load and
# failure-injection scenarios. Spec format per request class:
#     [rate, locality, working_set_mb, object_size_mb]
# where `rate` may be a float (constant req/s) or a callable lambda(t) for
# time-varying load. Verdicts below were verified against the model (health
# >= 50% after warmup = PASS).
# ----------------------------------------------------------------------------

SCENARIOS = {
    # ---- PASS: healthy headroom --------------------------------------------
    "Baseline": {
        "GET":     [4000, 0.85, 2048, 0.25],
        "AUTH":    [1000, 0.20, 256, 0.01],
        "UPLOAD":  [100,  0.05, 1024, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Light Load": {
        "GET":     [400,  0.85, 1024, 0.25],
        "AUTH":    [50,   0.20, 128, 0.01],
        "UPLOAD":  [20,   0.05, 512, 2.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Medium Healthy": {
        "GET":     [2500, 0.85, 2048, 0.25],
        "AUTH":    [300,  0.20, 256, 0.01],
        "UPLOAD":  [100,  0.05, 1024, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Heavy But Healthy": {
        "GET":     [4500, 0.85, 2048, 0.25],
        "AUTH":    [500,  0.20, 256, 0.01],
        "UPLOAD":  [150,  0.05, 1024, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Cache Dominant": {
        "GET":     [6000, 0.98, 1024, 0.25],
        "AUTH":    [500,  0.90, 128, 0.01],
        "UPLOAD":  [20,   0.80, 256, 2.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Big-RAM Healthy": {
        "GET":     [3000, 0.95, 2048, 0.25],
        "AUTH":    [1000, 0.90, 1024, 0.01],
        "UPLOAD":  [200,  0.80, 1024, 5.0],
        "AI_TASK": [10,   0.50, 1024, 1.0],
    },
    "Near-Knee CPU": {
        "GET":     [5000, 0.85, 2048, 0.25],
        "AUTH":    [700,  0.20, 256, 0.01],
        "UPLOAD":  [100,  0.05, 1024, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },

    # ---- FAIL: single-resource saturation ----------------------------------
    "CPU Saturated": {
        "GET":     [6500, 0.70, 4096, 0.25],
        "AUTH":    [1000, 0.30, 512, 0.01],
        "UPLOAD":  [100,  0.05, 1024, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "AI Burst Overload": {
        "GET":     [3000, 0.80, 2048, 0.25],
        "AUTH":    [300,  0.20, 256, 0.01],
        "UPLOAD":  [50,   0.05, 1024, 5.0],
        "AI_TASK": [120,  0.50, 8192, 2.0],
    },
    "IOPS Saturated": {
        "GET":     [2000, 0.05, 8192, 0.25],
        "AUTH":    [300,  0.05, 1024, 0.01],
        "UPLOAD":  [900,  0.01, 8192, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "RX Saturated": {
        "GET":     [14000, 0.80, 4096, 0.25],
        "AUTH":    [2500, 0.30, 512, 0.01],
        "UPLOAD":  [300,  0.10, 2048, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "TX Saturated": {
        "GET":     [2000, 0.85, 2048, 0.25],
        "STREAM":  [6000, 0.85, 2048, 1.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Memory Pressure": {
        "GET":     [3000, 0.90, 20000, 1.0],
        "AUTH":    [800,  0.60, 6000, 0.05],
        "UPLOAD":  [200,  0.20, 12000, 10.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },

    # ---- FAIL: cache / compound overload -----------------------------------
    "Cache Thrash": {
        "GET":     [7000, 0.95, 40000, 0.25],
        "AUTH":    [1000, 0.90, 8000, 0.01],
        "UPLOAD":  [200,  0.80, 16000, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "Compound Overload": {
        "GET":     [6000, 0.05, 8192, 0.25],
        "AUTH":    [800,  0.05, 2048, 0.01],
        "UPLOAD":  [500,  0.01, 8192, 5.0],
        "AI_TASK": [0,    0.00, 512, 1.0],
    },
    "All Out": {
        "GET":     [8000, 0.60, 8192, 1.0],
        "AUTH":    [2000, 0.20, 1024, 0.05],
        "UPLOAD":  [500,  0.05, 8192, 8.0],
        "AI_TASK": [150,  0.30, 4096, 2.0],
    },
}

# FAIL subset used by the outlier scan (experiment D).
STRESS_SCENARIOS = {
    k: SCENARIOS[k] for k in [
        "CPU Saturated", "AI Burst Overload", "IOPS Saturated",
        "RX Saturated", "TX Saturated", "Memory Pressure",
        "Cache Thrash", "Compound Overload", "All Out",
    ]
}


def _spike(t):
    return 5000.0 + 9000.0 * np.exp(-max(0.0, t - 15.0) ** 2 / 2.0) if t >= 15 else 5000.0


def _ramp(t):
    return 5000.0 * min(1.0, max(0.0, (t - 5) / 25.0)) if t >= 5 else 0.0


def _step(t):
    return 7000.0 if t >= 40 else 2500.0


def _saw(t):
    return 4000.0 + 4000.0 * abs(((t / 30.0) % 2) - 1.0)


# Time-varying load. First element of each spec is a callable lambda(t).
TRANSIENT_SCENARIOS = {
    "Flash Spike": {
        "GET":     [_spike, 0.85, 2048, 0.25],
        "AUTH":    [500,   0.20, 256, 0.01],
        "UPLOAD":  [50,    0.05, 1024, 5.0],
        "AI_TASK": [0,     0.00, 512, 1.0],
    },
    "Ramp Up": {
        "GET":     [_ramp, 0.85, 2048, 0.25],
        "AUTH":    [200,   0.20, 256, 0.01],
        "UPLOAD":  [50,    0.05, 1024, 5.0],
        "AI_TASK": [0,     0.00, 512, 1.0],
    },
    "Step Up & Hold": {
        "GET":     [_step, 0.85, 2048, 0.25],
        "AUTH":    [300,   0.20, 256, 0.01],
        "UPLOAD":  [50,    0.05, 1024, 5.0],
        "AI_TASK": [0,     0.00, 512, 1.0],
    },
    "Sawtooth": {
        "GET":     [_saw, 0.85, 2048, 0.25],
        "AUTH":    [300,   0.20, 256, 0.01],
        "UPLOAD":  [50,    0.05, 1024, 5.0],
        "AI_TASK": [0,     0.00, 512, 1.0],
    },
}

TRANSIENT_T_END = {
    "Flash Spike": 60.0,
    "Ramp Up": 70.0,
    "Step Up & Hold": 100.0,
    "Sawtooth": 100.0,
}

# Failure injection on chosen bases. recovery=None means the failure persists.
FAILURE_SCENARIOS = [
    {"name": "disk_fail no recovery",      "kind": "disk_fail",
     "params": {"residual_iops": 0.0},  "recovery": None, "base": "Baseline"},
    {"name": "disk_fail recover",          "kind": "disk_fail",
     "params": {"residual_iops": 50.0}, "recovery": 50.0, "base": "Baseline"},
    {"name": "gc_stall partial long",      "kind": "gc_stall",
     "params": {"stall_tau": 1e6, "residual_work": 0.25},
     "recovery": 60.0, "base": "Baseline"},
    {"name": "nic_tx_down on RX overload", "kind": "nic_tx_down",
     "params": {}, "recovery": 50.0, "base": "RX Saturated"},
    {"name": "nic_rx_down",                "kind": "nic_rx_down",
     "params": {}, "recovery": 50.0, "base": "Baseline"},
    {"name": "cpu_fail 6/8 on Cache Dom",  "kind": "cpu_fail",
     "params": {"cores_lost": 6.0, "work_per_core": 1000.0},
     "recovery": 50.0, "base": "Cache Dominant"},
    {"name": "process_crash cold start",   "kind": "process_crash",
     "params": {}, "recovery": 50.0, "base": "Medium Healthy"},
    {"name": "compound disk + cpu",        "kind": "compound",
     "params": {"disk": {"residual_iops": 500.0},
                "cpu": {"cores_lost": 2.0, "work_per_core": 1000.0}},
     "recovery": 50.0, "base": "Baseline"},
]


def outlier_flags(s):
    """Flag a steady-state metric dict for outlier behaviour."""
    def pct(k):
        return s.get(k, 0.0) * 100.0
    flags = []
    if pct("system_health") < 50.0:
        flags.append("DEGRADED")
    for key, tag in [("cpu_util", "CPU"), ("io_util", "IO"), ("mem_util", "MEM"),
                     ("rx_util", "RX"), ("tx_util", "TX")]:
        if pct(key) > 105.0:
            flags.append(f"{tag}>100%")
    if s.get("latency_estimate", 0.0) > 5.0:
        flags.append(f"LAT={s['latency_estimate']:.0f}s")
    if s.get("M_swap", 0.0) > 1.0:
        flags.append("SWAP")
    if s.get("tcp_drops", 0.0) > 0.0:
        flags.append("NETDROP")
    if s.get("tx_drop_ratio", 0.0) > 0.01:
        flags.append("TXDROP")
    if s.get("locality_rate", 0.0) > 0.5 and s.get("cache_hit_rate", 0.0) < 0.2:
        flags.append("THRASH")
    return "; ".join(flags) if flags else "OK"


def build_scenario(name, spec, arrival_multiplier=1.0, cpu_cap=8000.0,
                   disk_iops=5000.0, net_cap=15000.0, ram=16384.0,
                   locality_bias=0.0, object_scale=1.0):
    sim = ServerDynamicsSimulator(
        mu_0=cpu_cap, M_total=ram, M_app_base=512.0,
        mu_rx_max_reqs=net_cap, mu_tx_max_mb=1250.0,
        IOPS_max=disk_iops, Swap_max=2048.0,
        mem_pressure_scale_mb=512.0, queue_admission_scale=1000.0,
    )
    for req, (rate, locality, ws, obj) in spec.items():
        if callable(rate):
            fn = rate
        else:
            r0 = float(rate) * arrival_multiplier
            if r0 <= 0:
                continue
            fn = lambda t, r=r0: r
        w, nops, rx, tx, mem = WORK[req]
        locality = np.clip(float(locality) + locality_bias, 0.0, 1.0)
        obj = float(obj) * object_scale
        sim.register_request_type(
            req,
            fn,
            w, nops, rx, tx, mem,
            locality_rate=float(locality),
            working_set_mb=float(ws),
            cacheable=True,
            object_size_mb=float(obj),
        )
    return sim


def steady_state(sim, t_end=80.0, warmup=60.0, dt=0.2):
    rows = list(sim.run(t_end, dt=dt))
    mask = np.array([r["t"] >= warmup for r in rows])
    if not mask.any():
        mask = np.ones(len(rows), dtype=bool)
    sel = [r for r, m in zip(rows, mask) if m]
    return {k: float(np.mean([r[k] for r in sel])) for k in sel[0]
            if isinstance(sel[0][k], (int, float))}


def fmt(x, digits=1):
    return f"{x:,.{digits}f}"


# ---------------------------------------------------------------- A: scenarios
def experiment_scenarios():
    print("=" * 120)
    print("A. STEADY-STATE SCENARIO SUMMARY  (80s run, avg of last 20s)")
    print("=" * 120)
    keys = ["p_tx_req", "latency_estimate", "cpu_util", "io_util",
            "rx_util", "tx_util", "mem_util", "cache_hit_rate",
            "tcp_drops", "M_total_used", "M_swap", "system_health"]
    hdr = ["scenario", "tput req/s", "lat s", "cpu%", "io%", "rx%",
           "tx%", "mem%", "hit%", "drops/s", "memMB", "swapMB", "health"]
    print(f"{'':8s}" + "".join(f"{h:>11s}" for h in hdr))
    for name, spec in SCENARIOS.items():
        sim = build_scenario(name, spec)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        row = [
            name[:18],
            fmt(s["p_tx_req"], 0),
            fmt(s["latency_estimate"], 2),
            fmt(pct("cpu_util"), 1),
            fmt(pct("io_util"), 1),
            fmt(pct("rx_util"), 1),
            fmt(pct("tx_util"), 1),
            fmt(pct("mem_util"), 1),
            fmt(pct("cache_hit_rate"), 1),
            fmt(s["tcp_drops"], 0),
            fmt(s["M_total_used"], 0),
            fmt(s["M_swap"], 0),
            fmt(pct("system_health"), 1),
        ]
        print(f"{'':8s}" + "".join(f"{c:>11s}" for c in row))


# ---------------------------------------------------------------- B: load sweep
def experiment_load_sweep():
    print()
    print("=" * 120)
    print("B. LOAD SWEEP ON BASELINE  (arrival multiplier vs steady state)")
    print("=" * 120)
    hdr = ["mult", "offered", "tput", "lat s", "cpu%", "io%", "rx%", "tx%",
           "mem%", "hit%", "drops/s", "health"]
    print("".join(f"{h:>11s}" for h in hdr))
    for mult in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
        sim = build_scenario("Baseline", SCENARIOS["Baseline"],
                             arrival_multiplier=mult)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        offered = sum(v[0] for v in SCENARIOS["Baseline"].values()) * mult
        row = [fmt(mult, 2), fmt(offered, 0), fmt(s["p_tx_req"], 0),
               fmt(s["latency_estimate"], 2), fmt(pct("cpu_util"), 1),
               fmt(pct("io_util"), 1), fmt(pct("rx_util"), 1),
               fmt(pct("tx_util"), 1), fmt(pct("mem_util"), 1),
               fmt(pct("cache_hit_rate"), 1), fmt(s["tcp_drops"], 0),
               fmt(pct("system_health"), 1)]
        print("".join(f"{c:>11s}" for c in row))


# -------------------------------------------------------- C: failure injection
FAILS = {
    "disk_fail": {"residual_iops": 50.0},
    "nic_tx_down": {},
    "nic_rx_down": {},
    "cpu_fail": {"cores_lost": 4.0, "work_per_core": 1000.0},
    "process_crash": {},
    "gc_stall": {"stall_tau": 1e6, "residual_work": 0.0},
    "compound": {"disk": {"residual_iops": 500.0},
                 "cpu": {"cores_lost": 2.0, "work_per_core": 1000.0}},
}


def experiment_failures():
    print()
    print("=" * 120)
    print("C. FAILURE INJECTION ON BASELINE  (fail @40s, recover @50s)")
    print("=" * 120)
    hdr = ["failure", "base tput", "min tput", "lat@nadir", "queue@nadir",
           "min health", "tput 10s", "tput 30s", "lat 10s", "lat 30s",
           "tput@80%", "backlog@rec"]
    print("".join(f"{h:>12s}" for h in hdr))
    for kind, params in FAILS.items():
        sim = build_scenario("Baseline", SCENARIOS["Baseline"])
        if kind == "compound":
            sim.schedule_failure(FailureEvent(40.0, "disk_fail",
                                              params["disk"],
                                              recovery_time=50.0))
            sim.schedule_failure(FailureEvent(40.0, "cpu_fail",
                                              params["cpu"],
                                              recovery_time=50.0))
        else:
            sim.schedule_failure(FailureEvent(40.0, kind, params,
                                              recovery_time=50.0))
        rows = list(sim.run(130.0, dt=0.2))
        t = np.array([r["t"] for r in rows])
        tp = np.array([r["p_tx_req"] for r in rows])
        lat = np.array([r["latency_estimate"] for r in rows])
        hlt = np.array([r["system_health"] for r in rows])
        q = np.array([r["Q_cpu"] + r["Q_io"] + r["Q_net"] for r in rows])
        base = float(np.mean(tp[(t >= 30) & (t < 40)]))
        fail = (t >= 40) & (t < 50)
        win = lambda lo, hi: (t >= lo) & (t < hi)
        lag = float("nan")
        for i in range(len(t)):
            if t[i] >= 50 and tp[i] >= 0.8 * base:
                lag = float(t[i]) - 50.0
                break
        backlog_at_rec = float(q[(t >= 49.9) & (t < 50.1)].max())
        row = [kind, fmt(base, 0), fmt(float(tp[fail].min()), 0),
               fmt(float(lat[fail].max()), 1),
               fmt(float(q[fail].max()), 0),
               fmt(100 * float(hlt[fail].min()), 1),
               fmt(float(np.mean(tp[win(60, 70)])), 0),
               fmt(float(np.mean(tp[win(80, 90)])), 0),
               fmt(float(np.mean(lat[win(60, 70)])), 2),
               fmt(float(np.mean(lat[win(80, 90)])), 2),
               fmt(lag, 2), fmt(backlog_at_rec, 0)]
        print("".join(f"{c:>12s}" for c in row))


# ------------------------------------------------- D: outlier scan, stress matrix
def experiment_outliers():
    print()
    print("=" * 120)
    print("D. STRESS-MATRIX OUTLIER SCAN  (80s run, avg of last 20s)")
    print("=" * 120)
    hdr = ["scenario", "tput", "lat s", "cpu%", "io%", "rx%", "tx%", "mem%",
           "hit%", "drops", "swap", "health", "FLAGS"]
    print("".join(f"{h:>10s}" for h in hdr))
    flagged = []
    for name, spec in STRESS_SCENARIOS.items():
        sim = build_scenario(name, spec)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        flags = outlier_flags(s)
        row = [name[:16], fmt(s["p_tx_req"], 0), fmt(s["latency_estimate"], 1),
               fmt(pct("cpu_util"), 0), fmt(pct("io_util"), 0),
               fmt(pct("rx_util"), 0), fmt(pct("tx_util"), 0),
               fmt(pct("mem_util"), 0), fmt(pct("cache_hit_rate"), 0),
               fmt(s["tcp_drops"], 0), fmt(s["M_swap"], 0),
               fmt(pct("system_health"), 0), flags]
        print("".join(f"{c:>10s}" for c in row))
        if flags != "OK":
            flagged.append((name, flags))
    print()
    print("  Outliers flagged: " + (", ".join(f"{n} [{f}]" for n, f in flagged)
                                    if flagged else "none"))
    return flagged


# ----------------------------------------------------- E: capacity sweeps
def experiment_sweeps():
    print()
    print("=" * 120)
    print("E. CAPACITY SWEEPS  (find saturation knees)")
    print("=" * 120)

    print("\n  E1. RAM size vs Memory Pressure scenario")
    hdr = ["RAM MB", "mem%", "swap", "tput", "lat s", "hit%", "health"]
    print("".join(f"{h:>10s}" for h in hdr))
    for ram in [4096, 8192, 16384, 32768]:
        sim = build_scenario("Memory Pressure", SCENARIOS["Memory Pressure"],
                             ram=ram)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        print("".join(f"{c:>10s}" for c in [fmt(ram, 0), fmt(pct("mem_util"), 1),
              fmt(s["M_swap"], 0), fmt(s["p_tx_req"], 0),
              fmt(s["latency_estimate"], 1), fmt(pct("cache_hit_rate"), 1),
              fmt(pct("system_health"), 1)]))

    print("\n  E2. Disk IOPS vs IOPS Saturated scenario")
    hdr = ["IOPS", "io%", "tput", "lat s", "swap", "health"]
    print("".join(f"{h:>10s}" for h in hdr))
    for iops in [1000, 3000, 5000, 10000]:
        sim = build_scenario("IOPS Saturated", SCENARIOS["IOPS Saturated"],
                             disk_iops=iops)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        print("".join(f"{c:>10s}" for c in [fmt(iops, 0), fmt(pct("io_util"), 1),
              fmt(s["p_tx_req"], 0), fmt(s["latency_estimate"], 1),
              fmt(s["M_swap"], 0), fmt(pct("system_health"), 1)]))

    print("\n  E3. Object size scale on Baseline")
    hdr = ["obj x", "tput", "lat s", "io%", "mem%", "hit%", "txdrops", "health"]
    print("".join(f"{h:>10s}" for h in hdr))
    for oscale in [0.5, 1.0, 2.0, 8.0]:
        sim = build_scenario("Baseline", SCENARIOS["Baseline"],
                             object_scale=oscale)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        print("".join(f"{c:>10s}" for c in [fmt(oscale, 1), fmt(s["p_tx_req"], 0),
              fmt(s["latency_estimate"], 1), fmt(pct("io_util"), 1),
              fmt(pct("mem_util"), 1), fmt(pct("cache_hit_rate"), 1),
              fmt(s["tx_drops_mb_s"], 3), fmt(pct("system_health"), 1)]))

    print("\n  E4. Locality bias on Cache Thrash scenario")
    hdr = ["loc delta", "hit%", "io%", "tput", "lat s", "health"]
    print("".join(f"{h:>10s}" for h in hdr))
    for bias in [-0.3, 0.0, 0.3, 0.6]:
        sim = build_scenario("Cache Thrash", SCENARIOS["Cache Thrash"],
                             locality_bias=bias)
        s = steady_state(sim)
        def pct(k):
            return s.get(k, 0.0) * 100.0
        print("".join(f"{c:>10s}" for c in [fmt(bias, 2), fmt(pct("cache_hit_rate"), 1),
              fmt(pct("io_util"), 1), fmt(s["p_tx_req"], 0),
              fmt(s["latency_estimate"], 1), fmt(pct("system_health"), 1)]))


# -------------------------------------------------- F: failure severity sweeps
def _fail_stats(sim, t_end=90.0):
    rows = list(sim.run(t_end, dt=0.2))
    t = np.array([r["t"] for r in rows])
    tp = np.array([r["p_tx_req"] for r in rows])
    hlt = np.array([r["system_health"] for r in rows])
    lat = np.array([r["latency_estimate"] for r in rows])
    base = float(np.mean(tp[(t >= 30) & (t < 40)]))
    fail = (t >= 40) & (t < 50)
    return (base, float(tp[fail].min()),
            100.0 * (base - float(tp[fail].min())) / max(base, 1e-9),
            100.0 * float(hlt[fail].min()), float(lat[fail].max()))


def experiment_failure_severity():
    print()
    print("=" * 120)
    print("F. FAILURE SEVERITY SWEEPS  (fail @40s, recover @50s)")
    print("=" * 120)

    print("\n  F1. disk_fail residual IOPS")
    hdr = ["residual", "base", "min", "loss%", "health%", "lat@nadir"]
    print("".join(f"{h:>10s}" for h in hdr))
    for resid in [0.0, 50.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0]:
        sim = build_scenario("Baseline", SCENARIOS["Baseline"])
        sim.schedule_failure(FailureEvent(40.0, "disk_fail",
                                          {"residual_iops": resid},
                                          recovery_time=50.0))
        b, mn, loss, h, l = _fail_stats(sim)
        print("".join(f"{c:>10s}" for c in [fmt(resid, 0), fmt(b, 0), fmt(mn, 0),
              fmt(loss, 1), fmt(h, 1), fmt(l, 1)]))

    print("\n  F2. cpu_fail cores lost (of 8)")
    hdr = ["cores", "base", "min", "loss%", "health%", "lat@nadir"]
    print("".join(f"{h:>10s}" for h in hdr))
    for cores in [1, 2, 4, 6, 7]:
        sim = build_scenario("Baseline", SCENARIOS["Baseline"])
        sim.schedule_failure(FailureEvent(40.0, "cpu_fail",
                                          {"cores_lost": cores,
                                           "work_per_core": 1000.0},
                                          recovery_time=50.0))
        b, mn, loss, h, l = _fail_stats(sim)
        print("".join(f"{c:>10s}" for c in [fmt(cores, 0), fmt(b, 0), fmt(mn, 0),
              fmt(loss, 1), fmt(h, 1), fmt(l, 1)]))

    print("\n  F3. gc_stall residual work fraction (0.0 = full stop-the-world)")
    hdr = ["residual", "base", "min", "loss%", "health%", "lat@nadir", "M_app@rec"]
    print("".join(f"{h:>10s}" for h in hdr))
    for resid in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sim = build_scenario("Baseline", SCENARIOS["Baseline"])
        sim.schedule_failure(FailureEvent(40.0, "gc_stall",
                                          {"stall_tau": 1e6, "residual_work": resid},
                                          recovery_time=50.0))
        rows = list(sim.run(90.0, dt=0.2))
        t = np.array([r["t"] for r in rows])
        tp = np.array([r["p_tx_req"] for r in rows])
        hlt = np.array([r["system_health"] for r in rows])
        lat = np.array([r["latency_estimate"] for r in rows])
        mapp = np.array([r["M_app"] for r in rows])
        fail = (t >= 40) & (t < 50)
        base = float(np.mean(tp[(t >= 30) & (t < 40)]))
        mn = float(tp[fail].min())
        loss = 100.0 * (base - mn) / max(base, 1e-9)
        h = 100.0 * float(hlt[fail].min())
        l = float(lat[fail].max())
        rec = float(mapp[(t >= 49.9) & (t < 50.1)].max())
        print("".join(f"{c:>10s}" for c in [fmt(resid, 2), fmt(base, 0), fmt(mn, 0),
              fmt(loss, 1), fmt(h, 1), fmt(l, 1), fmt(rec, 0)]))


# ------------------------------------------------ G: scenario verdict table
def scenario_verdict(s):
    """PASS/FAIL verdict with the dominant bottleneck resource and flags."""
    pct = lambda k: s.get(k, 0.0) * 100.0
    utils = [("cpu_util", "CPU"), ("io_util", "IOPS"), ("rx_util", "RX"),
             ("tx_util", "TX"), ("mem_util", "MEM")]
    dom_pct, dom = max(((pct(k), n) for k, n in utils), key=lambda kv: kv[0])
    verdict = "PASS" if pct("system_health") >= 50.0 else "FAIL"
    reasons = []
    if verdict == "FAIL":
        if pct("cpu_util") > 80:  reasons.append("CPU>80")
        if pct("io_util") > 80:   reasons.append("IOPS>80")
        if pct("rx_util") > 90:   reasons.append("RX>90")
        if pct("tx_util") > 90:   reasons.append("TX>90")
        if pct("mem_util") > 90:  reasons.append("MEM>90")
        if s.get("M_swap", 0.0) > 1.0:          reasons.append("SWAP")
        if s.get("tcp_drops", 0.0) > 0.0:       reasons.append("NETDROP")
        if s.get("tx_drop_ratio", 0.0) > 0.01:  reasons.append("TXDROP")
        if s.get("latency_estimate", 0.0) > 5.0: reasons.append("LAT")
        flag = "; ".join(reasons) if reasons else "?"
    else:
        flag = f"headroom @ {dom} {dom_pct:.0f}%"
    return verdict, dom, dom_pct, flag


def experiment_verdicts():
    print()
    print("=" * 120)
    print("G. SCENARIO VERDICT TABLE  (80s run, avg of last 20s)")
    print("=" * 120)
    hdr = ["scenario", "VERDICT", "dom res", "tput", "lat s", "cpu%", "io%",
           "rx%", "tx%", "mem%", "hit%", "drops", "swap", "health", "why"]
    print("".join(f"{h:>11s}" for h in hdr))
    n_pass = n_fail = 0
    for name, spec in SCENARIOS.items():
        s = steady_state(build_scenario(name, spec))
        pct = lambda k: s.get(k, 0.0) * 100.0
        verdict, dom, dom_pct, why = scenario_verdict(s)
        if verdict == "PASS":
            n_pass += 1
        else:
            n_fail += 1
        why = " " + why
        row = [name[:18], verdict, f"{dom} {dom_pct:.0f}%",
               fmt(s["p_tx_req"], 0), fmt(s["latency_estimate"], 1),
               fmt(pct("cpu_util"), 0), fmt(pct("io_util"), 0),
               fmt(pct("rx_util"), 0), fmt(pct("tx_util"), 0),
               fmt(pct("mem_util"), 0), fmt(pct("cache_hit_rate"), 0),
               fmt(s["tcp_drops"], 0), fmt(s["M_swap"], 0),
               fmt(pct("system_health"), 0), why]
        print("".join(f"{c:>11s}" for c in row))
    print()
    print(f"  Totals: {n_pass} PASS / {n_fail} FAIL / {n_pass + n_fail} scenarios")
    return n_pass, n_fail


# ------------------------------------------- H: transient-load scenarios
def experiment_transients():
    print()
    print("=" * 120)
    print("H. TRANSIENT-LOAD SCENARIOS  (time-varying arrivals)")
    print("=" * 120)
    hdr = ["scenario", "t_end", "off min", "off max", "tput min", "tput max",
           "lat max", "health min", "health end", "drops tot", "final tput"]
    print("".join(f"{h:>11s}" for h in hdr))
    for name, spec in TRANSIENT_SCENARIOS.items():
        sim = build_scenario(name, spec)
        rows = list(sim.run(TRANSIENT_T_END[name], dt=0.2))
        t = np.array([r["t"] for r in rows])
        off = np.array([r["R_total"] for r in rows])
        tp = np.array([r["p_tx_req"] for r in rows])
        lat = np.array([r["latency_estimate"] for r in rows])
        hlt = np.array([r["system_health"] for r in rows])
        dr = np.array([r["tcp_drops"] for r in rows])
        row = [name[:18], fmt(TRANSIENT_T_END[name], 0),
               fmt(float(off.min()), 0), fmt(float(off.max()), 0),
               fmt(float(tp.min()), 0), fmt(float(tp.max()), 0),
               fmt(float(lat.max()), 1), fmt(100 * float(hlt.min()), 0),
               fmt(100 * float(hlt[-1]), 0), fmt(float(dr.sum()), 0),
               fmt(float(tp[-1]), 0)]
        print("".join(f"{c:>11s}" for c in row))


# ------------------------------------------- I: failure scenarios
def _schedule_compound(sim, entry):
    t_fail = 40.0
    if entry["kind"] == "compound":
        sim.schedule_failure(FailureEvent(t_fail, "disk_fail",
                                          entry["params"]["disk"],
                                          recovery_time=entry["recovery"]))
        sim.schedule_failure(FailureEvent(t_fail, "cpu_fail",
                                          entry["params"]["cpu"],
                                          recovery_time=entry["recovery"]))
    else:
        sim.schedule_failure(FailureEvent(t_fail, entry["kind"],
                                          entry["params"],
                                          recovery_time=entry["recovery"]))


def experiment_failure_scenarios():
    print()
    print("=" * 120)
    print("I. FAILURE SCENARIOS  (fail @40s on chosen bases)")
    print("=" * 120)
    hdr = ["failure", "base", "min tput", "loss%", "health%", "lat@nadir",
           "rec@lag", "backlog", "end health", "end tput"]
    print("".join(f"{h:>12s}" for h in hdr))
    for entry in FAILURE_SCENARIOS:
        base = entry["base"]
        sim = build_scenario(base, SCENARIOS[base])
        _schedule_compound(sim, entry)
        t_fail = 40.0
        t_end = 100.0 if entry["recovery"] else 140.0
        rows = list(sim.run(t_end, dt=0.2))
        t = np.array([r["t"] for r in rows])
        tp = np.array([r["p_tx_req"] for r in rows])
        lat = np.array([r["latency_estimate"] for r in rows])
        hlt = np.array([r["system_health"] for r in rows])
        q = np.array([r["Q_cpu"] + r["Q_io"] + r["Q_net"] for r in rows])
        base_tput = float(np.mean(tp[(t >= 30) & (t < 40)]))
        fail_mask = t >= 40
        if entry["recovery"] is not None:
            fail_mask &= t < entry["recovery"]
        nadir = float(tp[fail_mask].min())
        loss = 100.0 * (base_tput - nadir) / max(base_tput, 1e-9)
        if entry["recovery"] is None:
            lag = "never"
            backlog = float(q[fail_mask].max())
        else:
            rec = entry["recovery"]
            lag = float("nan")
            for i in range(len(t)):
                if t[i] >= rec and tp[i] >= 0.8 * base_tput:
                    lag = float(t[i]) - rec
                    break
            lag = fmt(lag, 2) if lag == lag else "no"
            backlog = float(q[(t >= rec - 0.1) & (t < rec + 0.1)].max())
        label = f"{entry['name']} @ {base}"
        row = [label[:42], fmt(base_tput, 0), fmt(nadir, 0), fmt(loss, 1),
               fmt(100 * float(hlt[fail_mask].min()), 1),
               fmt(float(lat[fail_mask].max()), 1), lag,
               fmt(backlog, 0),
               fmt(100 * float(hlt[-1]), 1), fmt(float(tp[-1]), 0)]
        print("".join(f"{c:>12s}" for c in row))


if __name__ == "__main__":
    experiment_scenarios()
    experiment_load_sweep()
    experiment_failures()
    experiment_outliers()
    experiment_sweeps()
    experiment_failure_severity()
    experiment_verdicts()
    experiment_transients()
    experiment_failure_scenarios()
