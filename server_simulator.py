import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class FailureEvent:
    """Scheduled capacity/state change with optional linear recovery."""
    time: float
    kind: str
    params: dict = field(default_factory=dict)
    recovery_time: Optional[float] = None
    recovery_params: dict = field(default_factory=dict)
    fired: bool = False
    recovered: bool = False
    saved_state: Optional[dict] = None
    failed_state: Optional[dict] = None
    recovery_started_at: Optional[float] = None


class ServerDynamicsSimulator:
    """
    Dimensionally consistent hybrid fluid model of a request-serving server.

    Scope deliberately excludes temperature/thermal behavior.

    State (for N request classes):
      Q_net[i] : requests waiting for network admission/dispatch [req]
      Q_cpu[i] : requests waiting for CPU [req]
      Q_io[i]  : outstanding application I/O operations [IO]
      Q_tx[i]  : response bytes waiting for transmission [MB]
      M_app    : persistent application memory [MB]
      M_cache  : cache memory [MB]
      M_swap   : swapped memory [MB]
      D_wear   : normalized storage wear [dimensionless]
      mu_eff   : effective CPU work capacity [work/s]

    Request class parameters:
      w_cpu       CPU work/request [work/req]
      n_ops       application I/O operations/request [IO/req]
      rx_mb       input bytes/request [MB/req]
      tx_mb       response bytes/request [MB/req]
      mem_exec_mb transient execution memory/request [MB/req]

    Important modeling choices:
      * CPU capacity is enforced in WORK/s, not request/s derived from an
        arrival-weighted average. For service rates x_i:
            sum_i(x_i * w_i) <= mu_eff
      * Application and swap I/O share the disk's finite IOPS capacity.
      * Cache growth is driven by completed application requests, not swap I/O.
      * The TX send buffer is bounded (tx_queue_limit_mb); overflow bytes are
        dropped like network admission, so an outage cannot build an unbounded queue.
      * Execution memory is split: in-flight occupancy is transient (M_exec, reported
        separately, never accumulated), while a small garbage-survival fraction
        (garbage_survival_rate) accumulates in M_app until GC reclaims it (tau_app).
        This gives tau_app an inflow so gc_stall is observable instead of a no-op.
      * Memory reclaim rates are explicit MB/s parameters.
      * No temperature state, thermal throttling, or thermal equations exist.
      * Latency is a fluid/Little's-law estimate, not per-request tracing.
    """

    def __init__(
        self,
        mu_0=8000.0,                 # CPU work/s
        M_total=16384.0,             # MB
        M_app_base=512.0,            # MB
        mu_rx_max_reqs=15000.0,      # req/s
        mu_tx_max_mb=1250.0,         # MB/s
        IOPS_max=5000.0,             # IO/s
        Swap_max=2048.0,             # MB
        tau_c=0.05,                  # retained for API compatibility
        alpha_load=0.0,               # retained for API compatibility; inactive
        beta_load=1.0,                # retained for API compatibility
        alpha_mem=0.0,                # retained for API compatibility; inactive
        tcp_queue_limit=20000.0,     # req
        tau_net=0.02,                # s
        tau_cpu_queue=0.10,          # s
        tau_io=0.10,                 # s
        tau_tx=0.10,                 # s
        tx_queue_limit_mb=128.0,     # MB, bounded send buffer (TX admission)
        tx_queue_scale_mb=16.0,      # MB, smoothness scale for TX admission
        max_latency_s=300.0,         # s, cap on the Little's-law latency estimate
        tau_app=5.0,                 # s, application-memory cleanup
        garbage_survival_rate=0.01,  # fraction of completed exec memory retained as garbage
        tau_swap=20.0,               # s, swap movement time constant
        swap_iops_cost=100.0,        # IO/MB of swap movement
        mem_pressure_scale_mb=512.0, # MB, smoothness scale
        queue_admission_scale=1000.0,# req, smoothness scale
        swap_pressure_threshold=0.90,
        swap_start_threshold=0.95,
        cache_fill_mb_per_completed_req=0.02,
        cache_reclaim_threshold=0.85,
        tau_cache_reclaim=2.0,
        recovery_duration=3.0,
    ):
        self.mu_0 = max(float(mu_0), 0.0)
        self.M_total = max(float(M_total), 1.0)
        self.M_app_base = max(float(M_app_base), 0.0)
        self.mu_rx_max = max(float(mu_rx_max_reqs), 0.0)
        self.mu_tx_max_mb = max(float(mu_tx_max_mb), 0.0)
        self.IOPS_max = max(float(IOPS_max), 0.0)
        self.Swap_max = max(float(Swap_max), 0.0)

        self.tau_c = max(float(tau_c), 1e-4)
        self.alpha_load = 0.0
        self.beta_load = max(float(beta_load), 0.0)
        self.alpha_mem = 0.0
        self.tcp_queue_limit = max(float(tcp_queue_limit), 1.0)
        self.tau_net = max(float(tau_net), 1e-4)
        self.tau_cpu_queue = max(float(tau_cpu_queue), 1e-4)
        self.tau_io = max(float(tau_io), 1e-4)
        self.tau_tx = max(float(tau_tx), 1e-4)
        self.tx_queue_limit_mb = max(float(tx_queue_limit_mb), 1.0)
        self.tx_queue_scale_mb = max(float(tx_queue_scale_mb), 1e-4)
        self.max_latency_s = max(float(max_latency_s), 1.0)
        self.tau_app = max(float(tau_app), 1e-4)
        self.garbage_survival_rate = max(float(garbage_survival_rate), 0.0)
        self.tau_swap = max(float(tau_swap), 1e-4)
        self.swap_iops_cost = max(float(swap_iops_cost), 0.0)
        self.mem_pressure_scale_mb = max(float(mem_pressure_scale_mb), 1.0)
        self.queue_admission_scale = max(float(queue_admission_scale), 1.0)
        self.swap_pressure_threshold = float(swap_pressure_threshold)
        self.swap_start_threshold = float(swap_start_threshold)
        self.cache_fill_mb_per_completed_req = max(float(cache_fill_mb_per_completed_req), 0.0)
        self.cache_reclaim_threshold = float(cache_reclaim_threshold)
        self.tau_cache_reclaim = max(float(tau_cache_reclaim), 1e-4)
        self.recovery_duration = max(float(recovery_duration), 1e-6)

        self.requests: Dict[str, dict] = {}
        self.failure_events = []
        self._active_failures = []
        self.reset_state()

    # ------------------------------ state ------------------------------
    def reset_state(self):
        self.t = 0.0
        n = len(self.requests)
        self.Q_net = np.zeros(n, dtype=float)
        self.Q_cpu = np.zeros(n, dtype=float)
        self.Q_io = np.zeros(n, dtype=float)
        self.Q_tx = np.zeros(n, dtype=float)
        self.M_app = self.M_app_base
        self.M_cache = 0.0
        self.M_swap = 0.0
        self.D_wear = 0.0
        self.mu_eff = self.mu_0
        self._active_failures = []
        for ev in self.failure_events:
            ev.fired = ev.recovered = False
            ev.saved_state = ev.failed_state = None
            ev.recovery_started_at = None

    def register_request_type(
        self, name, lambda_func, w_cpu, n_ops, rx_mb, tx_mb, mem_exec_mb,
        locality_rate=None, working_set_mb=None, cacheable=True, object_size_mb=None
    ):
        """Register a request class with aggregate cache-locality parameters."""
        self.requests[name] = {
            "lambda": lambda_func,
            "w_cpu": max(float(w_cpu), 1e-12),
            "n_ops": max(float(n_ops), 1e-9),
            "rx_mb": max(float(rx_mb), 0.0),
            "tx_mb": max(float(tx_mb), 0.0),
            "mem_exec_mb": max(float(mem_exec_mb), 0.0),
            "locality_rate": self.default_locality_rate if locality_rate is None else locality_rate,
            "working_set_mb": self.default_working_set_mb if working_set_mb is None else max(float(working_set_mb), 0.0),
            "cacheable": bool(cacheable),
            "object_size_mb": max(float(rx_mb if object_size_mb is None else object_size_mb), 0.0),
        }
        self.reset_state()

    def deregister_request_type(self, name):
        self.requests.pop(name, None)
        self.reset_state()

    def update_hardware(self, mu_0=None, M_total=None, M_app_base=None,
                        mu_rx_max_reqs=None, mu_tx_max_mb=None, IOPS_max=None):
        if mu_0 is not None:
            self.mu_0 = max(float(mu_0), 0.0)
        if M_total is not None:
            self.M_total = max(float(M_total), 1.0)
        if M_app_base is not None:
            self.M_app_base = max(float(M_app_base), 0.0)
        if mu_rx_max_reqs is not None:
            self.mu_rx_max = max(float(mu_rx_max_reqs), 0.0)
        if mu_tx_max_mb is not None:
            self.mu_tx_max_mb = max(float(mu_tx_max_mb), 0.0)
        if IOPS_max is not None:
            self.IOPS_max = max(float(IOPS_max), 0.0)

    def schedule_failure(self, event):
        self.failure_events.append(event)
        self.failure_events.sort(key=lambda e: e.time)

    # ------------------------------ traffic ----------------------------
    def _traffic(self, t):
        names = list(self.requests)
        n = len(names)
        if n == 0:
            z = np.zeros(0)
            return 0.0, z, z, z, z, z, z
        lam = np.maximum(np.array([self.requests[k]["lambda"](t) for k in names], float), 0.0)
        w = np.array([self.requests[k]["w_cpu"] for k in names], float)
        nops = np.array([self.requests[k]["n_ops"] for k in names], float)
        rx = np.array([self.requests[k]["rx_mb"] for k in names], float)
        tx = np.array([self.requests[k]["tx_mb"] for k in names], float)
        mem = np.array([self.requests[k]["mem_exec_mb"] for k in names], float)
        loc = np.array([self.requests[k]["locality_rate"](t) if callable(self.requests[k]["locality_rate"]) else self.requests[k]["locality_rate"] for k in names], float)
        loc = np.clip(loc, 0.0, 1.0)
        ws = np.array([self.requests[k]["working_set_mb"] for k in names], float)
        cacheable = np.array([1.0 if self.requests[k]["cacheable"] else 0.0 for k in names], float)
        obj = np.array([self.requests[k]["object_size_mb"] for k in names], float)
        return float(lam.sum()), lam, w, nops, rx, tx, mem, loc, ws, cacheable, obj

    # ------------------------------ failures ---------------------------
    def _fire_failure(self, ev):
        saved, failed = {}, {}
        if ev.kind == "disk_fail":
            saved["IOPS_max"] = self.IOPS_max
            self.IOPS_max = max(float(ev.params.get("residual_iops", 50.0)), 0.0)
            failed["IOPS_max"] = self.IOPS_max
        elif ev.kind == "nic_tx_down":
            saved["mu_tx_max_mb"] = self.mu_tx_max_mb
            self.mu_tx_max_mb = 0.0
            failed["mu_tx_max_mb"] = self.mu_tx_max_mb
        elif ev.kind == "nic_rx_down":
            saved["mu_rx_max"] = self.mu_rx_max
            self.mu_rx_max = 0.0
            failed["mu_rx_max"] = self.mu_rx_max
        elif ev.kind == "cpu_fail":
            saved["mu_0"] = self.mu_0
            saved["mu_eff"] = self.mu_eff
            lost = max(float(ev.params.get("cores_lost", 4)), 0.0)
            per_core = max(float(ev.params.get("work_per_core", 1000.0)), 0.0)
            self.mu_0 = max(0.0, self.mu_0 - lost * per_core)
            self.mu_eff = min(self.mu_eff, self.mu_0)
            failed["mu_0"] = self.mu_0
            failed["mu_eff"] = self.mu_eff
        elif ev.kind == "process_crash":
            saved["mu_eff"] = self.mu_eff
            self.mu_eff = 0.0
            self.M_app = self.M_app_base
            self.M_cache = 0.0
            self.M_swap = 0.0
            failed["mu_eff"] = 0.0
        elif ev.kind == "gc_stall":
            saved["tau_app"] = self.tau_app
            self.tau_app = max(float(ev.params.get("stall_tau", 1e6)), 1.0)
            failed["tau_app"] = self.tau_app
            # A stop-the-world GC pause freezes all mutator threads, i.e. it is a
            # collapse of CPU work capacity for the pause duration, not merely slow
            # memory cleanup. Throttle mu_eff by residual_work (0.0 = full pause).
            saved["mu_eff"] = self.mu_eff
            residual = np.clip(float(ev.params.get("residual_work", 0.0)), 0.0, 1.0)
            self.mu_eff = self.mu_eff * residual
            failed["mu_eff"] = self.mu_eff
        else:
            raise ValueError(f"Unknown failure kind: {ev.kind}")
        ev.saved_state = saved
        ev.failed_state = failed
        ev.fired = True
        self._active_failures.append(ev)

    def _start_recovery(self, ev, t):
        if ev.recovered or ev.recovery_time is None or t < ev.recovery_time:
            return
        ev.recovered = True
        ev.recovery_started_at = ev.recovery_time

    def _update_recoveries(self, t):
        for ev in list(self._active_failures):
            self._start_recovery(ev, t)
            if not ev.recovered or not ev.saved_state:
                continue
            duration = float(ev.recovery_params.get("duration", self.recovery_duration))
            p = np.clip((t - ev.recovery_started_at) / max(duration, 1e-9), 0.0, 1.0)
            for key, original in ev.saved_state.items():
                failed = ev.failed_state[key]
                if hasattr(self, key):
                    setattr(self, key, failed + (original - failed) * p)
            if p >= 1.0:
                self._complete_recovery(ev)
                self._active_failures.remove(ev)

    def _complete_recovery(self, ev):
        for key, value in (ev.saved_state or {}).items():
            if hasattr(self, key):
                setattr(self, key, value)
        if ev.kind == "process_crash":
            cold = np.clip(float(ev.recovery_params.get("cold_start_factor", 0.4)), 0.0, 1.0)
            self.mu_eff = self.mu_0 * cold

    # ------------------------------ rates ------------------------------
    def _rates(self, t, y):
        n = len(self.requests)
        qn = np.maximum(y[:n], 0.0)
        qc = np.maximum(y[n:2*n], 0.0)
        qi = np.maximum(y[2*n:3*n], 0.0)
        qtx = np.maximum(y[3*n:4*n], 0.0)
        M_app, M_cache, M_swap, D, mu_eff = y[4*n:4*n+5]
        M_app = max(M_app, self.M_app_base)
        M_cache = max(M_cache, 0.0)
        M_swap = min(max(M_swap, 0.0), self.Swap_max)
        D = max(D, 0.0)
        mu_eff = max(mu_eff, 0.0)

        R, lam, w, nops, rx, tx, mem, locality, working_set, cacheable, object_size = self._traffic(t)

        # Network admission: bounded by RX capacity and queue pressure.
        total_net = float(qn.sum())
        admission = expit((self.tcp_queue_limit - total_net) / self.queue_admission_scale)
        rx_limited = min(R, self.mu_rx_max) * admission
        admitted_i = rx_limited * lam / R if R > 0 else np.zeros(n)
        drops = np.maximum(lam - admitted_i, 0.0)

        # Network queue service.
        net_service_total = min(total_net / self.tau_net, self.mu_rx_max)
        net_to_cpu_i = net_service_total * qn / total_net if total_net > 0 else np.zeros(n)

        # CPU: enforce the actual work constraint directly.
        queued_work = float(np.dot(qc, w))  # work
        work_drain_limit = queued_work / self.tau_cpu_queue if queued_work > 0 else 0.0  # work/s
        cpu_work_service = min(work_drain_limit, mu_eff)  # work/s
        # Proportional-by-queue request allocation. This guarantees
        # sum(cpu_i * w_i) == cpu_work_service.
        cpu_i = cpu_work_service * qc / queued_work if queued_work > 0 else np.zeros(n)
        active_load = float(np.dot(cpu_i, w))  # work/s

        # CPU capacity is a physical resource limit, not a function of utilization.
        # It remains mu_eff until an explicit CPU/process failure changes it.
        # This removes the artificial positive feedback:
        # queue -> load -> lower capacity -> larger queue.
        total_mem = M_app + M_cache + M_swap
        mem_sat = expit((total_mem - 0.90 * self.M_total) / self.mem_pressure_scale_mb)
        degraded_mu = min(max(mu_eff, 0.0), self.mu_0)

        # Aggregate cache locality: a repeat candidate can hit only when its
        # reusable working set is resident in page cache.
        total_working_set = float(np.sum(working_set * cacheable))
        residency = min(1.0, M_cache / total_working_set) if total_working_set > 0 else 0.0
        cache_hit_rate_i = locality * residency * cacheable
        cache_miss_rate_i = np.clip(1.0 - cache_hit_rate_i, 0.0, 1.0)
        cache_hit_req_i = cpu_i * cache_hit_rate_i
        cache_miss_req_i = cpu_i * cache_miss_rate_i
        iops_app_arrival_i = cpu_i * nops * cache_miss_rate_i
        total_iops_wait = float(qi.sum())

        # Storage wear reduces usable IOPS; this is an explicit empirical model.
        wear_factor = 1.0 / (1.0 + 5.0 * D)
        effective_iops = self.IOPS_max * wear_factor

        # Swap is itself I/O. Its movement rate is MB/s, bounded by available swap space.
        pressure = max(0.0, total_mem - self.swap_start_threshold * self.M_total)
        swap_out = min(pressure / self.tau_swap, max((self.Swap_max - M_swap) / self.tau_swap, 0.0))
        swap_in_gate = expit((self.swap_pressure_threshold * self.M_total - total_mem) / self.mem_pressure_scale_mb)
        swap_in = min((M_swap / self.tau_swap) * swap_in_gate, M_swap / self.tau_swap)
        iops_swap = (swap_out + swap_in) * self.swap_iops_cost

        # Disk capacity is shared: reserve capacity for swap first, then application I/O.
        swap_service_iops = min(iops_swap, effective_iops)
        app_capacity_iops = max(effective_iops - swap_service_iops, 0.0)
        app_iops_service = min(total_iops_wait / self.tau_io, app_capacity_iops)
        io_i = app_iops_service * qi / total_iops_wait if total_iops_wait > 0 else np.zeros(n)
        iops_total_service = float(app_iops_service + swap_service_iops)

        # Transmission queue is explicitly MB per class.
        tx_capacity = self.mu_tx_max_mb
        qtx_total = float(qtx.sum())
        tx_service_total = min(qtx_total / self.tau_tx, tx_capacity)
        tx_service_i_mb = tx_service_total * qtx / qtx_total if qtx_total > 0 else np.zeros(n)

        # Application I/O completions become completed requests, based on each class's n_ops.
        disk_completed_i = io_i / np.maximum(nops, 1e-9)
        cache_fill = float(np.dot(disk_completed_i, object_size))
        generated_tx_i_mb = (disk_completed_i + cache_hit_req_i) * tx
        # TX admission: bounded send buffer with overflow drops, mirrors network
        # admission. During a TX outage the buffer fills and excess response bytes
        # are dropped (connection reset) instead of accumulating without bound.
        tx_admission = expit((self.tx_queue_limit_mb - qtx_total) / self.tx_queue_scale_mb)
        admitted_tx_i_mb = generated_tx_i_mb * tx_admission
        tx_drops_i_mb = np.maximum(generated_tx_i_mb - admitted_tx_i_mb, 0.0)
        tx_drop_ratio = float(tx_drops_i_mb.sum()) / max(float(generated_tx_i_mb.sum()), 1e-9)
        completed_i = tx_service_i_mb / np.maximum(tx, 1e-9)

        # Demand-vs-service mismatch signals used by health (see _compute_metrics).
        # Utilization metrics saturate/read-as-idle; these measure the mismatch.
        drop_ratio = float(drops.sum()) / max(R, 1e-9)
        service_loss = max(0.0, float(admitted_i.sum() - completed_i.sum()) / max(float(admitted_i.sum()), 1e-9))
        cpu_backlog_s = float(queued_work) / max(mu_eff, 1e-9)

        # Execution memory is split into two pieces:
        #   * M_exec (below) is transient in-flight occupancy, reported separately and
        #     never accumulated, as before.
        #   * garbage_rate is a small surviving fraction of completed-request memory
        #     that accumulates in M_app until GC reclaims it. This gives M_app a real
        #     inflow so tau_app (and therefore gc_stall) is observable instead of dead.
        exec_occupancy_i = cpu_i * self.tau_cpu_queue
        M_exec = float(np.dot(exec_occupancy_i, mem))
        garbage_rate = float(np.dot(completed_i, mem)) * self.garbage_survival_rate

        # Input bytes are in-flight traffic represented by Q_net, not permanent heap.
        cleanup = max(M_app - self.M_app_base, 0.0) / self.tau_app

        # OOM is a soft overload loss, retained as a phenomenological boundary effect.
        oom = expit((total_mem - (self.M_total + self.Swap_max)) / self.mem_pressure_scale_mb)
        oom_drop = oom * max(M_app - self.M_app_base, 0.0) / 0.25

        # Cache is application-driven only. Swap I/O cannot fill application cache.
        cache_release_target = min(self.M_total * self.cache_reclaim_threshold, max(total_working_set, 0.0))
        cache_release = min(max(M_cache - cache_release_target, 0.0) / self.tau_cache_reclaim, max(M_cache, 0.0) / self.tau_cache_reclaim)

        return locals()

    def _odes(self, t, y):
        n = len(self.requests)
        r = self._rates(t, y)

        dqn = r["admitted_i"] - r["net_to_cpu_i"]
        dqc = r["net_to_cpu_i"] - r["cpu_i"]
        dqi = r["cpu_i"] * r["nops"] * r["cache_miss_rate_i"] - r["io_i"]
        d_qtx = r["admitted_tx_i_mb"] - r["tx_service_i_mb"]

        dM_app = (
            + r["garbage_rate"]
            - r["cleanup"]
            - r["swap_out"]
            + r["swap_in"]
            - r["oom_drop"]
        )
        dM_cache = r["cache_fill"] - r["cache_release"]
        dM_swap = r["swap_out"] - r["swap_in"]
        dD = float(np.sum(r["iops_app_arrival_i"])) * 1e-9
        # mu_eff changes only through explicit failure/recovery events.
        dmu = 0.0

        return np.concatenate([dqn, dqc, dqi, d_qtx, [dM_app, dM_cache, dM_swap, dD, dmu]])

    # ------------------------------ metrics -----------------------------
    def _compute_metrics(self, t, y):
        n = len(self.requests)
        r = self._rates(t, y)
        qn, qc, qi = r["qn"], r["qc"], r["qi"]
        qtx = np.maximum(y[3*n:4*n], 0.0)

        # Fluid Little's-law latency estimate. It is explicitly labeled as an estimate;
        # no per-request timestamps exist in this fluid model. Capped so a total
        # TX outage (throughput -> 0 with a bounded in-flight backlog) reports a
        # finite client-timeout-style value instead of unbounded inf.
        qio_req = qi / np.maximum(r["nops"], 1e-9)
        tx_req = qtx / np.maximum(r["tx"], 1e-9)
        in_flight_req = float(qn.sum() + qc.sum() + qio_req.sum() + tx_req.sum())
        throughput = float(r["completed_i"].sum())
        latency_estimate = in_flight_req / throughput if throughput > 1e-9 else (np.inf if in_flight_req > 0 else 0.0)
        latency_estimate = min(latency_estimate, self.max_latency_s)

        io_util = float((r["iops_app_arrival_i"].sum() + r["iops_swap"]) / max(self.IOPS_max, 1e-9))
        rx_util = float(r["admitted_i"].sum() / max(self.mu_rx_max, 1e-9))
        tx_util = float(r["tx_service_total"] / max(self.mu_tx_max_mb, 1e-9))
        mem_util = float(r["total_mem"] / max(self.M_total, 1e-9))
        cpu_util = float(r["active_load"] / max(self.mu_0, 1e-9))

        # tx_util is deliberately NOT in stress: it is denominator-normalized, so a
        # total TX outage (mu_tx_max_mb -> 0) reads as 0% = "idle". TX pressure is
        # instead sensed via send-buffer fill and the overflow drop ratio.
        # Same logic for rx_util and cpu_util: utilization reads 0% when a resource
        # is down, and 100% the moment a queue exists, so it cannot show overload
        # depth. Health therefore adds mismatch signals: network drop ratio, the
        # admitted-but-never-completed fraction, and CPU backlog depth in seconds.
        stress = (
            max(0.0, cpu_util - 0.8) * 1.5
            + max(0.0, io_util - 0.8) * 1.5
            + max(0.0, mem_util - 0.9) * 2.0
            + (1.0 if float(y[4*n+2]) > 50.0 else 0.0)
            + max(0.0, qn.sum() / self.tcp_queue_limit - 0.5)
            + max(0.0, float(qtx.sum()) / self.tx_queue_limit_mb - 0.5) * 2.0
            + max(0.0, r["tx_drop_ratio"] - 0.1) * 3.0
            + max(0.0, r["drop_ratio"] - 0.05) * 3.0
            + max(0.0, r["service_loss"] - 0.1) * 3.0
            + max(0.0, r["cpu_backlog_s"] - 0.5) * 2.0
        )
        oom = float(r["oom"])
        health = float(np.clip(1.0 - 0.25 * stress - 0.6 * oom, 0.0, 1.0) * r["admission"])

        return {
            "t": float(t),
            "request_names": list(self.requests),
            "Q_net": float(qn.sum()),
            "Q_cpu": float(qc.sum()),
            "Q_io": float(qi.sum()),
            "Q_tx_mb": float(qtx.sum()),
            "Q_net_by_class": qn.copy(),
            "Q_cpu_by_class": qc.copy(),
            "Q_io_by_class": qi.copy(),
            "Q_tx_mb_by_class": qtx.copy(),
            "M_app": float(y[4*n]),
            "M_cache": float(y[4*n+1]),
            "M_swap": float(y[4*n+2]),
            "M_total_used": float(r["total_mem"]),
            "D_wear": float(y[4*n+3]),
            "mu_eff": float(y[4*n+4]),
            "R_total": r["R"],
            "lambdas": r["lam"].copy(),
            "w_cpu_arrival_avg": float(np.dot(r["lam"], r["w"]) / max(r["R"], 1e-9)) if r["R"] > 0 else 0.0,
            "N_ops_eff": float(np.dot(r["lam"], r["nops"]) / max(r["R"], 1e-9)) if r["R"] > 0 else 0.0,
            "S_tx_eff": float(np.dot(r["lam"], r["tx"]) / max(r["R"], 1e-9)) if r["R"] > 0 else 0.0,
            "M_in_eff": float(np.dot(r["lam"], r["rx"]) / max(r["R"], 1e-9)) if r["R"] > 0 else 0.0,
            "M_exec_eff": float(r["M_exec"]),
            "cpu_demand_work": float(np.dot(r["lam"], r["w"])),
            "cpu_capacity_work": float(self.mu_0),
            "cpu_headroom_work": float(self.mu_0 - np.dot(r["lam"], r["w"])),
            "tcp_drops": float(r["drops"].sum()),
            "p_cpu_req": float(r["cpu_i"].sum()),
            "p_cpu_work": float(r["active_load"]),
            "p_disk_app_iops": float(r["io_i"].sum()),
            "p_disk_swap_iops": float(r["swap_service_iops"]),
            "p_disk_total_iops": float(r["iops_total_service"]),
            "p_tx_req": throughput,
            "p_tx_mb": float(r["tx_service_total"]),
            "tx_admission": float(r["tx_admission"]),
            "tx_drops_mb_s": float(r["tx_drops_i_mb"].sum()),
            "tx_drop_ratio": float(r["tx_drop_ratio"]),
            "tx_queue_limit_mb": float(self.tx_queue_limit_mb),
            "latency_estimate": float(latency_estimate),
            "mem_sat": float(r["mem_sat"]),
            "mem_pressure": float(r["mem_sat"]),
            "swap_rate_mb_s": float(r["swap_out"] + r["swap_in"]),
            "cpu_util": cpu_util,
            "io_util": io_util,
            "rx_util": rx_util,
            "tx_util": tx_util,
            "mem_util": mem_util,
            "r_admitted": float(r["admitted_i"].sum()),
            "net_admit_factor": float(r["admission"]),
            "drop_ratio": float(r["drop_ratio"]),
            "service_loss": float(r["service_loss"]),
            "cpu_backlog_s": float(r["cpu_backlog_s"]),
            "iops_gen": float(r["iops_app_arrival_i"].sum()),
            "iops_swap_requested": float(r["iops_swap"]),
            "locality_rate": float(np.dot(r["lam"], r["locality"]) / max(r["R"], 1e-9)) if r["R"] > 0 else 0.0,
            "cache_hit_rate": float(np.sum(r["cache_hit_req_i"]) / max(np.sum(r["cpu_i"]), 1e-9)) if np.sum(r["cpu_i"]) > 0 else 0.0,
            "cache_hit_req_s": float(np.sum(r["cache_hit_req_i"])),
            "cache_miss_req_s": float(np.sum(r["cache_miss_req_i"])),
            "cache_data_mb_s": float(np.sum(r["cache_hit_req_i"] * r["object_size"])),
            "cache_fill_mb_s": float(r["cache_fill"]),
            "disk_data_mb_s": float(np.sum(r["cache_miss_req_i"] * r["object_size"])),
            "cache_residency": float(r["residency"]),
            "working_set_mb": float(r["total_working_set"]),
            "degraded_mu": float(r["degraded_mu"]),
            "swap_out_rate": float(r["swap_out"]),
            "swap_in_rate": float(r["swap_in"]),
            "system_health": health,
            "cascade_severity": float(stress),
            "active_failures": len(self._active_failures),
        }

    def _state_vector(self):
        return np.concatenate([
            self.Q_net, self.Q_cpu, self.Q_io, self.Q_tx,
            [self.M_app, self.M_cache, self.M_swap, self.D_wear, self.mu_eff],
        ])

    def _set_state_vector(self, y):
        n = len(self.requests)
        self.Q_net = np.maximum(y[:n], 0.0)
        self.Q_cpu = np.maximum(y[n:2*n], 0.0)
        self.Q_io = np.maximum(y[2*n:3*n], 0.0)
        self.Q_tx = np.maximum(y[3*n:4*n], 0.0)
        self.M_app = max(float(y[4*n]), self.M_app_base)
        self.M_cache = max(float(y[4*n+1]), 0.0)
        self.M_swap = min(max(float(y[4*n+2]), 0.0), self.Swap_max)
        self.D_wear = max(float(y[4*n+3]), 0.0)
        self.mu_eff = max(float(y[4*n+4]), 0.0)

    # ------------------------------ run --------------------------------
    def _next_event_time(self, t, t_end):
        candidates = []
        for ev in self.failure_events:
            if not ev.fired and ev.time > t + 1e-12:
                candidates.append(ev.time)
            if ev.fired and not ev.recovered and ev.recovery_time is not None and ev.recovery_time > t + 1e-12:
                candidates.append(ev.recovery_time)
        future = [x for x in candidates if x <= t_end]
        return min(future) if future else t_end

    def _apply_events_at(self, t):
        for ev in self.failure_events:
            if not ev.fired and abs(t - ev.time) <= 1e-9:
                self._fire_failure(ev)
            if ev.fired and not ev.recovered and ev.recovery_time is not None and abs(t - ev.recovery_time) <= 1e-9:
                self._start_recovery(ev, t)
        self._update_recoveries(t)

    def run(self, t_end, dt=0.05):
        t_end = float(t_end)
        dt = max(float(dt), 1e-4)
        if t_end < self.t:
            return
        yield self._compute_metrics(self.t, self._state_vector())
        while self.t < t_end - 1e-12:
            self._apply_events_at(self.t)
            next_event = self._next_event_time(self.t, t_end)
            target = min(self.t + dt, next_event, t_end)
            state = self._state_vector()
            sol = solve_ivp(
                self._odes,
                (self.t, target),
                state,
                method="BDF",
                max_step=min(0.01, target - self.t),
                rtol=2e-4,
                atol=1e-7,
            )
            final = sol.y[:, -1] if sol.success else state + self._odes(self.t, state) * (target - self.t)
            self._set_state_vector(final)
            self.t = target
            self._apply_events_at(self.t)
            yield self._compute_metrics(self.t, self._state_vector())


if __name__ == "__main__":
    sim = ServerDynamicsSimulator()
    sim.register_request_type("read", lambda t: 5000.0, 1.0, 4, 0.05, 0.2, 0.01)
    sim.register_request_type("write", lambda t: 1000.0, 2.0, 12, 0.1, 0.5, 0.02)
    sim.schedule_failure(FailureEvent(2.0, "disk_fail", {"residual_iops": 500.0}, 5.0))
    rows = list(sim.run(8.0, dt=0.05))
    print(rows[-1])
