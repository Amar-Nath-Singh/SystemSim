
"""
Interactive dashboard for the hybrid server-dynamics fluid model.

Run:  python interactive_viz.py

Design goals (rewrite):
  * Quick, low-lag animation: ring-buffer history, one solver step per tick,
    fixed stacked-area artists (no per-frame recreation), and explicit
    grow-only y-limits instead of per-frame relim/autoscale.
  * Correct panels: every line has a unique track id, so shared metric keys
    (Q_cpu, cache_hit_rate) animate on every panel instead of the last one
    silently winning.
  * Proper constraints: percent axes pinned to 0-105 with a 100% reference,
    memory pinned to 0-1.15xRAM, dynamic axes grow-only, failure windows drawn
    as shaded bands, live readout strip with a bottleneck indicator.
  * Controls: non-overlapping button grid, scenario radio, 8 parameter/capacity
    sliders, plus Speed x and Window sliders. Failure kinds available in the
    simulator that were previously missing (nic_rx_down, process_crash) are now
    buttons.

Uses ONLY metric names that exist in server_simulator._compute_metrics, plus a
few derived dashboard quantities computed explicitly here. No temperature state.
"""

from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Slider, Button, RadioButtons

from server_simulator import ServerDynamicsSimulator, FailureEvent
from scenario_analysis import SCENARIOS, TRANSIENT_SCENARIOS


class InteractiveServerDashboard:
    """
    Scenario laboratory for the server dynamics model.

    Layout: 4 rows x 3 columns of panels, a bottom control strip, and a live
    multi-line readout strip above the panels that blits with the animation.
    """

    DT = 0.1                 # sim seconds advanced per solver step
    HIST_CAP = int(120 / 0.1) + 20   # ring buffer cap: max window / min step

    def __init__(self):
        self.paused = False
        self.rebuilding = False
        self.latest = None
        self._needs_full = False

        self._set_default_controls()
        self.scenarios = self._scenario_definitions()

        self.fig, self.axes = plt.subplots(4, 3, figsize=(17, 11.5))
        plt.subplots_adjust(
            left=0.055, right=0.985, top=0.85, bottom=0.28,
            hspace=0.55, wspace=0.28,
        )

        self.tracks = []
        self.twin_axes = []
        self.fail_slots = {}
        self.failure_intervals = deque(maxlen=4)
        self.dynamic_min = {}
        self.dynamic_hi = {}

        self._init_plots()
        self._init_controls()
        self._restart_scenario("Baseline")

        self.anim = FuncAnimation(
            self.fig,
            self.update_frame,
            interval=150,
            blit=True,
            cache_frame_data=False,
        )

    # ===============================================================
    # Scenario definitions
    # ===============================================================

    def _scenario_definitions(self):
        # Same catalog as the headless runner (scenario_analysis.py): steady
        # state PASS/FAIL scenarios across every bottleneck resource, plus
        # time-varying-load transients. Single source of truth.
        return {**SCENARIOS, **TRANSIENT_SCENARIOS}

    # ===============================================================
    # Controls / defaults
    # ===============================================================

    def _set_default_controls(self):
        self.arrival_multiplier = 1.0
        self.locality_offset = 0.0
        self.working_set_multiplier = 1.0
        self.object_size_multiplier = 1.0
        self.cpu_capacity = 8000.0
        self.disk_iops_capacity = 5000.0
        self.network_capacity = 15000.0
        self.ram_capacity = 16384.0
        self.speed_steps = 2
        self.window = 20.0

    # ===============================================================
    # Model construction
    # ===============================================================

    def _build_simulator(self, name, spec):
        self.sim = ServerDynamicsSimulator(
            mu_0=self.cpu_capacity,
            M_total=self.ram_capacity,
            M_app_base=512.0,
            mu_rx_max_reqs=self.network_capacity,
            mu_tx_max_mb=1250.0,
            IOPS_max=self.disk_iops_capacity,
            Swap_max=2048.0,
            mem_pressure_scale_mb=512.0,
            queue_admission_scale=1000.0,
        )

        work = {
            "GET":     (1.0, 1.0, 0.01, 4 / 1024, 0.5),
            "AUTH":    (3.0, 0.1, 0.02, 0.5 / 1024, 5.0),
            "UPLOAD":  (0.5, 5.0, 0.5, 1 / 1024, 1.0),
            "AI_TASK": (50.0, 1.0, 0.01, 0.5 / 1024, 50.0),
            "STREAM":  (1.0, 1.0, 0.01, 0.25, 0.5),
        }

        for req, (rate, locality, ws, obj) in spec.items():
            if callable(rate):
                fn = rate
            else:
                scaled = float(rate) * self.arrival_multiplier
                if scaled <= 0:
                    continue
                fn = lambda t, r=scaled: r
            locality = np.clip(locality + self.locality_offset, 0.0, 1.0)
            ws *= self.working_set_multiplier
            obj *= self.object_size_multiplier

            w, nops, rx, tx, mem = work[req]

            self.sim.register_request_type(
                req,
                fn,
                w, nops, rx, tx, mem,
                locality_rate=locality,
                working_set_mb=ws,
                cacheable=True,
                object_size_mb=obj,
            )

        self.scenario_name = name

    # ===============================================================
    # History (ring buffers)
    # ===============================================================

    def _reset_history(self):
        self.history = {}
        self.latest = None
        state = self.sim._state_vector()
        metrics = self.sim._compute_metrics(self.sim.t, state)
        self._append_metrics(metrics)

    def _append_metrics(self, metrics):
        # Add simulator metrics plus dashboard-derived metrics.
        m = dict(metrics)

        m["cache_miss_rate"] = 1.0 - m["cache_hit_rate"]
        m["io_demand_ratio"] = (
            m["iops_gen"] + m["iops_swap_requested"]
        ) / max(self.sim.IOPS_max, 1e-12)
        m["io_actual_util"] = (
            m["p_disk_total_iops"] / max(self.sim.IOPS_max, 1e-12)
        )
        m["data_from_cache_mb_s"] = m["cache_data_mb_s"]
        m["data_from_disk_mb_s"] = m["disk_data_mb_s"]
        m["configured_locality"] = m["locality_rate"]
        m["ram_limit_mb"] = float(self.sim.M_total)

        for key, value in m.items():
            self.history.setdefault(key, deque(maxlen=self.HIST_CAP)).append(value)
        self.latest = m

    def _series(self, key):
        d = self.history.get(key)
        if d is None or len(d) == 0:
            return np.zeros(0)
        return np.asarray(list(d), dtype=float)

    # ===============================================================
    # Lifecycle
    # ===============================================================

    def _restart_generator(self):
        self.gen = self.sim.run(t_end=1e9, dt=self.DT)
        next(self.gen)  # discard duplicate t=0 yield (already appended)

    def _restart_scenario(self, name):
        self.rebuilding = True
        self.paused = False
        self._needs_full = False
        self._build_simulator(name, self.scenarios[name])
        self._reset_history()
        self._restart_generator()
        self.failure_intervals.clear()
        self._reset_dynamic_limits()
        self._apply_fixed_limits()
        self._clear_failure_spans()
        for ax in self.axes.flat:
            ax.set_xlim(0, self.window)
        for tw in self.twin_axes:
            tw.set_xlim(0, self.window)
        if self.readout_ax is not None:
            self.readout_ax.set_xlim(0, 1)
            self.readout_ax.set_ylim(0, 1)
        self.rebuilding = False
        self._update_readout()
        if hasattr(self, "anim"):
            cache = getattr(self.anim, "_blit_cache", None)
            if cache:
                cache.clear()
        self.fig.canvas.draw_idle()

    # ===============================================================
    # Panel / plot setup
    # ===============================================================

    def _track(self, ax, key, label, color, ls="-", lw=1.8, pct=False,
               dynamic=False):
        """Register a unique line track so shared keys animate on every panel."""
        line, = ax.plot([], [], lw=lw, ls=ls, color=color, label=label)
        self.tracks.append({
            "key": key,
            "line": line,
            "ax": ax,
            "pct": pct,
            "dynamic": dynamic,
        })
        return line

    def _ref_100(self, ax):
        ax.axhline(100.0, color="0.65", lw=0.8, ls="--", zorder=0)

    def _make_twin(self, ax, ylabel):
        tw = ax.twinx()
        tw.set_ylabel(ylabel, fontsize=8)
        tw.grid(False)
        self.twin_axes.append(tw)
        return tw

    def _init_plots(self):
        C = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        # ---- Row 0 -------------------------------------------------
        self.axes[0, 0].set_title("CPU Utilization / Queue", fontsize=10)
        self.axes[0, 0].set_ylabel("%", fontsize=8)
        self.axes[0, 0].grid(alpha=0.3)
        cpu_line = self._track(
            self.axes[0, 0], "cpu_util", "CPU %", C[0], pct=True)
        self.cpu_queue_ax = self._make_twin(self.axes[0, 0], "CPU queue (req)")
        qcpu_line = self._track(
            self.cpu_queue_ax, "Q_cpu", "CPU queue", C[1], dynamic=True)
        self._ref_100(self.axes[0, 0])
        self.axes[0, 0].legend(
            [cpu_line, qcpu_line, Patch(color="0.5", alpha=0.18, lw=0)],
            ["CPU %", "CPU queue (req)", "Failure window"],
            fontsize=7, loc="upper left")

        self.axes[0, 1].set_title("Storage Demand / Actual Utilization", fontsize=10)
        self.axes[0, 1].set_ylabel("%", fontsize=8)
        self.axes[0, 1].grid(alpha=0.3)
        self._track(self.axes[0, 1], "io_demand_ratio", "Demand / cap", C[0],
                    pct=True, dynamic=True)
        self._track(self.axes[0, 1], "io_actual_util", "Actual util", C[1],
                    pct=True, dynamic=True)
        self._ref_100(self.axes[0, 1])
        self.axes[0, 1].legend(fontsize=7, loc="upper left")

        self.axes[0, 2].set_title("Network Admission / Drops", fontsize=10)
        self.axes[0, 2].set_ylabel("%", fontsize=8)
        self.axes[0, 2].grid(alpha=0.3)
        self._track(self.axes[0, 2], "net_admit_factor", "Admission %", C[0],
                    pct=True)
        self.net_drop_ax = self._make_twin(self.axes[0, 2], "Drops (req/s)")
        self._track(self.net_drop_ax, "tcp_drops", "Drops req/s", C[1],
                    dynamic=True)
        self._ref_100(self.axes[0, 2])
        self.axes[0, 2].legend(fontsize=7, loc="upper left")

        # ---- Row 1 -------------------------------------------------
        self.axes[1, 0].set_title("Cache Hit / Miss", fontsize=10)
        self.axes[1, 0].set_ylabel("%", fontsize=8)
        self.axes[1, 0].grid(alpha=0.3)
        self._track(self.axes[1, 0], "cache_hit_rate", "Hit %", C[0], pct=True)
        self._track(self.axes[1, 0], "cache_miss_rate", "Miss %", C[1], pct=True)
        self._ref_100(self.axes[1, 0])
        self.axes[1, 0].legend(fontsize=7, loc="upper left")

        self.axes[1, 1].set_title("Data Path (MB/s)", fontsize=10)
        self.axes[1, 1].grid(alpha=0.3)
        self._track(self.axes[1, 1], "data_from_cache_mb_s", "Cache MB/s", C[0],
                    dynamic=True)
        self._track(self.axes[1, 1], "data_from_disk_mb_s", "Disk MB/s", C[1],
                    dynamic=True)
        self.axes[1, 1].legend(fontsize=7, loc="upper left")

        self.axes[1, 2].set_title("Physical Memory (MB)", fontsize=10)
        self.axes[1, 2].grid(alpha=0.3)
        self._track(self.axes[1, 2], "M_total_used", "Used MB", C[0])
        self._track(self.axes[1, 2], "ram_limit_mb", "RAM limit", C[2],
                    ls="--", lw=1.2)
        self.axes[1, 2].legend(fontsize=7, loc="upper left")

        # ---- Row 2 -------------------------------------------------
        self.axes[2, 0].set_title("Throughput: Offered vs Served", fontsize=10)
        self.axes[2, 0].grid(alpha=0.3)
        self._track(self.axes[2, 0], "R_total", "Offered", C[0], ls="--",
                    dynamic=True)
        self._track(self.axes[2, 0], "p_tx_req", "Served", C[1], dynamic=True)
        self.axes[2, 0].legend(fontsize=7, loc="upper left")

        self.axes[2, 1].set_title("Latency Estimate (s)", fontsize=10)
        self.axes[2, 1].grid(alpha=0.3)
        self._track(self.axes[2, 1], "latency_estimate", "Latency s", C[0],
                    dynamic=True)

        self.axes[2, 2].set_title("System Health", fontsize=10)
        self.axes[2, 2].set_ylabel("%", fontsize=8)
        self.axes[2, 2].grid(alpha=0.3)
        self._track(self.axes[2, 2], "system_health", "Health %", C[0],
                    pct=True)
        self.sev_ax = self._make_twin(self.axes[2, 2], "Stress severity")
        self._track(self.sev_ax, "cascade_severity", "Severity", C[2],
                    dynamic=True)
        self._ref_100(self.axes[2, 2])
        self.axes[2, 2].legend(fontsize=7, loc="upper left")

        # ---- Row 3 -------------------------------------------------
        self.axes[3, 0].set_title("Traffic Mix (req/s)", fontsize=10)
        self.axes[3, 0].grid(alpha=0.3)
        self.traffic_order = {"GET": 0, "AUTH": 1, "UPLOAD": 2,
                              "AI_TASK": 3, "STREAM": 4}
        traffic_names = list(self.traffic_order.keys())
        traffic_colors = [C[0], C[1], C[2], C[3], C[4]]
        x0 = np.array([0.0, self.DT])
        z0 = np.zeros((5, 2))
        self.stack_polys = self.axes[3, 0].stackplot(
            x0, z0[0], z0[1], z0[2], z0[3], z0[4],
            colors=traffic_colors, alpha=0.8,
        )
        handles = [
            Line2D([0], [0], color=traffic_colors[i], lw=3, label=name)
            for i, name in enumerate(traffic_names)
        ]
        self.axes[3, 0].legend(handles=handles, fontsize=7, loc="upper right")

        self.axes[3, 1].set_title("Queue State", fontsize=10)
        self.axes[3, 1].grid(alpha=0.3)
        self._track(self.axes[3, 1], "Q_net", "Network req", C[0], dynamic=True)
        self._track(self.axes[3, 1], "Q_cpu", "CPU req", C[1], dynamic=True)
        self.io_ax = self._make_twin(self.axes[3, 1], "I/O ops")
        self._track(self.io_ax, "Q_io", "I/O ops", C[2], dynamic=True)
        self.axes[3, 1].legend(fontsize=7, loc="upper left")

        self.axes[3, 2].set_title("Locality / Effective Hit", fontsize=10)
        self.axes[3, 2].set_ylabel("%", fontsize=8)
        self.axes[3, 2].grid(alpha=0.3)
        self._track(self.axes[3, 2], "configured_locality", "Locality %", C[0],
                    ls="--", pct=True)
        self._track(self.axes[3, 2], "cache_hit_rate", "Effective hit %", C[1],
                    pct=True)
        self._ref_100(self.axes[3, 2])
        self.axes[3, 2].legend(fontsize=7, loc="upper left")

        # Dynamic-axis floors.
        self.dynamic_min = {
            self.axes[0, 1]: 110.0,
            self.cpu_queue_ax: 1.0,
            self.net_drop_ax: 1.0,
            self.axes[1, 1]: 1.0,
            self.axes[2, 0]: 1.0,
            self.axes[2, 1]: 1.0,
            self.sev_ax: 1.0,
            self.axes[3, 0]: 1.0,
            self.axes[3, 1]: 1.0,
            self.io_ax: 1.0,
        }

        for ax in self.axes.flat:
            ax.tick_params(labelsize=7)
        for tw in self.twin_axes:
            tw.tick_params(labelsize=7)

        # Failure shading slots: 4 rectangles per panel, hidden until used.
        self.fail_colors = {
            "gc_stall": "purple",
            "disk_fail": "orange",
            "nic_tx_down": "blue",
            "nic_rx_down": "cyan",
            "cpu_fail": "red",
            "process_crash": "brown",
        }
        for ax in self.axes.flat:
            rects = []
            for _ in range(4):
                r = ax.axvspan(0, 0, alpha=0.18, color="0.5", lw=0, zorder=0)
                r.set_visible(False)
                rects.append(r)
            self.fail_slots[ax] = rects

    def _reset_dynamic_limits(self):
        self.dynamic_hi = dict(self.dynamic_min)
        for ax, v in self.dynamic_hi.items():
            ax.set_ylim(0, v)

    def _apply_fixed_limits(self):
        self.axes[0, 0].set_ylim(0, 105)
        self.axes[0, 2].set_ylim(0, 105)
        self.axes[1, 0].set_ylim(0, 105)
        self.axes[1, 2].set_ylim(0, self.sim.M_total * 1.15)
        self.axes[2, 2].set_ylim(0, 105)
        self.axes[3, 2].set_ylim(0, 105)

    def _grow_axis(self, ax, y):
        v = float(np.max(y)) if y.size else 0.0
        hi = self.dynamic_hi.get(ax, 1.0)
        if v > hi * 0.95:
            hi = max(v * 1.15, hi * 1.05)
            self.dynamic_hi[ax] = hi
            ax.set_ylim(0, hi)
            return True
        return False

    def _clear_failure_spans(self):
        for rects in self.fail_slots.values():
            for r in rects:
                r.set_visible(False)

    # ===============================================================
    # Controls
    # ===============================================================

    def _init_controls(self):
        self.control_axes = []
        ax_radio = plt.axes([0.05, 0.045, 0.14, 0.21])
        self.radio = RadioButtons(
            ax_radio, list(self.scenarios.keys()), active=0)
        self.radio.on_clicked(self._scenario_changed)
        for t in self.radio.labels:
            t.set_fontsize(5.5)
        self.control_axes.append(ax_radio)

        slider_specs = [
            ("Arrival x", 0.10, 3.0, self.arrival_multiplier),
            ("Locality d", -1.0, 1.0, self.locality_offset),
            ("Working set x", 0.10, 5.0, self.working_set_multiplier),
            ("Object size x", 0.10, 5.0, self.object_size_multiplier),
            ("CPU cap", 2000, 16000, self.cpu_capacity),
            ("Disk IOPS", 500, 10000, self.disk_iops_capacity),
            ("Network req/s", 2000, 20000, self.network_capacity),
            ("RAM MB", 4096, 32768, self.ram_capacity),
        ]
        col_x = [0.20, 0.405]
        row_y = [0.165, 0.12, 0.075, 0.03]

        self.sliders = {}
        for i, (label, lo, hi, val) in enumerate(slider_specs):
            ax = plt.axes([col_x[i // 4], row_y[i % 4], 0.19, 0.022])
            s = Slider(ax, label, lo, hi, valinit=val)
            s.label.set_fontsize(7.5)
            s.valtext.set_fontsize(7.5)
            s.on_changed(self._parameter_changed)
            self.sliders[label] = s
            self.control_axes.append(ax)

        ax_speed = plt.axes([0.61, 0.165, 0.13, 0.022])
        self.slider_speed = Slider(ax_speed, "Speed x", 1, 10,
                                   valinit=self.speed_steps, valstep=1)
        self.slider_speed.label.set_fontsize(7.5)
        self.slider_speed.valtext.set_fontsize(7.5)
        self.slider_speed.on_changed(self._speed_changed)
        self.control_axes.append(ax_speed)

        ax_window = plt.axes([0.61, 0.12, 0.13, 0.022])
        self.slider_window = Slider(ax_window, "Window s", 5, 120,
                                    valinit=self.window, valstep=5)
        self.slider_window.label.set_fontsize(7.5)
        self.slider_window.valtext.set_fontsize(7.5)
        self.slider_window.on_changed(self._window_changed)
        self.control_axes.append(ax_window)

        # 3x3 non-overlapping button grid.
        btn_specs = [
            ("Apply", 0, 0, self._apply_parameters),
            ("Pause", 1, 0, self._toggle_pause),
            ("Reset", 2, 0, self._reset_current),
            ("GC Stall", 0, 1, self._gc_stall),
            ("Disk", 1, 1, self._disk_fail),
            ("Net", 2, 1, self._network_fail),
            ("CPU", 0, 2, self._cpu_fail),
            ("RxDown", 1, 2, self._rx_down),
            ("Crash", 2, 2, self._process_crash),
        ]
        bx = [0.755, 0.833, 0.911]
        by = [0.165, 0.105, 0.045]
        self.buttons = {}
        for label, ci, ri, handler in btn_specs:
            ax = plt.axes([bx[ci], by[ri], 0.073, 0.032])
            btn = Button(ax, label)
            btn.label.set_fontsize(7.5)
            btn.on_clicked(handler)
            self.buttons[label] = btn
            self.control_axes.append(ax)

        for ax in self.control_axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        # Live readout strip: its own axes so it can be blitted each frame.
        self.readout_ax = plt.axes([0.055, 0.855, 0.93, 0.06])
        self.readout_ax.set_xticks([])
        self.readout_ax.set_yticks([])
        for sp in self.readout_ax.spines.values():
            sp.set_visible(False)
        # Solid background patch so blit-restore never ghosts old text.
        self.readout_bg = plt.Rectangle(
            (0, 0), 1, 1, transform=self.readout_ax.transAxes,
            facecolor=self.fig.patch.get_facecolor(), edgecolor="none",
            zorder=0)
        self.readout_ax.add_patch(self.readout_bg)
        self.readout_text = self.readout_ax.text(
            0.0, 0.5, "", va="center", ha="left",
            family="monospace", fontsize=9.5, linespacing=1.35,
            transform=self.readout_ax.transAxes, zorder=1,
        )
        self.control_axes.append(self.readout_ax)

    def _scenario_changed(self, label):
        self._restart_scenario(label)

    def _parameter_changed(self, _value):
        # Sliders are live UI inputs only. Press Apply to rebuild the run.
        pass

    def _speed_changed(self, val):
        self.speed_steps = int(round(val))

    def _window_changed(self, val):
        self.window = float(val)
        for ax in list(self.axes.flat) + list(self.twin_axes):
            ax.set_xlim(0, self.window)
        self._needs_full = True

    def _apply_parameters(self, _event):
        if self.rebuilding:
            return
        self.arrival_multiplier = float(self.sliders["Arrival x"].val)
        self.locality_offset = float(self.sliders["Locality d"].val)
        self.working_set_multiplier = float(self.sliders["Working set x"].val)
        self.object_size_multiplier = float(self.sliders["Object size x"].val)
        self.cpu_capacity = float(self.sliders["CPU cap"].val)
        self.disk_iops_capacity = float(self.sliders["Disk IOPS"].val)
        self.network_capacity = float(self.sliders["Network req/s"].val)
        self.ram_capacity = float(self.sliders["RAM MB"].val)
        self._restart_scenario(self.scenario_name)

    def _toggle_pause(self, _):
        self.paused = not self.paused
        self.buttons["Pause"].label.set_text("Resume" if self.paused else "Pause")

    def _reset_current(self, _):
        self._restart_scenario(self.scenario_name)

    # Failure buttons: schedule the event AND record a visible window.
    def _schedule(self, kind, params, duration):
        now = self.sim.t
        self.sim.schedule_failure(
            FailureEvent(time=now, kind=kind, params=params,
                         recovery_time=now + duration)
        )
        self.failure_intervals.append((kind, now, now + duration))

    def _disk_fail(self, _):
        self._schedule("disk_fail", {"residual_iops": 50.0}, 10.0)

    def _network_fail(self, _):
        self._schedule("nic_tx_down", {}, 8.0)

    def _rx_down(self, _):
        self._schedule("nic_rx_down", {}, 8.0)

    def _cpu_fail(self, _):
        self._schedule("cpu_fail",
                       {"cores_lost": 6.0, "work_per_core": 1000.0}, 8.0)

    def _process_crash(self, _):
        self._schedule("process_crash", {}, 8.0)

    def _gc_stall(self, _):
        self._schedule("gc_stall",
                       {"stall_tau": 1e6, "residual_work": 0.0}, 8.0)

    # ===============================================================
    # Rendering
    # ===============================================================

    def _update_readout(self):
        m = self.latest
        if m is None:
            return
        t = m["t"]
        paused = "  [PAUSED]" if self.paused else ""
        bname, bratio = self._bottleneck()
        active = [k for k, s, e in self.failure_intervals if s <= t <= e]
        kinds = ", ".join(active) if active else "none"
        text = (
            f"Server Dynamics - {self.scenario_name}{paused}\n"
            f"t={t:7.1f}s | tput {m['p_tx_req']:7.0f}/s "
            f"(offered {m['R_total']:7.0f}) | lat {m['latency_estimate']:6.3f}s | "
            f"health {m['system_health'] * 100:5.1f}% | "
            f"hit {m['cache_hit_rate'] * 100:5.1f}% | "
            f"mem {m['M_total_used']:6.0f}/{m['ram_limit_mb']:6.0f}MB | "
            f"swap {m['M_swap']:6.0f}MB\n"
            f"Bottleneck: {bname} ({bratio:.2f}x cap) | "
            f"Failures: {kinds} | speed {self.speed_steps}x | "
            f"window {self.window:.0f}s"
        )
        self.readout_text.set_text(text)

    def _bottleneck(self):
        m = self.latest
        if m is None:
            return "unknown", 0.0
        cpu = m["cpu_demand_work"] / max(m["cpu_capacity_work"], 1e-9)
        io = m["io_demand_ratio"]
        net = m["R_total"] / max(self.sim.mu_rx_max, 1e-9)
        tx = (m["p_tx_mb"] + m["tx_drops_mb_s"]) / max(self.sim.mu_tx_max_mb, 1e-9)
        mem = m["mem_util"]
        items = [("CPU work", cpu), ("Disk IOPS", io), ("Network RX", net),
                 ("TX bandwidth", tx), ("Memory", mem)]
        name, ratio = max(items, key=lambda kv: kv[1])
        if ratio < 1.0:
            return "none (headroom OK)", max(ratio, 0.0)
        return name, ratio

    def _update_traffic(self, t_local):
        names_hist = self.history.get("request_names")
        lam_hist = self.history.get("lambdas")
        if not names_hist or not lam_hist:
            return
        n = len(t_local)
        names_recent = list(names_hist)[-n:]
        lam_recent = list(lam_hist)[-n:]
        mat = np.zeros((n, len(self.traffic_order)))
        for i, (names, lams) in enumerate(zip(names_recent, lam_recent)):
            for name, rate in zip(names, lams):
                col = self.traffic_order.get(name)
                if col is not None:
                    mat[i, col] = rate

        cum = np.cumsum(mat, axis=1)
        prev = np.zeros(n)
        for j in range(len(self.traffic_order)):
            ytop = cum[:, j]
            verts = np.vstack([
                np.column_stack([t_local, ytop]),
                np.column_stack([t_local[::-1], prev[::-1]]),
            ])
            self.stack_polys[j].set_verts([verts])
            prev = ytop
        return self._grow_axis(self.axes[3, 0], cum[:, -1])

    def _update_failure_spans(self, base, window):
        intervals = list(self.failure_intervals)
        for ax, rects in self.fail_slots.items():
            for i, rect in enumerate(rects):
                if i >= len(intervals):
                    rect.set_visible(False)
                    continue
                kind, start, end = intervals[i]
                s = start - base
                e = end - base
                if e <= 0 or s >= window:
                    rect.set_visible(False)
                    continue
                s = max(s, 0.0)
                e = min(e, window)
                rect.set_x(s)
                rect.set_width(max(e - s, 1e-6))
                rect.set_color(self.fail_colors.get(kind, "0.5"))
                rect.set_visible(True)

    def update_frame(self, _frame):
        if self.rebuilding:
            return []

        # While paused keep only the readout alive (cheap single-axes blit).
        if self.paused:
            self._update_readout()
            return [self.readout_bg, self.readout_text]

        try:
            for _ in range(self.speed_steps):
                metrics = next(self.gen)
                self._append_metrics(metrics)
        except StopIteration:
            self.paused = True
            self._update_readout()
            return [self.readout_bg, self.readout_text]
        except Exception as exc:
            self.paused = True
            print("Simulation stopped:", repr(exc))
            return []

        t_all = self._series("t")
        if t_all.size < 2:
            return []

        # Normalize to local window time so every axes view stays fixed at
        # xlim=(0, window). A constant view is what makes clean blitting
        # possible for a scrolling window.
        base = t_all[-1] - self.window
        mask = t_all >= base
        t_local = (t_all - base)[mask]

        full = False
        for tr in self.tracks:
            y = self._series(tr["key"])[mask]
            if tr["pct"]:
                y = y * 100.0
            tr["line"].set_data(t_local, y)
            if tr["dynamic"] and self._grow_axis(tr["ax"], y):
                full = True

        if self._update_traffic(t_local):
            full = True
        self._update_failure_spans(base, self.window)
        self._update_readout()

        # A limit/view changed: force one full redraw so tick labels and the
        # blit background stay correct, then resume blitting.
        if self._needs_full or full:
            self._needs_full = False
            anim = getattr(self, "anim", None)
            if anim is not None:
                cache = getattr(anim, "_blit_cache", None)
                if cache:
                    cache.clear()
            return []

        artists = [tr["line"] for tr in self.tracks]
        artists += self.stack_polys
        artists += [r for rects in self.fail_slots.values() for r in rects]
        artists.append(self.readout_bg)
        artists.append(self.readout_text)
        return artists


if __name__ == "__main__":
    dashboard = InteractiveServerDashboard()
    plt.show()
