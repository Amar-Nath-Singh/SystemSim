# interactive_viz.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from server_simulator import ServerDynamicsSimulator

class InteractiveServerDashboard:
    def __init__(self):
        self.sim = ServerDynamicsSimulator()
        self.window_size = 15.0  # Rolling window in seconds
        
        # External History Storage
        self.history = {
            't': [], 'Q_net': [], 'mu_eff': [], 'Q_io': [], 'Q_tx': [], 'M': [],
            'R_total': [], 'lambdas': [], 'request_names': [],
            'w_cpu_eff': [], 'N_ops_eff': [], 'S_tx_eff': [], 'M_in_eff': [], 'M_exec_eff': [],
            'tcp_drops': [], 'p_cpu': [], 'p_disk': [], 'p_tx': [],
            'latency': [], 'mem_sat': [], 'cpu_util': [], 'io_util': [],
            'rx_util': [], 'tx_util': [], 'mem_util': [], 'r_admitted': [],
            'net_admit_factor': [], 'iops_gen': [], 'degraded_mu': []
        }
        
        self.base_rates = {'GET': 400.0, 'AUTH': 150.0, 'UPLOAD': 50.0, 'AI_TASK': 0.0}
        self.sim.register_request_type("GET", lambda t: self.base_rates['GET'] + 800.0 * np.exp(-((t - 0.5) / 0.1) ** 2), 1.0, 1.0, 0.01, 4/1024, 0.05)
        self.sim.register_request_type("AUTH", lambda t: self.base_rates['AUTH'] + 50.0 * np.sin(2 * np.pi * t), 3.0, 0.1, 0.02, 0.5/1024, 2.0)
        self.sim.register_request_type("UPLOAD", lambda t: self.base_rates['UPLOAD'] + 200.0 * np.exp(-((t - 0.8) / 0.15) ** 2), 0.5, 5.0, 0.5, 1/1024, 0.1)
        
        self.paused = False
        self.ram_upgraded = False
        
        self.fig, self.axes = plt.subplots(3, 4, figsize=(16, 9))
        plt.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.18, hspace=0.5, wspace=0.3)
        self.fig.suptitle('Live Linux Server Dynamics (Interactive Dashboard)', fontsize=14, fontweight='bold')
        
        self.lines = {}
        self._init_plots()
        
        # UI Setup
        ax_get = plt.axes([0.08, 0.08, 0.25, 0.025])
        ax_auth = plt.axes([0.08, 0.04, 0.25, 0.025])
        ax_up = plt.axes([0.40, 0.08, 0.25, 0.025])
        ax_ai = plt.axes([0.40, 0.04, 0.25, 0.025])
        
        self.slider_get = Slider(ax_get, 'GET', 0, 2000, valinit=self.base_rates['GET'])
        self.slider_auth = Slider(ax_auth, 'AUTH', 0, 1000, valinit=self.base_rates['AUTH'])
        self.slider_up = Slider(ax_up, 'UPLOAD', 0, 1000, valinit=self.base_rates['UPLOAD'])
        self.slider_ai = Slider(ax_ai, 'AI_TASK', 0, 200, valinit=self.base_rates['AI_TASK'])
        
        self.slider_get.on_changed(self.update_rates)
        self.slider_auth.on_changed(self.update_rates)
        self.slider_up.on_changed(self.update_rates)
        self.slider_ai.on_changed(self.update_rates)
        
        ax_btn_flush = plt.axes([0.72, 0.12, 0.12, 0.04])
        ax_btn_ram = plt.axes([0.85, 0.12, 0.13, 0.04])
        ax_btn_ai = plt.axes([0.72, 0.06, 0.25, 0.04])
        
        self.btn_flush = Button(ax_btn_flush, 'Emergency Flush')
        self.btn_ram = Button(ax_btn_ram, 'Add RAM (2GB)')
        self.btn_ai = Button(ax_btn_ai, 'Toggle AI Endpoint')
        
        self.btn_flush.on_clicked(self.flush_queues)
        self.btn_ram.on_clicked(self.toggle_ram)
        self.btn_ai.on_clicked(self.toggle_ai)
        
        self.gen = self.sim.run(t_end=1e9, dt=0.1)
        self.anim = FuncAnimation(self.fig, self.update_frame, interval=100, cache_frame_data=False)

    def _init_plots(self):
        self._setup_ax(self.axes[0, 0], 'CPU Utilization (%)', ['cpu_util'], ['green'])
        self._setup_ax(self.axes[0, 1], 'Disk IO Utilization (%)', ['io_util'], ['orange'])
        self._setup_ax(self.axes[0, 2], 'Memory Utilization (%)', ['mem_util'], ['purple'])
        self.axes[0, 2].axhline(90.0, color='red', ls='--', alpha=0.5, label='OOM')
        self._setup_ax(self.axes[0, 3], 'CPU Rate (mu_eff)', ['mu_eff', 'degraded_mu'], ['teal', 'red'])
        self.axes[0, 3].axhline(self.sim.mu_0, color='black', ls=':', alpha=0.5, label='mu_0')
        
        self._setup_ax(self.axes[1, 0], 'Network Queue (Q_net)', ['Q_net'], ['steelblue'])
        self._setup_ax(self.axes[1, 1], 'Disk IO Queue (Q_io)', ['Q_io'], ['darkorange'])
        self._setup_ax(self.axes[1, 2], 'Network TX Queue (Q_tx)', ['Q_tx'], ['crimson'])
        self.axes[1, 3].set_title('Traffic Mix (req/s)')
        
        self._setup_ax(self.axes[2, 0], 'TCP Drops (req/s)', ['tcp_drops'], ['red'])
        self._setup_ax(self.axes[2, 1], 'TCP Admit Factor', ['net_admit_factor'], ['blue'])
        self._setup_ax(self.axes[2, 2], 'End-to-End Latency (s)', ['latency'], ['black'])
        self._setup_ax(self.axes[2, 3], 'Memory Saturation (OOM)', ['mem_sat'], ['purple'])

    def _setup_ax(self, ax, title, keys, colors):
        ax.set_title(title)
        ax.grid(alpha=0.3)
        for k, c in zip(keys, colors):
            self.lines[k], = ax.plot([], [], color=c, lw=2, label=k)
        if len(keys) > 1 or keys[0] == 'mu_eff':
            ax.legend(fontsize=7, loc='upper right')
        self.lines[keys[0]].ax = ax 

    def update_rates(self, val):
        self.base_rates['GET'] = self.slider_get.val
        self.base_rates['AUTH'] = self.slider_auth.val
        self.base_rates['UPLOAD'] = self.slider_up.val
        self.base_rates['AI_TASK'] = self.slider_ai.val

    def flush_queues(self, event):
        """Instantly clears all backlogs to rescue a thrashing server."""
        print("[EVENT] Emergency Flush triggered! Clearing all queues.")
        self.sim.Q_net = 0.0
        self.sim.Q_io = 0.0
        self.sim.Q_tx = 0.0
        self.sim.M = self.sim.M_base

    def toggle_ram(self, event):
        if not self.ram_upgraded:
            self.sim.update_hardware(M_total=2048.0)
            self.ram_upgraded = True
            self.btn_ram.label.set_text('RAM Maxed (2GB)')
            self.btn_ram.ax.set_facecolor('lightgreen')

    def toggle_ai(self, event):
        if "AI_TASK" in self.sim.requests:
            self.sim.deregister_request_type("AI_TASK")
            self.btn_ai.label.set_text('Enable AI Endpoint')
        else:
            self.sim.register_request_type("AI_TASK", lambda t: self.base_rates['AI_TASK'], 50.0, 0.0, 0.01, 10/1024, 150.0)
            self.btn_ai.label.set_text('Disable AI Endpoint')

    def _build_lambda_matrix(self, t_window, names_history, lambdas_history):
        names_union = []
        for names in names_history:
            for n in names:
                if n not in names_union: names_union.append(n)
        if not names_union: return [], []
        N = len(names_union)
        name_to_col = {n: i for i, n in enumerate(names_union)}
        mat = np.zeros((len(t_window), N), dtype=float)
        for i, (lam_arr, names) in enumerate(zip(lambdas_history, names_history)):
            if len(names) == 0: continue
            lam_arr = np.asarray(lam_arr, dtype=float)
            for j, n in enumerate(names):
                mat[i, name_to_col[n]] = lam_arr[j]
        return names_union, mat.T

    def update_frame(self, frame):
        if not self.paused:
            try: 
                state = next(self.gen)
                # Store externally
                for k, v in state.items():
                    self.history[k].append(v)
            except StopIteration: 
                pass
            
            h = self.history
            t_arr = np.array(h['t'])
            if len(t_arr) == 0: return
            
            t_max = t_arr[-1]
            t_min = t_max - self.window_size
            mask = t_arr >= t_min
            t = t_arr[mask]
            if len(t) == 0: return
            
            # Update standard lines
            for key in self.lines:
                if key in h:
                    val = np.array(h[key])[mask]
                    if key in ['cpu_util', 'io_util', 'mem_util', 'rx_util', 'tx_util']:
                        val = val * 100.0
                    self.lines[key].set_data(t, val)
            
            # Update stackplot
            ax_traffic = self.axes[1, 3]
            ax_traffic.clear()
            ax_traffic.set_title('Traffic Mix (req/s)')
            ax_traffic.grid(alpha=0.3)
            ax_traffic.set_xlim(t[0], t[-1])
            
            names_history_window = np.array(h['request_names'], dtype=object)[mask]
            lambdas_history_window = np.array(h['lambdas'], dtype=object)[mask]
            names_union, mat = self._build_lambda_matrix(t, names_history_window, lambdas_history_window)
            if names_union:
                colors = plt.cm.tab10(np.linspace(0, 1, len(names_union)))
                ax_traffic.stackplot(t, mat, labels=names_union, colors=colors, alpha=0.85)
                ax_traffic.legend(loc='upper right', fontsize=7)
                ax_traffic.relim()
                ax_traffic.autoscale_view()

            # Dynamic Y-axis scaling & X-axis limits
            for ax in self.axes.flat:
                ax.set_xlim(t[0], t[-1])
                if ax != self.axes[1, 3]:
                    ax.relim()
                    ax.autoscale_view()
            
            # Enforce limits
            self.axes[0, 0].set_ylim(0, max(100.0, self.axes[0, 0].get_ylim()[1]))
            self.axes[0, 1].set_ylim(0, max(100.0, self.axes[0, 1].get_ylim()[1]))
            self.axes[0, 2].set_ylim(0, max(100.0, self.axes[0, 2].get_ylim()[1]))
            self.axes[2, 1].set_ylim(-0.05, 1.05)
            self.axes[2, 3].set_ylim(-0.05, 1.05)

if __name__ == "__main__":
    print("Starting interactive dashboard. Close window to exit.")
    dashboard = InteractiveServerDashboard()
    plt.show()