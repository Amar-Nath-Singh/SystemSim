# server_simulator.py
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

class ServerDynamicsSimulator:
    def __init__(self, mu_0=1500.0, M_total=1024.0, M_base=256.0, mu_rx_max=1500.0, mu_tx_max_mb=120.0, IOPS_max=2500.0):
        self.mu_0 = mu_0
        self.M_total = M_total
        self.M_base = M_base
        self.mu_rx_max = mu_rx_max
        self.mu_tx_max_bytes = mu_tx_max_mb * 1024 * 1024
        self.IOPS_max = IOPS_max
        
        self.tau_c = 0.05
        self.alpha_1, self.beta_1 = 0.0008, 1.1
        self.alpha_2, self.beta_2 = 0.0005, 1.1
        self.alpha_3 = 1000.0
        
        # --- MEMORY FIXES ---
        self.tau_m = 2.0           # Was 0.10 (Memory now lingers for 2 seconds)
        self.M_page_cache = 0.5    # Was 0.05
        
        self.requests = {}
        self.reset_state()

    def reset_state(self):
        self.t = 0.0
        self.Q_net = 0.0
        self.mu_eff = self.mu_0
        self.Q_io = 0.0
        self.Q_tx = 0.0
        self.M = self.M_base

    def register_request_type(self, name, lambda_func, w_cpu, n_ops, rx_mb, tx_mb, mem_exec_mb):
        self.requests[name] = {
            'lambda': lambda_func, 'w_cpu': w_cpu, 'n_ops': max(n_ops, 0.1),
            'rx_mb': rx_mb, 'tx_mb': tx_mb, 'mem_exec_mb': mem_exec_mb
        }

    def deregister_request_type(self, name):
        if name in self.requests: del self.requests[name]

    def update_hardware(self, mu_0=None, M_total=None, M_base=None):
        if mu_0 is not None: self.mu_0 = mu_0
        if M_total is not None: self.M_total = M_total
        if M_base is not None: self.M_base = M_base

    def _get_traffic_mix(self, t):
        names = list(self.requests.keys())
        if not names: return (0.0, np.array([]), [], 1.0, 0.1, 1e-6, 0.01, 0.01)
        lambdas = np.array([self.requests[n]['lambda'](t) for n in names])
        R_total = float(np.sum(lambdas))
        if R_total < 1e-6: return (0.0, lambdas, names, 1.0, 0.1, 1e-6, 0.01, 0.01)
        mix_ratio = lambdas / R_total
        W_CPU  = np.array([self.requests[n]['w_cpu'] for n in names])
        N_OPS  = np.array([self.requests[n]['n_ops'] for n in names])
        M_IN   = np.array([self.requests[n]['rx_mb'] for n in names])
        S_TX   = np.array([self.requests[n]['tx_mb'] for n in names])
        M_EXEC = np.array([self.requests[n]['mem_exec_mb'] for n in names])
        return (R_total, lambdas, names, max(float(np.dot(mix_ratio, W_CPU)), 0.1),
                max(float(np.dot(mix_ratio, N_OPS)), 0.1), max(float(np.dot(mix_ratio, S_TX)), 1e-6),
                float(np.dot(mix_ratio, M_IN)), float(np.dot(mix_ratio, M_EXEC)))

    def _odes(self, t, y):
        Q_net, mu_eff, Q_io, Q_tx, M = y
        (R_total, _, _, w_cpu_eff, N_ops_eff, S_tx_eff, M_in_eff, M_exec_eff) = self._get_traffic_mix(t)
        
        net_admit_factor = expit(-0.01 * (Q_net - 5000.0))
        r_admitted = self._smin(R_total, self.mu_rx_max) * net_admit_factor
        
        p_cpu_capacity = mu_eff / w_cpu_eff
        net_gate = expit(200.0 * (Q_net - 0.01))
        p_cpu = self._smin(Q_net + r_admitted, p_cpu_capacity) * net_gate
        dQ_net_dt = r_admitted - p_cpu + 10.0 * self._smax(0.0, -Q_net)
        
        iops_gen = p_cpu * N_ops_eff
        io_gate = expit(200.0 * (Q_io - 0.01))
        iops_eff = self.IOPS_max / (1.0 + self.alpha_2 * (self._smax(0.0, Q_io) ** self.beta_2))
        p_disk = self._smin(self._smax(0.0, Q_io) + iops_gen, iops_eff) * io_gate
        dQ_io_dt = iops_gen - p_disk + 10.0 * self._smax(0.0, -Q_io)
        
        p_done = p_disk / N_ops_eff
        tx_gate = expit(200.0 * (Q_tx - 0.01))
        p_tx_max_req = (self.mu_tx_max_bytes / (1024 * 1024)) / S_tx_eff
        p_tx = self._smin(self._smax(0.0, Q_tx) + p_done, p_tx_max_req) * tx_gate
        dQ_tx_dt = p_done - p_tx + 10.0 * self._smax(0.0, -Q_tx)
        
        mem_sat = expit(20.0 * (M - 0.9 * self.M_total))
        mem_net = self._smax(0.0, Q_net) * M_in_eff
        
        # --- MEMORY FIX: Direct allocation of execution memory based on throughput ---
        mem_exec = p_cpu * M_exec_eff
        
        mem_io = self._smax(0.0, Q_io) * self.M_page_cache
        mem_tx = self._smax(0.0, Q_tx) * S_tx_eff
        
        M_consumption = mem_net + mem_exec + mem_io + mem_tx
        M_cleanup = ((M - self.M_base) / self.tau_m) * (1.0 + 5.0 * mem_sat)
        dM_dt = M_consumption - M_cleanup
        
        Q_net_c = np.clip(Q_net, 0, 100000)
        Q_io_c  = np.clip(Q_io,  0, 100000)
        degraded_mu = self.mu_0 / (1.0 + self.alpha_1 * (Q_net_c ** self.beta_1) + self.alpha_2 * (Q_io_c ** self.beta_2) + self.alpha_3 * mem_sat)
        dmu_eff_dt = (degraded_mu - mu_eff) / self.tau_c
        
        return [dQ_net_dt, dmu_eff_dt, dQ_io_dt, dQ_tx_dt, dM_dt]

    def _compute_metrics(self, t, y):
        Q_net, mu_eff, Q_io, Q_tx, M = y
        R_total, lambdas, names, w_cpu_eff, N_ops_eff, S_tx_eff, M_in_eff, M_exec_eff = self._get_traffic_mix(t)
        
        net_admit_factor = expit(-0.01 * (Q_net - 5000.0))
        r_admitted = self._smin(R_total, self.mu_rx_max) * net_admit_factor
        tcp_drops = max(0.0, R_total - r_admitted)
        
        net_gate = expit(200.0 * (Q_net - 0.01))
        p_cpu = self._smin(Q_net + r_admitted, mu_eff / w_cpu_eff) * net_gate
        
        iops_gen = p_cpu * N_ops_eff
        io_gate = expit(200.0 * (Q_io - 0.01))
        iops_eff = self.IOPS_max / (1.0 + self.alpha_2 * (max(0.0, Q_io) ** self.beta_2))
        p_disk = self._smin(max(0.0, Q_io) + iops_gen, iops_eff) * io_gate
        
        p_done = p_disk / N_ops_eff
        tx_gate = expit(200.0 * (Q_tx - 0.01))
        p_tx_max_req = (self.mu_tx_max_bytes / (1024 * 1024)) / S_tx_eff
        p_tx = self._smin(max(0.0, Q_tx) + p_done, p_tx_max_req) * tx_gate
        
        latency = (max(0.0, Q_net) + max(0.0, Q_io) + max(0.0, Q_tx)) / max(R_total, 1e-6)
        mem_sat = expit(20.0 * (M - 0.9 * self.M_total))
        
        cpu_util = (p_cpu * w_cpu_eff) / max(self.mu_0, 1e-6)
        io_util = iops_gen / max(self.IOPS_max, 1e-6)
        rx_util = r_admitted / max(self.mu_rx_max, 1e-6)
        tx_mb_max = self.mu_tx_max_bytes / (1024 * 1024)
        tx_util = (p_tx * S_tx_eff) / max(tx_mb_max, 1e-6)
        mem_util = M / self.M_total
        
        Q_net_c = np.clip(Q_net, 0, 100000)
        Q_io_c  = np.clip(Q_io,  0, 100000)
        degraded_mu = self.mu_0 / (1.0 + self.alpha_1 * (Q_net_c ** self.beta_1) + self.alpha_2 * (Q_io_c ** self.beta_2) + self.alpha_3 * mem_sat)
        
        return {
            't': t, 'Q_net': Q_net, 'mu_eff': mu_eff, 'Q_io': Q_io, 'Q_tx': Q_tx, 'M': M,
            'R_total': R_total, 'lambdas': lambdas, 'request_names': names,
            'w_cpu_eff': w_cpu_eff, 'N_ops_eff': N_ops_eff, 'S_tx_eff': S_tx_eff,
            'M_in_eff': M_in_eff, 'M_exec_eff': M_exec_eff, 'tcp_drops': tcp_drops,
            'p_cpu': p_cpu, 'p_disk': p_disk, 'p_tx': p_tx, 'latency': latency,
            'mem_sat': mem_sat, 'cpu_util': cpu_util, 'io_util': io_util,
            'rx_util': rx_util, 'tx_util': tx_util, 'mem_util': mem_util,
            'r_admitted': r_admitted, 'net_admit_factor': net_admit_factor,
            'iops_gen': iops_gen, 'degraded_mu': degraded_mu
        }

    def run(self, t_end, dt=0.05):
        while self.t < t_end:
            current_metrics = self._compute_metrics(self.t, [self.Q_net, self.mu_eff, self.Q_io, self.Q_tx, self.M])
            yield current_metrics
            
            step_duration = min(dt, t_end - self.t)
            y0 = [self.Q_net, self.mu_eff, self.Q_io, self.Q_tx, self.M]
            sol = solve_ivp(self._odes, [self.t, self.t + step_duration], y0, method='BDF', max_step=0.01)
            self.t += step_duration
            self.Q_net, self.mu_eff, self.Q_io, self.Q_tx, self.M = sol.y[:, -1]
            
        final_metrics = self._compute_metrics(self.t, [self.Q_net, self.mu_eff, self.Q_io, self.Q_tx, self.M])
        yield final_metrics

    @staticmethod
    def _smax(x, y, k=10.0): return np.logaddexp(k * x, k * y) / k
    @staticmethod
    def _smin(a, b, k=10.0): return a + b - ServerDynamicsSimulator._smax(a, b, k)