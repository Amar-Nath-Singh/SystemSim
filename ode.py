import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.special import expit  # Numerically stable sigmoid

# ==========================================
# 1. System Parameters & Hardware Limits
# ==========================================
mu_rx_max = 1500.0                   # Max RX rate (req/s) - somaxconn limit
mu_tx_max_bytes = 120 * 1024 * 1024 # Max TX rate (120 MB/s)
IOPS_max = 2500.0                   # Max Disk IOPS

mu_0 = 1500.0                       # Baseline CPU capacity (work units/s)
tau_c = 0.05                        # CPU response time constant
alpha_1, beta_1 = 0.0008, 1.1       # Context switch factor
alpha_2, beta_2 = 0.0005, 1.1       # iowait degradation factor
alpha_3 = 1000.0                    # OOM / Swap memory penalty factor

M_total = 1024.0                    # Total System RAM (1024 MB / 1 GB)
M_base = 500.0                      # Base OS RAM (MB)
M_page_cache = 0.05                 # MB per queued disk op (constant for all I/O)
tau_m = 0.10                        # Memory cleanup/GC time constant

# ==========================================
# 2. Smooth Math Approximations (Robust)
# ==========================================
def smax(x, y, k=10.0):
    """Numerically stable smooth maximum."""
    return np.logaddexp(k*x, k*y) / k

def smin(a, b, k=10.0):
    """Numerically stable smooth minimum."""
    return a + b - smax(a, b, k)

# ==========================================
# 3. N-Class Traffic Modeling & Profiles
# ==========================================
# Columns: [CPU_cost, IOPS_cost, RX_MB, TX_MB, MEM_exec_MB]
request_profiles = np.array([
    [1.0, 1.0, 0.01, 4/1024, 0.05],   # GET: Low exec mem, high TX
    [3.0, 0.1, 0.02, 0.5/1024, 2.0],  # AUTH: High exec mem (crypto buffers), low TX
    [0.5, 5.0, 0.5, 1/1024, 0.1],     # UPLOAD: High RX, low exec mem
    [50.0, 0.0, 0.01, 10/1024, 150.0] # HEAVY AI TASK: Massive exec mem!
])

# Extract columns for vectorized math
W_CPU       = request_profiles[:, 0]
N_OPS       = request_profiles[:, 1]
M_IN_MB     = request_profiles[:, 2]
S_TX_MB     = request_profiles[:, 3]
M_EXEC_MB   = request_profiles[:, 4]

def get_lambdas(t):
    """Returns array of N arrival rates (req/s) at time t"""
    return np.array([
        400.0 + 800.0 * np.exp(-((t - 0.5) / 0.1) ** 2),  # GET
        150.0 + 50.0 * np.sin(2 * np.pi * t),              # AUTH
        50.0 + 200.0 * np.exp(-((t - 0.8) / 0.15) ** 2),   # UPLOAD
        5.0 * np.exp(-((t - 1.0) / 0.2) ** 2)              # HEAVY AI TASK
    ])

def get_traffic_mix(t):
    """Calculates Mean-Field weighted averages for the ODE"""
    lambdas = get_lambdas(t)
    R_total = np.sum(lambdas)
    
    if R_total < 1e-6:
        return 0.0, lambdas, 1.0, 0.1, 1e-6, 0.01, 0.01
    
    mix_ratio = lambdas / R_total
    
    w_cpu_eff   = max(np.dot(mix_ratio, W_CPU), 0.1)
    N_ops_eff   = max(np.dot(mix_ratio, N_OPS), 0.1)
    S_tx_eff    = max(np.dot(mix_ratio, S_TX_MB), 1e-6)
    M_in_eff    = np.dot(mix_ratio, M_IN_MB)
    M_exec_eff  = np.dot(mix_ratio, M_EXEC_MB)
    
    return R_total, lambdas, w_cpu_eff, N_ops_eff, S_tx_eff, M_in_eff, M_exec_eff

# ==========================================
# 4. Core ODE System
# ==========================================
def system_odes(t, y):
    Q_net, mu_eff, Q_io, Q_tx, M = y
    
    R_total, lambdas, w_cpu_eff, N_ops_eff, S_tx_eff, M_in_eff, M_exec_eff = get_traffic_mix(t)
    
    # --- Network RX & TCP Backpressure ---
    # Smoothly drop packets if Q_net exceeds 5000
    net_admit_factor = expit(-0.01 * (Q_net - 5000.0))
    r_admitted_raw = smin(R_total, mu_rx_max)
    r_admitted = r_admitted_raw * net_admit_factor
    
    # --- CPU Processing ---
    p_cpu_capacity = mu_eff / w_cpu_eff
    # Gate ensures outflow approaches 0 as queue empties
    net_gate = expit(200.0 * (Q_net - 0.01)) 
    p_cpu = smin(Q_net + r_admitted, p_cpu_capacity) * net_gate
    dQ_net_dt = r_admitted - p_cpu
    
    # --- Disk IO ---
    iops_gen = p_cpu * N_ops_eff
    io_gate = expit(200.0 * (Q_io - 0.01))
    iops_eff = IOPS_max / (1.0 + alpha_2 * (smax(0.0, Q_io) ** beta_2))
    p_disk = smin(iops_gen, iops_eff) * io_gate
    dQ_io_dt = iops_gen - p_disk
    
    # --- Network TX ---
    p_done = p_disk / N_ops_eff
    tx_gate = expit(200.0 * (Q_tx - 0.01))
    p_tx_max_req = (mu_tx_max_bytes / (1024 * 1024)) / S_tx_eff
    p_tx = smin(p_done, p_tx_max_req) * tx_gate
    dQ_tx_dt = p_done - p_tx
    
    # --- Multi-Stage Memory & OOM Penalty ---
    mem_sat = expit(20.0 * (M - 0.9 * M_total))
    
    # 1. Network Queue RAM
    mem_net = smax(0.0, Q_net) * M_in_eff
    
    # 2. CPU Execution RAM (Little's Law: active_items = rate * service_time)
    active_cpu_items = p_cpu * (w_cpu_eff / max(mu_eff, 1.0))
    mem_exec = active_cpu_items * M_exec_eff
    
    # 3. Disk IO Page Cache RAM
    mem_io = smax(0.0, Q_io) * M_page_cache
    
    # 4. TX Queue RAM
    mem_tx = smax(0.0, Q_tx) * S_tx_eff
    
    M_consumption = mem_net + mem_exec + mem_io + mem_tx
    M_cleanup = ((M - M_base) / tau_m) * (1.0 + 5.0 * mem_sat)
    dM_dt = M_consumption - M_cleanup
    
    # --- CPU Degradation Mechanics ---
    Q_net_c = np.clip(Q_net, 0, 100000)
    Q_io_c  = np.clip(Q_io, 0, 100000)
    
    degraded_mu = mu_0 / (1.0 + alpha_1 * (Q_net_c ** beta_1) + alpha_2 * (Q_io_c ** beta_2) + alpha_3 * mem_sat)
    dmu_eff_dt = (degraded_mu - mu_eff) / tau_c
    
    return [dQ_net_dt, dmu_eff_dt, dQ_io_dt, dQ_tx_dt, dM_dt]

# ==========================================
# 5. Execution & Integration
# ==========================================
y0 = [0.0, mu_0, 0.0, 0.0, M_base]
t_span = (0.0, 1.5)
t_eval = np.linspace(0.0, 1.5, 1500)

# BDF solver with max_step to handle stiff transitions smoothly
sol = solve_ivp(system_odes, t_span, y0, t_eval=t_eval, method='BDF', max_step=0.01)

t = sol.t
Q_net, mu_eff, Q_io, Q_tx, M = sol.y

# ==========================================
# 6. Post-Processing for Plots
# ==========================================
R_total = np.zeros_like(t)
l_get = np.zeros_like(t)
l_auth = np.zeros_like(t)
l_upload = np.zeros_like(t)
l_ai = np.zeros_like(t)
w_cpu_eff = np.zeros_like(t)
N_ops_eff = np.zeros_like(t)
S_tx_eff = np.zeros_like(t)
M_in_eff = np.zeros_like(t)
M_exec_eff = np.zeros_like(t)

for i, ti in enumerate(t):
    res = get_traffic_mix(ti)
    R_total[i] = res[0]
    lambdas = res[1]
    l_get[i] = lambdas[0]
    l_auth[i] = lambdas[1]
    l_upload[i] = lambdas[2]
    l_ai[i] = lambdas[3]
    w_cpu_eff[i] = res[2]
    N_ops_eff[i] = res[3]
    S_tx_eff[i] = res[4]
    M_in_eff[i] = res[5]
    M_exec_eff[i] = res[6]

net_admit_factor = expit(-0.01 * (Q_net - 5000.0))
r_admitted = np.array([smin(r, mu_rx_max) for r in R_total]) * net_admit_factor
tcp_drops = np.maximum(0, R_total - r_admitted)

p_cpu = np.array([smin(Q_net[i] + r_admitted[i], mu_eff[i] / w_cpu_eff[i]) for i in range(len(t))])

iops_gen = p_cpu * N_ops_eff
iops_eff = IOPS_max / (1.0 + alpha_2 * (np.maximum(0.0, Q_io) ** beta_2))
p_disk = np.minimum(iops_gen, iops_eff)
p_done = p_disk / N_ops_eff
p_tx_max_req = (mu_tx_max_bytes / (1024 * 1024)) / S_tx_eff
p_tx = np.minimum(p_done, p_tx_max_req)

# Clamp queues to 0 for display purposes (gates keep them ~0, but float math might yield -0.001)
latency = (np.maximum(0, Q_net) + np.maximum(0, Q_io) + np.maximum(0, Q_tx)) / np.maximum(R_total, 1e-6)
mem_sat = expit(20.0 * (M - 0.9 * M_total))

cpu_active_pct = (p_cpu * w_cpu_eff / mu_0) * 100.0
iowait_pct = np.maximum(0.0, (1.0 - (mu_eff / mu_0))) * 100.0
ram_util_pct = (M / M_total) * 100.0
disk_util_pct = (p_disk / IOPS_max) * 100.0
net_rx_util_pct = (r_admitted / mu_rx_max) * 100.0
net_tx_util_pct = (p_tx / p_tx_max_req) * 100.0

# ==========================================
# 7. Plotting (4 Figures)
# ==========================================
plt.style.use('seaborn-v0_8-darkgrid')

# --- FIGURE 1: HTop-Style Hardware Utilization ---
fig1, axes1 = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
fig1.suptitle('FIGURE 1: HTop-Style Hardware Utilization (%)', fontsize=16, fontweight='bold')

axes1[0].plot(t, cpu_active_pct, 'b-', linewidth=2, label='CPU Active Execution (%)')
axes1[0].plot(t, iowait_pct, 'r--', linewidth=2, label='CPU iowait / Stall (%)')
axes1[0].fill_between(t, 0, 120, where=mem_sat > 0.5, color='red', alpha=0.2, label='OOM/Swap Active')
axes1[0].set_ylabel('CPU Load (%)')
axes1[0].set_ylim(0, 120)
axes1[0].legend(loc='upper right')

axes1[1].plot(t, ram_util_pct, 'm-', linewidth=2, label='RAM Utilization (%)')
axes1[1].axhline(90, color='red', linestyle=':', label='90% Danger Threshold')
axes1[1].set_ylabel('Memory (%)')
axes1[1].set_ylim(45, 105)
axes1[1].legend(loc='upper left')

axes1[2].plot(t, disk_util_pct, 'darkorange', linewidth=2, label='Disk IOPS Util (%)')
axes1[2].set_ylabel('Disk Util (%)')
axes1[2].set_ylim(0, 110)
axes1[2].legend(loc='upper right')

axes1[3].plot(t, net_rx_util_pct, 'g-', linewidth=2, label='Net RX Util (%)')
axes1[3].plot(t, net_tx_util_pct, 'purple', linewidth=2, linestyle='--', label='Net TX Util (%)')
axes1[3].set_xlabel('Time t (seconds)', fontsize=12)
axes1[3].set_ylabel('Network (%)')
axes1[3].set_ylim(0, 110)
axes1[3].legend(loc='upper right')

plt.tight_layout()
plt.savefig('htop_hardware_utilization.png')

# --- FIGURE 2: Internal Mechanics ---
fig2, axes2 = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
fig2.suptitle('FIGURE 2: System Internal Mechanics', fontsize=16, fontweight='bold')

axes2[0].plot(t, R_total, 'k-', linewidth=2, label=r'Total Inbound Demand $R(t)$')
axes2[0].plot(t, p_cpu, 'b-', linewidth=2, label=r'CPU Processing Rate $P_{cpu}$')
axes2[0].plot(t, p_done, 'g-', linewidth=2, label=r'Completed Rate $P_{done}$')
axes2[0].set_ylabel('Req / sec')
axes2[0].legend(loc='upper right')

axes2[1].plot(t, Q_net, 'blue', linewidth=2, label=r'Network Queue $Q_{net}$')
axes2[1].plot(t, Q_io, 'saddlebrown', linewidth=2, linestyle='--', label=r'Disk I/O Queue $Q_{io}$')
axes2[1].plot(t, Q_tx, 'darkmagenta', linewidth=2, linestyle='-.', label=r'Transmit Queue $Q_{tx}$')
axes2[1].set_ylabel('Backlog (Items)')
axes2[1].legend(loc='upper left')

axes2[2].plot(t, mu_0 * np.ones_like(t), 'k:', label=r'Nominal CPU Cap $\mu_0$')
axes2[2].plot(t, mu_eff, 'c-', linewidth=2, label=r'Effective CPU Cap $\mu_{eff}$')
axes2[2].fill_between(t, 0, 1600, where=mem_sat > 0.5, color='red', alpha=0.2, label='Memory Stall')
axes2[2].set_ylabel('Capacity (work/s)')
axes2[2].legend(loc='upper right')

axes2[3].plot(t, iops_gen, 'darkorange', linewidth=2, label='Generated IOPS')
axes2[3].plot(t, p_disk, 'brown', linewidth=2, linestyle='--', label='Cleared IOPS')
axes2[3].axhline(IOPS_max, color='red', linestyle=':', label='Max IOPS Limit')
axes2[3].set_xlabel('Time t (seconds)', fontsize=12)
axes2[3].set_ylabel('IOPS')
axes2[3].legend(loc='upper right')

plt.tight_layout()
plt.savefig('internal_working_mechanics.png')

# --- FIGURE 3: Traffic Mix & Latency ---
fig3, axes3 = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
fig3.suptitle('FIGURE 3: N-Class Traffic Mix & End-to-End Latency', fontsize=16, fontweight='bold')

axes3[0].stackplot(t, l_get, l_auth, l_upload, l_ai, labels=['GET Req', 'AUTH Req', 'UPLOAD Req', 'AI TASK Req'], colors=['blue', 'orange', 'green', 'red'], alpha=0.7)
axes3[0].set_ylabel('Inbound Rate (req/s)')
axes3[0].legend(loc='upper left')

axes3[1].plot(t, tcp_drops, 'r-', linewidth=2, label='TCP Packet Drops (req/s)')
axes3[1].set_ylabel('Dropped Reqs')
axes3[1].legend(loc='upper right')

axes3[2].plot(t, latency * 1000, 'purple', linewidth=2, label='End-to-End Latency (Little\'s Law)')
axes3[2].set_xlabel('Time t (seconds)', fontsize=12)
axes3[2].set_ylabel('Latency (ms)')
axes3[2].legend(loc='upper right')

plt.tight_layout()
plt.savefig('traffic_mix_and_latency.png')

# --- FIGURE 4: System Limits & Penalties ---
fig4, axes4 = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
fig4.suptitle('FIGURE 4: System Saturation & Limit Mechanics', fontsize=16, fontweight='bold')

axes4[0].plot(t, M, 'm-', linewidth=2, label='Active Memory $M(t)$ (MB)')
axes4[0].axhline(M_total, color='red', linestyle='--', label=f'RAM Limit ({M_total} MB)')
axes4[0].fill_between(t, 0, M_total, where=mem_sat > 0.5, color='red', alpha=0.2, label='OOM / Swap Triggered')
axes4[0].set_ylabel('Memory (MB)')
axes4[0].set_ylim(400, 1100)
axes4[0].legend(loc='upper left')

axes4[1].plot(t, w_cpu_eff, 'b-', linewidth=2, label=r'Effective CPU Weight per Req ($\bar{w}_{cpu}$)')
axes4[1].plot(t, N_ops_eff, 'darkorange', linewidth=2, linestyle='--', label=r'Effective IOPS per Req ($\bar{N}_{ops}$)')
axes4[1].plot(t, M_exec_eff, 'g-', linewidth=2, linestyle=':', label=r'Effective Exec RAM per Req ($\bar{M}_{exec}$)')
axes4[1].set_ylabel('Weighted Avg Cost')
axes4[1].legend(loc='upper right')

axes4[2].plot(t, mem_sat * 100, 'r-', linewidth=2, label='Memory Saturation Penalty (%)')
axes4[2].set_xlabel('Time t (seconds)', fontsize=12)
axes4[2].set_ylabel('Penalty Severity (%)')
axes4[2].legend(loc='upper left')

plt.tight_layout()
plt.savefig('system_limits_and_penalties.png')

print("Final upgraded code executed successfully. 4 figures generated.")