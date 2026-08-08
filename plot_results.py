# plot_results.py
# Standalone plotting module. Parses ServerDynamicsSimulator.history and
# produces the 4 standard diagnostic figures. Handles dynamic
# registration/deregistration by aligning 'lambdas' against the union
# of all 'request_names' ever observed.

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# Helper: reconstruct a (T, N_total) traffic matrix from ragged history
# ---------------------------------------------------------------
def _build_lambda_matrix(history):
    """Return (t_array, names_union, lambda_matrix[T, N])."""
    t = np.asarray(history['t'], dtype=float)
    T = len(t)

    # Union of all request names ever observed, preserving first-seen order
    names_union = []
    for names in history['request_names']:
        for n in names:
            if n not in names_union:
                names_union.append(n)
    N = len(names_union)
    name_to_col = {n: i for i, n in enumerate(names_union)}

    mat = np.zeros((T, N), dtype=float)
    for i, (lam_arr, names) in enumerate(
            zip(history['lambdas'], history['request_names'])):
        if len(names) == 0:
            continue
        lam_arr = np.asarray(lam_arr, dtype=float)
        for j, n in enumerate(names):
            mat[i, name_to_col[n]] = lam_arr[j]
    return t, names_union, mat


# ---------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------
def plot_results(sim, save_prefix=None, show=True):
    """
    Generate the 4 standard diagnostic figures from a simulator's history.

    Parameters
    ----------
    sim : ServerDynamicsSimulator
        Must have completed run().
    save_prefix : str or None
        If given, save figures to f'{save_prefix}_N_<name>.png'.
    show : bool
        Whether to plt.show() at the end.
    """
    h = sim.history
    t = np.asarray(h['t'], dtype=float)
    _, names_union, lam_mat = _build_lambda_matrix(h)

    # =================================================================
    # FIGURE 1 — htop-style Utilization
    # =================================================================
    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 8))
    fig1.suptitle('Server Resource Utilization (htop view)', fontsize=14,
                  fontweight='bold')

    def _util_plot(ax, data, label, color, ylim_pad=1.1):
        data = np.asarray(data)
        ax.plot(t, data * 100.0, color=color, lw=2)
        ax.set_title(label)
        ax.set_ylabel('Utilization (%)')
        ax.set_ylim(0, max(100.0, data.max() * 100.0 * ylim_pad))
        ax.grid(alpha=0.3)

    _util_plot(axes1[0, 0], h['cpu_util'], 'CPU Utilization', 'green')
    _util_plot(axes1[0, 1], h['io_util'],  'Disk IO Utilization', 'orange')

    # Memory util with OOM line
    mem_util = np.asarray(h['mem_util']) * 100.0
    axes1[0, 2].plot(t, mem_util, color='purple', lw=2)
    axes1[0, 2].axhline(90.0, color='red', ls='--', alpha=0.6,
                        label='OOM threshold (0.9 * M_total)')
    axes1[0, 2].set_title('Memory Utilization')
    axes1[0, 2].set_ylabel('Utilization (%)')
    axes1[0, 2].set_ylim(0, max(100.0, mem_util.max() * 1.1))
    axes1[0, 2].grid(alpha=0.3); axes1[0, 2].legend(fontsize=8)

    _util_plot(axes1[1, 0], h['rx_util'], 'Network RX Utilization', 'blue')
    _util_plot(axes1[1, 1], h['tx_util'], 'Network TX Utilization', 'red')

    # mu_eff/mu_0
    mu_ratio = np.asarray(h['mu_eff']) / sim.mu_0
    axes1[1, 2].plot(t, mu_ratio * 100.0, color='teal', lw=2)
    axes1[1, 2].axhline(100.0, color='black', ls='--', alpha=0.5,
                        label='mu_0 baseline')
    axes1[1, 2].set_title('Effective CPU Rate (mu_eff/mu_0)')
    axes1[1, 2].set_ylabel('Fraction of mu_0 (%)')
    axes1[1, 2].set_xlabel('Time (s)')
    axes1[1, 2].set_ylim(0, max(100.0, mu_ratio.max() * 100.0 * 1.1))
    axes1[1, 2].grid(alpha=0.3); axes1[1, 2].legend(fontsize=8)

    for ax in axes1[1, :]:
        ax.set_xlabel('Time (s)')
    plt.tight_layout()

    # =================================================================
    # FIGURE 2 — Internal Mechanics (Queues & Effective CPU)
    # =================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 8))
    fig2.suptitle('Internal Queue & CPU Mechanics', fontsize=14,
                  fontweight='bold')

    axes2[0, 0].plot(t, h['Q_net'], color='steelblue', lw=2)
    axes2[0, 0].set_title('Network Queue (Q_net)')
    axes2[0, 0].set_ylabel('Items'); axes2[0, 0].grid(alpha=0.3)

    axes2[0, 1].plot(t, h['Q_io'], color='darkorange', lw=2)
    axes2[0, 1].set_title('Disk IO Queue (Q_io)'); axes2[0, 1].grid(alpha=0.3)

    axes2[1, 0].plot(t, h['Q_tx'], color='crimson', lw=2)
    axes2[1, 0].set_title('Network TX Queue (Q_tx)')
    axes2[1, 0].set_ylabel('Items'); axes2[1, 0].set_xlabel('Time (s)')
    axes2[1, 0].grid(alpha=0.3)

    axes2[1, 1].plot(t, h['mu_eff'], color='teal', lw=2, label='mu_eff')
    axes2[1, 1].plot(t, h['degraded_mu'], color='red', lw=1.5, ls='--',
                    alpha=0.7, label='degraded_mu (target)')
    axes2[1, 1].axhline(sim.mu_0, color='black', ls=':', alpha=0.5,
                       label=f'mu_0={sim.mu_0}')
    axes2[1, 1].set_title('Effective CPU Rate (mu_eff vs degraded_mu)')
    axes2[1, 1].set_xlabel('Time (s)'); axes2[1, 1].grid(alpha=0.3)
    axes2[1, 1].legend(fontsize=8)

    plt.tight_layout()

    # =================================================================
    # FIGURE 3 — Traffic Mix & End-to-End Latency
    # =================================================================
    fig3, axes3 = plt.subplots(2, 1, figsize=(12, 8),
                               gridspec_kw={'height_ratios': [2, 1]})
    fig3.suptitle('Traffic Mix & End-to-End Latency', fontsize=14,
                  fontweight='bold')

    colors = plt.cm.tab10(np.linspace(0, 1, len(names_union)))
    axes3[0].stackplot(t, lam_mat.T, labels=names_union,
                       colors=colors, alpha=0.85)
    axes3[0].set_title('Traffic Mix (lambda per request type)')
    axes3[0].set_ylabel('Arrival Rate (req/s)')
    axes3[0].legend(loc='upper right', fontsize=8)
    axes3[0].grid(alpha=0.3)

    axes3[1].plot(t, h['latency'], color='black', lw=2)
    axes3[1].set_title('End-to-End Latency')
    axes3[1].set_ylabel('Latency (s)'); axes3[1].set_xlabel('Time (s)')
    axes3[1].grid(alpha=0.3)

    plt.tight_layout()

    # =================================================================
    # FIGURE 4 — System Limits & Penalties
    # =================================================================
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 8))
    fig4.suptitle('System Limits & Penalties', fontsize=14, fontweight='bold')

    axes4[0, 0].plot(t, h['tcp_drops'], color='red', lw=2)
    axes4[0, 0].set_title('TCP Drops (req/s)')
    axes4[0, 0].set_ylabel('Drops/s'); axes4[0, 0].grid(alpha=0.3)

    axes4[0, 1].plot(t, h['mem_sat'], color='purple', lw=2)
    axes4[0, 1].set_title('Memory Saturation (OOM Penalty)')
    axes4[0, 1].set_ylim(-0.05, 1.05); axes4[0, 1].grid(alpha=0.3)

    axes4[1, 0].plot(t, h['net_admit_factor'], color='blue', lw=2)
    axes4[1, 0].set_title('TCP Admit Factor (Backpressure)')
    axes4[1, 0].set_ylabel('Fraction Admitted')
    axes4[1, 0].set_xlabel('Time (s)')
    axes4[1, 0].set_ylim(-0.05, 1.05); axes4[1, 0].grid(alpha=0.3)

    axes4[1, 1].plot(t, h['mem_sat'], color='purple', lw=2, label='mem_sat')
    axes4[1, 1].plot(t, 1.0 - np.asarray(h['net_admit_factor']),
                    color='blue', lw=2, label='TCP drop frac')
    axes4[1, 1].set_title('Combined System Penalties')
    axes4[1, 1].set_xlabel('Time (s)'); axes4[1, 1].set_ylim(-0.05, 1.05)
    axes4[1, 1].grid(alpha=0.3); axes4[1, 1].legend(fontsize=8)

    plt.tight_layout()

    # ----- Save / Show -----
    if save_prefix:
        fig1.savefig(f'{save_prefix}_1_htop.png', dpi=120, bbox_inches='tight')
        fig2.savefig(f'{save_prefix}_2_mechanics.png', dpi=120, bbox_inches='tight')
        fig3.savefig(f'{save_prefix}_3_traffic.png', dpi=120, bbox_inches='tight')
        fig4.savefig(f'{save_prefix}_4_limits.png', dpi=120, bbox_inches='tight')
        print(f"Figures saved with prefix: {save_prefix}_*.png")

    if show:
        plt.show()
    else:
        plt.close('all')


# ---------------------------------------------------------------
# Convenience: dump history to a pickle for later plotting
# ---------------------------------------------------------------
def save_history(sim, path):
    import pickle
    # Convert numpy arrays in 'lambdas' to lists for portability
    safe = dict(sim.history)
    safe['lambdas'] = [np.asarray(a).tolist() for a in sim.history['lambdas']]
    with open(path, 'wb') as f:
        pickle.dump(safe, f)


def load_history_and_plot(path, mu_0=1500.0, M_total=1024.0, save_prefix=None,
                          show=True):
    import pickle
    with open(path, 'rb') as f:
        h = pickle.load(f)

    class _Dummy: pass
    sim = _Dummy()
    sim.history = h
    sim.mu_0 = mu_0
    sim.M_total = M_total
    plot_results(sim, save_prefix=save_prefix, show=show)