# main.py
# Driver that runs the simulator with discrete events, then invokes
# the separate plotting module to render the 4 diagnostic figures.

import numpy as np

from server_simulator import ServerDynamicsSimulator
from plot_results import plot_results


def main():
    sim = ServerDynamicsSimulator()

    # --- Register initial 5-dim request profiles ---
    # [w_cpu, n_ops, rx_mb, tx_mb, mem_exec_mb]
    sim.register_request_type(
        "GET",
        lambda t: 400.0 + 800.0 * np.exp(-((t - 0.5) / 0.1) ** 2),
        1.0, 1.0, 0.01, 4/1024, 0.05)
    sim.register_request_type(
        "AUTH",
        lambda t: 150.0 + 50.0 * np.sin(2 * np.pi * t),
        3.0, 0.1, 0.02, 0.5/1024, 2.0)
    sim.register_request_type(
        "UPLOAD",
        lambda t: 50.0 + 200.0 * np.exp(-((t - 0.8) / 0.15) ** 2),
        0.5, 5.0, 0.5, 1/1024, 0.1)

    print("Starting simulation generator loop...")

    # --- Iterate the generator (inspect / mutate between steps) ---
    for state in sim.run(t_end=1.5, dt=0.1):
        print(f"Time: {state['t']:.2f}s | "
              f"RAM: {state['M']:.2f} MB | "
              f"Drops: {state['tcp_drops']:.2f} req/s | "
              f"Endpoints: {state['request_names']}")

        # DISCRETE EVENT 1: Admin adds RAM
        if np.isclose(state['t'], 0.6):
            print(">>> EVENT: Admin upgrading server RAM to 2GB...")
            sim.update_hardware(M_total=2048.0)

        # DISCRETE EVENT 2: Heavy AI task arrives
        if np.isclose(state['t'], 1.0) and "AI_TASK" not in sim.requests:
            print(">>> EVENT: AI Processing endpoint hit! "
                  "Registering heavy traffic...")
            sim.register_request_type(
                "AI_TASK",
                lambda t: 5.0 * np.exp(-((t - 1.1) / 0.2) ** 2),
                50.0, 0.0, 0.01, 10/1024, 150.0)

        # DISCRETE EVENT 3: Admin disables UPLOAD endpoint
        if np.isclose(state['t'], 1.3) and "UPLOAD" in sim.requests:
            print(">>> EVENT: Admin deregistering UPLOAD endpoint to "
                  "save Disk IO...")
            sim.deregister_request_type("UPLOAD")

    print("Simulation finished.")

    # --- Generate the 4 standard figures from history ---
    print("Rendering diagnostic plots...")
    plot_results(sim, save_prefix=None, show=True)


if __name__ == "__main__":
    main()