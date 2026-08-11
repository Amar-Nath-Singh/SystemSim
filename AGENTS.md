# AGENTS.md

Hybrid fluid model of a request-serving server (`numpy`/`scipy`/`matplotlib`). This is a modeling/learning repo: **no tests, no lint, no CI, no README** — verification is `python -c "import ..."` plus a GUI run.

## Entrypoints (in order of "actually works")

- `interactive_viz.py` — the only healthy entrypoint. `python interactive_viz.py` opens a matplotlib dashboard (scenarios, sliders, Disk/Net/CPU/GC-Stall fail buttons). Imports cleanly.
- `scenario_analysis.py` — batch analysis (scenario/load/failure/severity sweeps A–F, plus G scenario verdicts, H transient-load, I failure-scenarios). `python scenario_analysis.py` runs end-to-end (exit 0, ~10 min). Staged in git. Includes a `STREAM` request class (0.25 MB responses) used only to saturate TX bandwidth; scenarios can use callable lambdas as the rate slot for time-varying load.
- `server_simulator.py` — the model. Its `__main__` self-test is currently **broken** (see gotcha below).
- `main.py` — **broken**: `from plot_results import plot_results` fails with `ModuleNotFoundError`. Do not rely on it.

## Gotchas an agent will hit

- `register_request_type(name, lambda_func, w_cpu, n_ops, rx_mb, tx_mb, mem_exec_mb, ...)` raises `AttributeError: 'ServerDynamicsSimulator' object has no attribute 'default_locality_rate'` unless you also pass `locality_rate=` and `working_set_mb=` explicitly. The fallback attributes are never defined. `interactive_viz.py` always passes them — mirror that pattern.
- `run(t_end, dt)` is a generator yielding per-step metric dicts. It **never populates `sim.history`**; only `interactive_viz` maintains its own `history`. Valid metric keys live in `_compute_metrics` (e.g. `Q_tx_mb`, `latency_estimate`, `mu_eff`, `degraded_mu`).
- `dump/` is stale backups of older model versions (`ode.py`, `plot_results.py`, `server_simulator copy 2.py`). `dump/plot_results.py` references metric keys (`latency`, `Q_tx`) and a `sim.history` attribute that do not exist in the current simulator. Treat `dump/` as read-only reference, never import it.
- `.gitignore` says `dumps/` but the directory is `dump/` (singular), so `dump/` is **not** ignored and shows up untracked. Also, `__pycache__/*.pyc` files are committed to git; don't add new ones by running files (or ignore them consistently).

## Model invariants (read before editing `_rates`/`_odes`)

- CPU capacity is enforced in **work/s** (`sum(x_i * w_i) <= mu_eff`), not in req/s.
- No temperature/thermal state exists — scope excludes it deliberately.
- Latency is a fluid/Little's-law estimate, not per-request tracing.
- `mu_eff` changes only through explicit `FailureEvent`s (kinds: `disk_fail`, `nic_tx_down`, `nic_rx_down`, `cpu_fail`, `process_crash`, `gc_stall`); `_fire_failure`/`_update_recoveries` handle them.
- `gc_stall` has two levers in its `params`: `residual_work` (0.0 = full stop-the-world pause → `mu_eff *= residual_work`) and `stall_tau` (GC cleanup time constant → the `M_app` drain lever). `M_app` now has a real inflow (`garbage_survival_rate=0.01` of completed-request memory), so a long unresolved stall creeps toward OOM. Interactive GC-Stall button uses `residual_work=0.0`.

## Misc

- Runtime deps: `numpy`, `scipy`, `matplotlib` (installed; Python 3.13 / Windows). GUI entrypoints need a display/backend.
- `package.json`/`node_modules` only exist to install `opencode-ai` for OpenCode itself — unrelated to the simulation.
- `todo.txt` is a system-design study tree (learning notes), not project instructions.
