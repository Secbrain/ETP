# ETP

[ETP: An Entanglement Transport Protocol for Deadline- and Reliability-Aware Quantum Networks](paper/manuscript.pdf)

## Getting Started Instructions

ETP schedules Bell-pair delivery under fidelity, deadline and reliability constraints. This package supports functional evaluation of an independent implementation with generated topologies and request streams. The local simulator uses analytic pair states. Its measurements can differ from the paper.

### Quick start

Use CPython 3.12. The local backend requires only the standard library. From the directory containing `run.py`, run

```bash
python run.py --quick --workers 2 --out out/quick
python -m etp.check out/quick
```

The first command runs the tests and exercises five policies on a 50-node network with seed 11001. The final command should report `network_trials` equal to 5 and `backend` equal to `local`. It checks request identities, resource accounting and summary statistics.

## Detailed Instructions

### Local experiments

Choose a fresh output directory for each run. The [configuration](config.json) sets the workload, link, memory and timing parameters.

```bash
python run.py --suite overall ablation --workers 4 --out out/main
python run.py --suite all --workers 4 --out out/local
```

Use `--suite` to select one or more experiments. Run `python run.py --help` for the complete list. The default campaign uses 30 seeds per condition. The `scale` suite measures controller scheduling separately. Local controller timing uses one process.

Inspect `runs.csv` for individual trials and `summary.csv` for aggregate metrics. Qualified goodput counts pairs delivered by the deadline at the requested fidelity per second. Success uses all requests as the denominator. Conditional success uses admitted requests. Controller trials write `scale_runs.csv` and `scale_summary.csv`.

The suites correspond to the results in the paper as follows. Table 2 corresponds to `config.json`.

| Suite | Paper |
| --- | --- |
| `overall` | Table 3 |
| `load` | Figure 6(a) |
| `fidelity` | Figure 6(b), Table 4 |
| `reliability` | Figure 7 |
| `ablation` | Table 5 |
| `fairness` | Figure 8 |
| `coherence` | Table 6 |
| `error` | Figure 9 |
| `failures` | Table 7 |
| `scale` | Figure 10 |

### Protocol checks

```bash
python -m unittest discover -s tests
python -m etp.replay --policy ETP --topology geo50 --seed 11001 --out out/trace
python -m etp.tracecheck out/trace
```

The trace check follows reservations, pair ancestry, swap and purification operations, and handoffs. Both backends share the [planner](etp/planning.py), [controller](etp/control.py) and [scheduler](etp/simulation.py).

### NetSquid

Use a compatible Python environment with [NetSquid access](https://netsquid.org/). On Linux, install the simulator in a virtual environment and authenticate to its package index when prompted.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://pypi.netsquid.org netsquid
python -m pip check
python -m etp.quantum
python run.py --backend netsquid --quick --workers 1 --out out/quantum
```

The quantum checks exercise the density-matrix circuits, memory noise, event timing and cancellation. The selected backend must be available.

### 16-core server

Use Linux with 16 distinct CPU cores available to the process. Preflight checks CPU affinity, quotas, workers and the controller. The default server run uses NetSquid for network trials and 16 processes for controller timing.

```bash
python server.py --preflight
python server.py --out out/server
python -m etp.check out/server --full
```

Use `--backend local` for analytic network trials or `--suite scale` for the controller alone. Check these runs with `python -m etp.check OUTPUT_DIR`. Add `--actions` to verify a parallel controller run against serial scheduling. For a functional check without timing, run `python -m etp.parallel --functional --epochs 100`.

## License

The source code is released under the [MIT License](LICENSE).
The accompanying paper is excluded from this license.
