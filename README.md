# ETP

ETP: An Entanglement Transport Protocol for Deadline- and Reliability-Aware Quantum Networks

Download [ETP-AE-revised.zip](ETP-AE-revised.zip), extract it, and follow the README inside the ETP directory. The package contains source code, configuration, the accepted manuscript, functional tests, and instructions for the local, NetSquid and 16-core execution modes.

For a quick local check, use CPython 3.12.

    python run.py --verify
    python run.py --quick --workers 2 --out out/quick
    python -m etp.check out/quick

The package supports functional evaluation of an independent implementation using generated workloads.
