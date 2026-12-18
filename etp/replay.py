"""Generate or replay timestamped requests and export transport events."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from .model import config, workload, load_workload, write_workload, TOPOLOGIES, POLICIES
from .simulation import Simulation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=POLICIES, default="ETP")
    p.add_argument("--topology", choices=TOPOLOGIES, default="geo50")
    p.add_argument("--seed", type=int, default=11001)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--fault", choices=("link", "memory", "edge"))
    p.add_argument("--backend", choices=("local", "netsquid", "netsquid-clock"), default="local")
    a = p.parse_args()
    c = dict(config(), topology=a.topology, fault=a.fault)
    reqs = load_workload(a.input) if a.input else workload(c, a.seed)
    if a.backend == "netsquid":
        from .quantum import preflight

        print(preflight())
    a.out.mkdir(exist_ok=False, parents=True)
    write_workload(a.out / "requests.jsonl", reqs)
    with (a.out / "events.jsonl").open("w", encoding="utf8", newline="\n") as trace:
        sim = Simulation(c, a.policy, a.seed, a.backend, reqs, trace)
        row = sim.run()
    with (a.out / "flows.jsonl").open("w", encoding="utf8", newline="\n") as stream:
        for f in sim.flows:
            stream.write(
                json.dumps(
                    dict(
                        flow=f.uid,
                        request=asdict(f.q),
                        status=f.status,
                        raw=f.raw,
                        qualified=f.delivered,
                        attempts=f.launched,
                    )
                )
                + "\n"
            )
    (a.out / "result.json").write_text(
        json.dumps(dict(config=c, backend=a.backend, metrics=row), indent=2, allow_nan=False),
        encoding="utf8",
    )
    from .tracecheck import audit

    print(row)
    print("Verified event stream", audit(a.out))


if __name__ == "__main__":
    main()
