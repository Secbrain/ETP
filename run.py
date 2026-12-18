"""Run and validate ETP experiments."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import time
import unittest
from etp import campaign, check, scale, validate
from etp.model import ROOT, config


def check_options(c, panels, workers):
    if workers < 1:
        raise ValueError("Positive worker count required")
    integers = set(
        """base_seed topology_seed duration_ms warmup_ms seeds slots paths swap_us
        signal_us purify_us purify_rounds calibration_samples slack_us debt_epoch_us
        lease_us parallel_limit failure_ms recovery_bin_ms controller_epochs""".split()
    )
    nonnegative = set(
        """f_sd swap_us signal_us purify_us purify_rounds warmup_ms swap_p
        age_boost feedback fairness_weight debt_gain hysteresis risk_discount""".split()
    )
    for key, value in c.items():
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if key in integers and type(value) is not int:
            raise ValueError(f"{key} must be an integer")
        if key in ("base_seed", "topology_seed"):
            continue
        if key in nonnegative:
            if value < 0:
                raise ValueError(f"{key} cannot be negative")
        elif value <= 0:
            raise ValueError(f"{key} must be positive")
    for key in (
        "link_p",
        "swap_p",
        "feedback",
        "admission_margin",
        "risk_discount",
        "confidence_floor",
    ):
        if c[key] > 1:
            raise ValueError(f"{key} must be at most one")
    if c["link_hz"] > 1e6 or not 0.25 <= c["f_mean"] <= 1:
        raise ValueError("Invalid link frequency or mean fidelity")
    if (
        "failures" in panels
        and c["duration_ms"] * 1000 // 2 < (c["failure_ms"] + c["recovery_bin_ms"]) * 1000
    ):
        raise ValueError("The failure panel requires at least one complete recovery bin")


def main(server=False):
    from etp import hardware, parallel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        nargs="+",
        choices=("all", "network", "scale", *campaign.SUITES),
        default=["all"] if server else ["overall"],
    )
    p.add_argument("--quick", action="store_true", help="Use one seed per selected network point")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Verify package checksums and default parameters, then exit",
    )
    p.add_argument("--seeds", type=int)
    p.add_argument("--first-seed", type=int)
    if server:
        p.add_argument("--cpus", type=int, nargs=hardware.CORES, metavar="CPU")
        p.add_argument(
            "--preflight", action="store_true", help="Check CPU placement, backend and controller"
        )
        p.set_defaults(workers=hardware.CORES)
    else:
        p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    p.add_argument(
        "--backend",
        choices=("local", "netsquid", "netsquid-clock"),
        default="netsquid" if server else "local",
    )
    p.add_argument("--resume", action="store_true", help="Continue network jobs in --out")
    p.add_argument(
        "--out", type=Path, default=ROOT / "out" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    p.add_argument("--duration-ms", type=int)
    p.add_argument("--warmup-ms", type=int)
    p.add_argument("--config", type=Path, help="Local JSON overrides for a sensitivity experiment")
    args = p.parse_args()
    start = time.monotonic()
    if args.verify:
        validate.verify()
        check_options(config(), campaign.SUITES, 1)
        return
    c = config()
    if args.config:
        try:
            custom = json.loads(args.config.read_text(encoding="utf8"))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        if not isinstance(custom, dict):
            p.error("Expected a JSON object for --config")
        unknown = set(custom) - set(c)
        if unknown:
            p.error(f"Unknown parameters {sorted(unknown)}")
        c.update(custom)
    for field in ("duration_ms", "warmup_ms", "seeds"):
        if getattr(args, field) is not None:
            c[field] = getattr(args, field)
    if args.quick:
        if args.seeds is not None:
            p.error("Choose --seeds or --quick")
        c["seeds"] = 1
    if args.out.exists() and not args.resume and not (server and args.preflight):
        p.error("Choose a new output directory")
    panels = (
        campaign.SUITES
        if {"all", "network"}.intersection(args.suite)
        else tuple(x for x in args.suite if x != "scale")
    )
    try:
        check_options(c, panels, args.workers)
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))
    machine = physics = None
    network_jobs = bool(panels)
    requested_controller = None
    if {"scale", "all"}.intersection(args.suite):
        requested_controller = "parallel" if server else "serial"
    if args.resume and not network_jobs:
        p.error("Use a new output directory for a standalone timing run")
    try:
        if server:
            machine = hardware.host(args.cpus)
            print(json.dumps(machine, indent=2), flush=True)
        if network_jobs and args.backend == "netsquid":
            from etp.quantum import preflight

            physics = preflight()
            print(json.dumps(physics, indent=2), flush=True)
        elif network_jobs and args.backend == "netsquid-clock":
            from etp.backend import check_clock

            check_clock("netsquid-clock")
        if server and args.preflight:
            if network_jobs:
                print(
                    json.dumps(
                        hardware.probe_pool(machine["cpus"], args.backend, physics), indent=2
                    )
                )
            print(json.dumps(parallel.functional(machine["cpus"], c), indent=2))
            return
    except (RuntimeError, ImportError, ValueError) as exc:
        p.error(str(exc))
    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(tests)
    if not result.wasSuccessful() or result.testsRun < 110:
        raise SystemExit(1)
    seed = c["base_seed"] if args.first_seed is None else args.first_seed
    seeds = list(range(seed, seed + c["seeds"]))

    if panels:
        campaign.run(
            args.out,
            c,
            panels,
            seeds,
            args.workers,
            args.backend,
            machine=machine,
            resume=args.resume,
            physics=physics,
            requested_controller=requested_controller,
        )
    if requested_controller == "parallel":
        parallel.run(args.out, seeds, c["controller_epochs"], c, machine, bool(panels))
    elif requested_controller == "serial":
        scale.run(args.out, len(seeds), c["controller_epochs"], seed, c, existing=bool(panels))

    verified = check.audit(args.out)
    print(json.dumps(verified, indent=2))
    print(f"Elapsed {time.monotonic()-start:.1f} s")
    print("Output directory", args.out)


if __name__ == "__main__":
    main()
