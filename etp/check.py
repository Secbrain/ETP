"""Audit an ETP output directory without running a quantum simulator."""
import argparse
import json
from pathlib import Path

from . import campaign, hardware, parallel, scale
from .model import ROOT, config
from .validate import check, check_records, check_serial, digest, read_results


def check_placement(machine):
    hardware.validate_placement(machine)
    check("cpu_topology" in machine, "Missing physical core mapping")


def check_design(info, timing):
    c = config()
    seeds = list(range(c["base_seed"], c["base_seed"] + c["seeds"]))
    check(info["backend"] == "netsquid", "Full evaluation requires NetSquid")
    check(info["points"] == campaign.design(), "Incomplete set of network experiments")
    check(info["workers"] == hardware.CORES, "Unexpected network worker count")
    check(info["settings"] == timing["settings"] == c, "Experiment settings differ from defaults")
    check(info["seeds"] == timing["seeds"] == seeds, "Unexpected seed set")
    check(timing["sizes"] == list(scale.SIZES), "Missing controller sizes")
    check(
        timing["epochs"] == c["controller_epochs"] and timing["warmup_epochs"] == 1,
        "Incorrect epoch counts",
    )
    check(
        info["requested_controller"] == timing["controller"] == "parallel",
        "Missing intra-epoch parallelism",
    )
    check_placement(info["machine"])
    check_placement(timing)
    check(all(timing[k] == v for k, v in info["machine"].items()), "Different server allocations")
    physics = info["physics"]
    check(
        physics["formalism"] == "DM"
        and physics["clock"] == "ns"
        and physics["qualified"] == 1
        and physics["cancellation_checked"] is True
        and physics["clock_checked"] is True
        and physics.get("gate_abort_checked") is True
        and physics.get("failed_swap_checked") is True
        and physics.get("etp_handoffs") == 4
        and physics["circuit_replays"] == 2
        and physics["dm_bell_measurements"] == 1
        and physics["dm_generated"] == 130
        and physics["dm_memory_maps"] == 3
        and physics["netsquid"]
        and physics["numpy"],
        "Incomplete NetSquid preflight",
    )
    check(
        0 < physics["purification_accepted"] == physics["dm_twirls"] < physics["trials"]
        and physics["trials"] == physics["dm_bilateral_trials"] == 64
        and physics["dm_recurrences_started"] == physics["trials"]
        and physics["dm_recurrences_cancelled"] == 0,
        "Invalid parity probe",
    )
    expected = {p.name: digest(p) for p in (ROOT / "etp").glob("*.py")}
    check(info["source_sha256"] == expected, "Network source hash mismatch")


def audit(folder, full=False, actions=False):
    def load(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    info = load("design.json") if (folder / "design.json").exists() else None
    timing = load("scale_host.json") if (folder / "scale_host.json").exists() else None
    serial = load("scale_design.json") if (folder / "scale_design.json").is_file() else None
    check(info or timing or serial, "Expected network or controller measurements")
    check(not (timing and serial), "Ambiguous controller metadata")
    if timing and (full or info or "controller" in timing or "cpus" in timing):
        check(timing.get("controller") == "parallel", "Missing parallel controller metadata")
        hardware.validate_placement(timing)
    if serial:
        check(
            serial["controller"] == "serial"
            and serial["processes"] == 1
            and serial["sizes"] == list(scale.SIZES)
            and serial["warmup_epochs"] == 1
            and serial["clock"] == "perf_counter_ns",
            "Invalid serial controller metadata",
        )
    if info:
        meta = timing or serial
        if "requested_controller" in info:
            expected = meta["controller"] if meta else None
            check(
                info["requested_controller"] == expected, "Incomplete or unexpected controller run"
            )
        if meta:
            check(
                meta["settings"] == info["settings"]
                and meta["seeds"] == info["seeds"]
                and meta["epochs"] == info["settings"]["controller_epochs"],
                "Network and controller experiments differ",
            )
        if "machine" in info:
            hardware.validate_placement(info["machine"])
            check(info["workers"] == hardware.CORES, "Unexpected network worker count")
            if timing:
                check(
                    all(timing[k] == v for k, v in info["machine"].items()),
                    "Different server allocations",
                )
        check(not (folder / "checkpoint.jsonl").exists(), "Incomplete network checkpoint")
    if full:
        check(info and timing, "Full evaluation requires network and controller outputs")
        check_design(info, timing)
    result = {}
    if info:
        result["network_trials"] = check_records(folder, regenerate=True)
        result["backend"] = info["backend"]
        if info["backend"] == "netsquid":
            rows = list(read_results(folder / "runs.csv"))
            for counter in ("dm_generated", "dm_bell_measurements", "dm_bilateral_trials"):
                result[counter] = sum(row[counter] for row in rows)
                if full:
                    check(result[counter] > 0, f"No recorded operations for {counter}")
    if actions:
        check(timing, "Action replay requires a parallel controller run")
    if timing:
        result.update(parallel.check_output(folder, write=False, replay=actions))
        result["action_digests_verified"] = actions
        result["placement_recorded"] = "cpu_topology" in timing
    elif serial:
        trials, _ = check_serial(folder, serial["seeds"], serial["epochs"])
        result["serial_controller_trials"] = trials
    elif info and (folder / "scale_runs.csv").is_file():
        check("requested_controller" not in info, "Missing controller metadata")
        trials, _ = check_serial(folder, info["seeds"], info["settings"]["controller_epochs"])
        result["serial_controller_trials"] = trials
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Require the default 30-seed NetSquid and 16-core design",
    )
    parser.add_argument(
        "--actions",
        action="store_true",
        help="Replay all controller decisions serially and compare action digests",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.folder, args.full, args.actions), indent=2))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
