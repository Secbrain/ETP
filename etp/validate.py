"""Release integrity, request accounting and per-seed replay checks."""
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
from .campaign import aggregate, design
from .model import ROOT, network, trace_id, workload


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def verify():
    names = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        p = (ROOT / name).resolve()
        check(ROOT in p.parents and name not in names, "Unsafe manifest entry")
        check(p.is_file() and sha == digest(p), f"Missing or changed file {name}")
        names.add(name)
    check(
        {
            "run.py",
            "server.py",
            "etp/check.py",
            "README.md",
            "paper/manuscript.pdf",
            "etp/scale.py",
            "etp/quantum.py",
            "etp/parallel.py",
            "etp/simulation.py",
            "config.json",
            "etp/campaign.py",
            "etp/control.py",
            "etp/planning.py",
            "etp/transport.py",
            "tests/test_replay.py",
            "etp/validate.py",
            "etp/model.py",
            "etp/backend.py",
            "etp/tracecheck.py",
        }
        <= names,
        "Incomplete release",
    )
    print(f"Verified {len(names)} files.")


def read_results(path):
    fields = {"point", "policy", "trace_id", "resource"}
    with path.open(encoding="utf8", newline="") as src:
        reader = csv.DictReader(src)
        check(
            reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "Invalid or duplicate CSV columns",
        )
        for r in reader:
            check(None not in r and None not in r.values(), "Incorrect number of CSV fields")
            yield {
                k: None if v == "" else v if k in fields else json.loads(v) for k, v in r.items()
            }


def index(records):
    result = {}
    for r in records:
        key = (r["point"], r["seed"])
        check(key not in result, f"Duplicate run {key}")
        result[key] = r
    return result


def equal(x, y):
    if isinstance(x, (float, int)) and isinstance(y, (float, int)):
        return math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-12)
    return x == y


COUNTERS = """requests admitted completed rejected deadline fidelity confidence_lost cancelled
qualified raw link_trials elementary attempts swaps purifications purified late_purified
expired_input pooled expired_leases wasted useful_inputs lost_expired lost_outage lost_cancel
lost_swap_fail lost_purify_fail lost_retry lost_fidelity affected""".split()
DM_COUNTERS = """dm_peak_pairs dm_generated dm_memory_maps dm_bell_measurements
dm_recurrences_started dm_recurrences_cancelled dm_bilateral_trials dm_twirls""".split()


def check_graphs(folder, info):
    graphs = json.loads((folder / "graphs.json").read_text(encoding="utf8"))
    names = {
        p["params"].get("topology", info["settings"].get("topology", "geo50"))
        for p in info["points"]
    }
    check(set(graphs) == names, "Incomplete graph archive")
    for name in names:
        graph = network(dict(info["settings"], topology=name))
        check(graphs[name] == [list(e) for e in graph.edges], f"Incorrect graph {name}")


def check_rows(info, runs, regenerate=False, partial=False):
    from .campaign import METRICS
    from .model import jain

    c = info["settings"]
    panels = {p["panel"] for p in info["points"]}
    expected_points = [p for p in design() if p["panel"] in panels]
    check(expected_points and expected_points == info["points"], "Incomplete or incorrect panels")
    seeds = info["seeds"]
    check(
        seeds and all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds),
        "Invalid or repeated seeds",
    )
    check(info["backend"] in ("local", "netsquid", "netsquid-clock"), "Unknown backend")
    points = {p["key"]: p for p in info["points"]}
    expect = {(k, s) for k in points for s in seeds}
    check(
        len(expect) == info["runs"]
        and (runs.keys() <= expect if partial else runs.keys() == expect),
        "Run matrix mismatch",
    )
    counters = COUNTERS + (DM_COUNTERS if info["backend"] == "netsquid" else [])
    columns = set(
        counters + METRICS + ["point", "policy", "seed", "trace_id", "capacity", "resource"]
    )
    traces = {}
    secs = c["duration_ms"] / 1000
    start = c["warmup_ms"] * 1000
    end = start + c["duration_ms"] * 1000
    for (point, seed), r in runs.items():
        detail = points[point]
        settings = dict(c, **detail["params"])
        check(r.keys() == columns, f"Unexpected result fields at {point}")
        check(
            type(seed) is int and all(type(r[k]) is int and r[k] >= 0 for k in counters),
            f"Invalid counter at {point} seed {seed}",
        )
        check(
            all(
                r[k] is None or (type(r[k]) in (float, int) and math.isfinite(r[k]) and r[k] >= 0)
                for k in METRICS
            ),
            f"Invalid metric at {point} seed {seed}",
        )
        graph = network(settings)
        check(equal(r["capacity"], graph.capacity(settings)), "Network capacity mismatch")
        check(
            r["elementary"] <= r["link_trials"]
            and r["late_purified"] <= r["purified"]
            and r["qualified"] <= r["useful_inputs"],
            "Inconsistent physical counts",
        )
        tenant_rates = [r["tenant_" + t] for t in "ABC"]
        check(
            all(x is not None and equal(x * secs, round(x * secs)) for x in tenant_rates),
            "Fractional tenant count",
        )
        check(equal(r["jain"], jain(tenant_rates)), "Incorrect tenant fairness")
        fault = settings.get("fault")
        if fault:
            check(r["resource"] == str(graph.failure_target(fault)), "Invalid failure target")
            check(
                r["during"] is not None and (r["affected_fail"] is None) == (r["affected"] == 0),
                "Incomplete failure observations",
            )
            if r["affected"]:
                failed = r["affected_fail"] * r["affected"]
                check(
                    failed <= r["affected"] + 1e-9 and equal(failed, round(failed)),
                    "Invalid affected count",
                )
            if r["recovery_ms"] is not None:
                delay = r["recovery_ms"]
                check(
                    0 < delay <= (c["duration_ms"] * 1000 + 1) // 2 / 1000 - c["failure_ms"]
                    and delay % c["recovery_bin_ms"] == 0,
                    "Invalid recovery interval",
                )
        else:
            check(
                not r["affected"]
                and all(
                    r[k] is None for k in ("resource", "during", "recovery_ms", "affected_fail")
                ),
                "Unexpected failure observations",
            )
        if info["backend"] == "netsquid":
            from .quantum import check_counters

            check_counters(r)
        check(r["policy"] == detail["policy"], f"Incorrect policy for {point}")
        check(r["qualified"] <= r["raw"], "Invalid delivery count")
        check(r["requests"] == r["admitted"] + r["rejected"], "Bad admission count")
        check(
            r["admitted"]
            == sum(
                r[k] for k in ("deadline", "fidelity", "completed", "confidence_lost", "cancelled")
            ),
            "Unaccounted contract",
        )
        check(
            sum(v for k, v in r.items() if k.startswith("lost_")) == r["wasted"],
            "Waste total mismatch",
        )
        check(equal(r["goodput"], r["qualified"] / secs), "Goodput mismatch")
        check(equal(r["raw_rate"], r["raw"] / secs), "Rate mismatch")
        check(equal(sum(r["tenant_" + t] for t in "ABC"), r["goodput"]), "Tenant total mismatch")
        for key, num, den in (
            ("success", "completed", "requests"),
            ("conditional_success", "completed", "admitted"),
            ("miss", "deadline", "requests"),
            ("miss_admitted", "deadline", "admitted"),
            ("admission", "admitted", "requests"),
            ("late_purif", "late_purified", "purified"),
            ("expired", "expired_input", "pooled"),
            ("cost", "elementary", "qualified"),
            ("purif_cost", "purifications", "qualified"),
        ):
            check(equal(r[key], r[num] / r[den] if r[den] else None), f"Incorrect {key} at {point}")
        if regenerate:
            key = (
                seed,
                tuple(
                    sorted(
                        (k, v)
                        for k, v in detail["params"].items()
                        if k in ("fmin", "reliability", "tenant", "load", "topology")
                    )
                ),
            )
            if key not in traces:
                reqs = workload(settings, seed)
                traces[key] = trace_id(reqs), sum(start <= q.at < end for q in reqs)
            expected_id, n = traces[key]
            check(r["trace_id"] == expected_id, f"Workload changed at {point} seed {seed}")
            check(r["requests"] == n, f"Arrival cohort mismatch at {point} seed {seed}")


def check_records(folder, regenerate=False):
    info = json.loads((folder / "design.json").read_text(encoding="utf8"))
    check_graphs(folder, info)
    runs = index(read_results(folder / "runs.csv"))
    check_rows(info, runs, regenerate)
    with tempfile.TemporaryDirectory() as tmp:
        aggregate(Path(tmp), info["points"], list(runs.values()))
        for name in ("summary.csv", "paired.csv", "tenants.csv"):
            original, rebuilt = folder / name, Path(tmp) / name
            check(original.is_file() == rebuilt.is_file(), f"Missing or unexpected {name}")
            if not rebuilt.is_file() or digest(rebuilt) == digest(original):
                continue
            with original.open(encoding="utf8", newline="") as a, rebuilt.open(
                encoding="utf8", newline=""
            ) as b:
                saved, expected = csv.DictReader(a), csv.DictReader(b)
                check(saved.fieldnames == expected.fieldnames, f"Column mismatch in {name}")
                for row, expected_row in zip(saved, expected, strict=True):
                    check(None not in row, f"Unexpected field in {name}")
                    for key, value in row.items():
                        if value != expected_row[key]:
                            check(
                                value
                                and expected_row[key]
                                and key
                                not in {
                                    "panel",
                                    "level",
                                    "policy",
                                    "metric",
                                    "baseline",
                                    "n",
                                    "seed",
                                }
                                and equal(float(value), float(expected_row[key])),
                                f"Aggregation mismatch in {name}",
                            )
    return len(runs)


def check_serial(folder, seeds, epochs):
    """Verify recorded trial rates and their aggregates, including seed-level p99."""
    from .campaign import estimate
    from .scale import SIZES, TELEMETRY

    check(
        seeds
        and len(seeds) == len(set(seeds))
        and all(type(s) is int for s in seeds)
        and type(epochs) is int
        and epochs > 0,
        "Invalid serial design",
    )
    expected = {(n, s) for n in SIZES for s in seeds}
    grouped = {}
    elapsed = 0.0
    with (folder / "scale_runs.csv").open(encoding="utf8", newline="") as fp:
        for row in csv.DictReader(fp):
            n, s = int(row["nodes"]), int(row["seed"])
            check((n, s) in expected, f"Unexpected controller trial {(n, s)}")
            expected.remove((n, s))
            count = int(row["actions"])
            duration = float(row["seconds"])
            payload = int(row["wire_bytes"])
            p99 = float(row["p99_ms"])
            check(int(row["flows"]) == 10 * n and int(row["epochs"]) == epochs, "Incorrect scale")
            check(
                0 < count <= 3 * n * epochs and payload == TELEMETRY.size * count,
                "Incorrect telemetry",
            )
            check(
                0 < p99
                and duration > 0
                and math.isfinite(duration)
                and (p99 <= 1000 * duration or equal(p99, 1000 * duration)),
                "Invalid timing",
            )
            values = dict(
                decisions_s=count / duration,
                flow_decisions_s=10 * n * epochs / duration,
                telemetry_MB_s=payload / 1e6 / duration,
                p99_ms=p99,
            )
            for metric, value in values.items():
                check(equal(float(row[metric]), value), f"Incorrect controller metric {metric}")
                grouped.setdefault((n, metric), []).append(value)
            elapsed += duration
    check(not expected, "Incomplete serial controller trials")
    with (folder / "scale_summary.csv").open(encoding="utf8", newline="") as fp:
        for row in csv.DictReader(fp):
            key = (int(row["nodes"]), row["metric"])
            check(key in grouped, f"Unexpected scale summary {key}")
            n, avg, half = estimate(grouped.pop(key))
            observed = float(row["half_ci95"]) if row["half_ci95"] else None
            check(
                n == int(row["n"]) and equal(avg, float(row["mean"])) and equal(half, observed),
                f"Invalid controller summary {key}",
            )
    check(not grouped, "Missing controller summaries")
    return len(SIZES) * len(seeds), elapsed
