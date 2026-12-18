"""Paired experiments. A point is executed once even if multiple panels share it."""
import csv
import hashlib
import json
import math
import multiprocessing as mp
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
import time
from .model import network, TOPOLOGIES, POLICIES, ROOT, jain
from .simulation import Simulation

SUITES = (
    "overall",
    "load",
    "fidelity",
    "reliability",
    "ablation",
    "fairness",
    "coherence",
    "error",
    "failures",
    "topologies",
)
BASE = ("SP-Rate", "FA-Routing", "MP-Routing", "ETP")


def design():
    points = []

    def add(panel, level, policies, **kw):
        for policy in policies:
            params = {
                k: v
                for k, v in kw.items()
                if k not in {"topology", "error"} or v not in ("geo50", 0)
            }
            if params.get("t2_ms") == 100:
                params.pop("t2_ms")
            key = policy + "".join(f"_{k}-{v}" for k, v in sorted(params.items()))
            points.append(dict(panel=panel, level=level, policy=policy, key=key, params=params))

    add("overall", "mixed", POLICIES[:5])
    for x in (0.4, 0.6, 0.8, 1.0, 1.2):
        add("load", x, BASE, load=x)
    for x in (0.8, 0.85, 0.90, 0.93, 0.95):
        add("fidelity", x, BASE, fmin=x)
    for x in (0.90, 0.95, 0.99, 0.999):
        add("reliability", x, ("MP-Routing", "ETP"), reliability=x)
    add("ablation", "mixed", ("ETP", "ETP-NoFair", *POLICIES[5:]))
    for x in ("mixed", "A", "B", "C"):
        add("fairness", x, ("SP-Rate", "MP-Routing", "ETP-NoFair", "ETP"), tenant=x)
    for x in (25, 50, 100, 250, 1000):
        add("coherence", x, BASE, t2_ms=x)
    for x in (0, 0.1, 0.2, 0.4, 0.6):
        add("error", x, ("ETP",), error=x)
    for x in ("link", "memory"):
        add("failures", x, ("FA-Routing", "MP-Routing", "ETP"), fault=x)
    for x in TOPOLOGIES:
        add("topologies", x, BASE, topology=x)
    return points


def run_job(job):
    from .hardware import check_worker_cpu

    check_worker_cpu()
    point, c, seed, backend = job
    settings = dict(c, **point["params"])
    sim = Simulation(settings, point["policy"], seed, backend=backend)
    row = sim.run()
    check_worker_cpu()
    return dict(point=point["key"], **row)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows")
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def estimate(values):
    data = [v for v in values if v is not None and v != ""]
    n = len(data)
    if n == 0:
        return n, None, None
    avg = mean(data)
    if n == 1:
        return n, avg, None
    # Two-sided Student critical values, 95% confidence.
    t = (
        0,
        12.706,
        4.303,
        3.182,
        2.776,
        2.571,
        2.447,
        2.365,
        2.306,
        2.262,
        2.228,
        2.201,
        2.179,
        2.160,
        2.145,
        2.131,
        2.120,
        2.110,
        2.101,
        2.093,
        2.086,
        2.080,
        2.074,
        2.069,
        2.064,
        2.060,
        2.056,
        2.052,
        2.048,
        2.045,
        2.042,
    )
    critical = t[n - 1] if n <= 31 else 1.959964 + 2.372 / (n - 1) + 2.82 / (n - 1) ** 2
    return n, avg, critical * stdev(data) / math.sqrt(n)


METRICS = "goodput raw_rate miss miss_admitted success conditional_success admission cost jain attempts_per_needed purif_cost late_purif expired during recovery_ms affected_fail tenant_A tenant_B tenant_C".split()


def aggregate(out, points, results):
    indexed = {}
    for r in results:
        indexed.setdefault(r["point"], {})[r["seed"]] = r
    sums = []
    fair = []
    paired = []
    for point in points:
        panel, level, policy, key = [point[k] for k in ("panel", "level", "policy", "key")]
        runs = indexed[key]
        metrics = METRICS[:]
        if panel == "fairness" and level == "mixed":
            metrics += ["norm_A", "norm_B", "norm_C", "norm_jain"]
            for seed, r in runs.items():
                vals = []
                for t in "ABC":
                    isolated = indexed[policy + "_tenant-" + t][seed]["goodput"]
                    vals.append(r["tenant_" + t] / isolated if isolated > 0 else None)
                vals.append(jain(vals) if None not in vals else None)
                f = dict(zip(metrics[-4:], vals))
                r.update(f)
                fair.append(dict(policy=policy, seed=seed, **f))
        for metric in metrics:
            n, avg, ci = estimate([r[metric] for r in runs.values()])
            if (
                not n
                and metric in ("during", "recovery_ms", "affected_fail")
                and panel != "failures"
            ):
                continue
            sums.append(
                dict(
                    panel=panel,
                    level=level,
                    policy=policy,
                    metric=metric,
                    n=n,
                    mean=avg,
                    half_ci95=ci,
                )
            )
        other = next(
            (
                p
                for p in points
                if p["panel"] == panel and p["level"] == level and p["policy"] == "ETP"
            ),
            None,
        )
        if not other or policy == "ETP":
            continue
        full = indexed[other["key"]]
        if not all(full[i]["trace_id"] == r["trace_id"] for i, r in runs.items()):
            raise ValueError("Unpaired workload")
        paired_metrics = ["goodput", "miss", "success", "admission"]
        if panel == "failures":
            paired_metrics.extend(("during", "recovery_ms", "affected_fail"))
        if panel == "reliability":
            paired_metrics.append("conditional_success")
        for metric in paired_metrics:
            n, avg, ci = estimate(
                [
                    full[i][metric] - r[metric]
                    for i, r in runs.items()
                    if None not in (full[i][metric], r[metric])
                ]
            )
            paired.append(
                dict(
                    panel=panel,
                    level=level,
                    baseline=policy,
                    metric=metric,
                    n=n,
                    etp_minus_baseline=avg,
                    half_ci95=ci,
                )
            )
    write_csv(out / "summary.csv", sums)
    if paired:
        write_csv(out / "paired.csv", paired)
    if fair:
        write_csv(out / "tenants.csv", fair)
    return sums


def resume_rows(path, jobs):
    keys = {(p["key"], s) for p, _, s, _ in jobs}
    rows = []
    with path.open("rb+") as fp:
        while True:
            offset = fp.tell()
            line = fp.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                fp.truncate(offset)
                break
            row = json.loads(line)
            key = row["point"], row["seed"]
            if key not in keys:
                raise ValueError(f"Duplicate or unexpected checkpoint record {key}")
            keys.remove(key)
            rows.append(row)
    return rows, [job for job in jobs if (job[0]["key"], job[2]) in keys]


def run(
    out,
    c,
    panels,
    seeds,
    workers,
    backend,
    machine=None,
    resume=False,
    physics=None,
    requested_controller=None,
):
    from .validate import check_rows, check_records, index

    start = time.monotonic()
    if not seeds or workers < 1:
        raise ValueError("At least one seed and worker required")
    if not panels or not set(panels) <= set(SUITES):
        raise ValueError("Choose one or more network panels")
    if len(set(seeds)) != len(seeds) or not all(type(s) is int for s in seeds):
        raise ValueError("Expected distinct integer seeds")
    if requested_controller not in (None, "serial", "parallel"):
        raise ValueError("Unknown timing mode")
    if machine:
        from .parallel import verify_host

        if workers != len(machine["cpus"]):
            raise ValueError("Worker placement mismatch")

        verify_host(machine)
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    points = [p for p in design() if p["panel"] in panels]
    unique = {p["key"]: p for p in points}
    jobs = [(pt, c, seed, backend) for pt in unique.values() for seed in seeds]
    code_hash = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "etp").glob("*.py"))
    }
    meta = dict(
        settings=c,
        seeds=seeds,
        backend=backend,
        workers=workers,
        points=points,
        runs=len(jobs),
        python=platform.python_version(),
        platform=platform.system(),
        source_sha256=code_hash,
        requested_controller=requested_controller,
    )
    if machine:
        meta["machine"] = machine
    if physics:
        meta["physics"] = physics
    metadata = out / "design.json"
    checkpoint = out / "checkpoint.jsonl"
    rows = []
    if resume:
        if json.loads(metadata.read_text(encoding="utf8")) != meta:
            raise ValueError("Resume requires the same source, plan, environment and backend")
        if not checkpoint.exists() and (out / "runs.csv").exists():
            print("Reusing", check_records(out, True), "validated network runs.", flush=True)
            return
        if checkpoint.exists():
            rows, jobs = resume_rows(checkpoint, jobs)
            check_rows(meta, index(rows), regenerate=True, partial=True)
    else:
        metadata.write_text(json.dumps(meta, indent=2), encoding="utf8")
    graphs = {
        name: network(dict(c, topology=name)).edges
        for name in sorted(
            {p["params"].get("topology", c.get("topology", "geo50")) for p in points}
        )
    }
    (out / "graphs.json").write_text(json.dumps(graphs), encoding="utf8")
    print(f"{len(jobs)} simulations, {workers} worker(s), {backend} backend", flush=True)
    if workers == 1 or not jobs:
        iterator = map(run_job, jobs)
        pool = None
    else:
        options = {}
        if machine or backend != "local":
            ctx = mp.get_context("spawn")
            options["mp_context"] = ctx
            if machine:
                from .hardware import init_worker

                options.update(
                    initializer=init_worker, initargs=(machine["cpus"], ctx.Value("i", 0))
                )
        pool = ProcessPoolExecutor(max_workers=workers, **options)
        futures = [pool.submit(run_job, j) for j in jobs]
        iterator = (f.result() for f in as_completed(futures))
    try:
        with checkpoint.open("a", encoding="utf8") as fp:
            for n, row in enumerate(iterator, len(rows) + 1):
                rows.append(row)
                fp.write(json.dumps(row, allow_nan=False) + "\n")
                fp.flush()
                if n % 25 == 0 or n == meta["runs"]:
                    print(
                        f"Finished {n}/{meta['runs']} in {time.monotonic()-start:.1f} s", flush=True
                    )
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    rows.sort(key=lambda r: (r["point"], r["seed"]))
    write_csv(out / "runs.csv", rows)
    summary = aggregate(out, points, rows)
    if machine:
        verify_host(machine)
    check_records(out, True)
    checkpoint.unlink()
    return summary
