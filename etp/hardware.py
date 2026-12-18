"""Linux CPU placement for a fixed-size controller and simulation pool."""
import math
import os
from pathlib import Path
import platform
import sys

CORES = 16


def topology(allowed, root=Path("/sys/devices/system/cpu")):
    rows = []
    for cpu in sorted(allowed):
        folder = root / f"cpu{cpu}" / "topology"
        package, core = (
            int((folder / name).read_text()) for name in ("physical_package_id", "core_id")
        )
        if package < 0 or core < 0:
            raise RuntimeError("Unspecified CPU topology")
        rows.append(dict(cpu=cpu, package=package, core=core))
    return rows


def representatives(rows):
    selected = {}
    for row in rows:
        selected.setdefault((row["package"], row["core"]), row["cpu"])
    return list(selected.values())


def physical(allowed, root=Path("/sys/devices/system/cpu")):
    return representatives(topology(allowed, root))


def quota_at(folder):
    values = []
    unified = folder / "cpu.max"
    legacy = folder / "cpu.cfs_quota_us"
    if unified.is_file():
        quota, period = unified.read_text().split()
        if quota != "max":
            values.append(int(quota) / int(period))
    if legacy.is_file():
        quota = int(legacy.read_text())
        if quota > 0:
            values.append(quota / int((folder / "cpu.cfs_period_us").read_text()))
    return values


def quota():
    limits = []
    groups = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, location = line.split(":", 2)
        if not controllers or "cpu" in controllers.split(","):
            groups["cgroup" if controllers else "cgroup2"] = Path(location)
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        fs, _, options = after.split()[:3]
        if fs not in groups or (fs == "cgroup" and "cpu" not in options.split(",")):
            continue
        root, mount = (Path(x.replace(r"\040", " ")) for x in before.split()[3:5])
        group = groups[fs]
        relative = group.relative_to(root) if group.is_relative_to(root) else group.relative_to("/")
        current = mount
        limits.extend(quota_at(current))
        for component in relative.parts:
            if component == "..":
                break
            current = current / component
            limits.extend(quota_at(current))
    return min(limits, default=None)


def select_cores(allowed, distinct, ceiling, requested=None):
    if ceiling is not None and ceiling < CORES:
        raise RuntimeError(f"CPU quota permits {ceiling:g} CPUs, need {CORES}")
    if len(distinct) < CORES:
        raise RuntimeError(f"Only {len(distinct)} visible physical cores, need {CORES}")
    cpus = list(distinct[:CORES] if requested is None else requested)
    if len(cpus) != CORES or len(set(cpus)) != CORES or not set(cpus) <= set(allowed):
        raise RuntimeError("Specify 16 distinct CPU IDs in the allowed CPU set")
    return cpus


def validate_placement(machine):
    """Check a saved server allocation without inspecting the current machine."""
    required = {"cpus", "allowed", "platform", "processes", "distinct_cores", "cpu_quota"}
    if not isinstance(machine, dict) or not required <= machine.keys():
        raise ValueError("Incomplete server allocation")
    cpus, allowed = machine["cpus"], machine["allowed"]
    if machine["platform"] != "Linux" or machine["processes"] != CORES:
        raise ValueError("Expected a 16-process Linux allocation")
    if (
        not all(type(x) is int and x >= 0 for x in [*cpus, *allowed])
        or len(allowed) != len(set(allowed))
        or len(cpus) != CORES
        or len(set(cpus)) != CORES
        or not set(cpus) <= set(allowed)
        or type(machine["distinct_cores"]) is not int
        or not CORES <= machine["distinct_cores"] <= len(allowed)
    ):
        raise ValueError("Invalid recorded CPU allocation")
    limit = machine["cpu_quota"]
    if limit is not None and (not math.isfinite(limit) or limit < CORES):
        raise ValueError("Insufficient recorded CPU quota")
    if "cpu_topology" in machine:
        rows = machine["cpu_topology"]
        if (
            [r["cpu"] for r in rows] != allowed
            or any(
                type(v) is not int or v < 0
                for r in rows
                for v in (r["cpu"], r["package"], r["core"])
            )
            or len(representatives(rows)) != machine["distinct_cores"]
            or len(representatives(r for r in rows if r["cpu"] in cpus)) != CORES
        ):
            raise ValueError("Inconsistent physical core allocation")


def host(requested=None):
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError(
            "The 16-core benchmark requires Linux CPU affinity. "
            "Use python -m etp.parallel --functional for a portability check."
        )
    try:
        allowed = sorted(os.sched_getaffinity(0))
        rows = topology(allowed)
        distinct = representatives(rows)
        ceiling = quota()
        cpus = select_cores(allowed, distinct, ceiling, requested)
        if len(representatives(r for r in rows if r["cpu"] in cpus)) != CORES:
            raise RuntimeError("Selected CPUs include sibling hardware threads")
        model = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            platform.machine(),
        )
    except (ValueError, OSError) as exc:
        raise RuntimeError(f"Cannot inspect Linux CPU topology or quota ({exc})") from exc
    return dict(
        platform=platform.system(),
        kernel=platform.release(),
        model=model,
        python=platform.python_version(),
        allowed=allowed,
        distinct_cores=len(distinct),
        cpu_topology=rows,
        cpu_quota=ceiling,
        cpus=cpus,
        processes=CORES,
    )


def pin(cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"Affinity failed for CPU {cpu}")


_worker_cpu = None


def check_worker_cpu():
    if _worker_cpu is not None and os.sched_getaffinity(0) != {_worker_cpu}:
        raise RuntimeError(f"Simulation worker lost affinity to CPU {_worker_cpu}")


def init_worker(cpus, counter):
    global _worker_cpu
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    pin(cpus[rank])
    _worker_cpu = cpus[rank]


def _probe_worker(cpu, backend, sender):
    try:
        pin(cpu)
        if backend == "netsquid":
            from .quantum import preflight

            result = preflight()
        else:
            from .model import Request, config
            from .simulation import Simulation

            settings = dict(
                config(),
                topology="chain9",
                warmup_ms=0,
                duration_ms=20,
                calibration_samples=16,
                link_p=1,
                swap_p=1,
                f_sd=0,
            )
            reqs = [Request(0, 2, 0, 1, 0.60, 18000, 0.90)]
            result = Simulation(settings, "SP-Rate", 11001, backend, reqs).run()
            if result["qualified"] != 1:
                raise RuntimeError("Expected one two-hop delivery")
        sender.send((True, result))
    except Exception as exc:
        sender.send((False, f"{type(exc).__name__} {exc}"))
    finally:
        sender.close()


def probe_pool(cpus, backend, expected=None):
    """Run one seeded transport probe in each independent worker interpreter."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    active = []
    try:
        for cpu in cpus:
            rx, tx = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_probe_worker, args=(cpu, backend, tx))
            proc.start()
            tx.close()
            active.append((proc, rx, cpu))
        for proc, rx, cpu in active:
            if not rx.poll(180):
                raise RuntimeError(f"Preflight timed out on CPU {cpu}")
            try:
                ok, row = rx.recv()
            except EOFError as exc:
                raise RuntimeError(f"Worker on CPU {cpu} exited during preflight") from exc
            if not ok:
                raise RuntimeError(f"Preflight failed on CPU {cpu} ({row})")
            if expected is None:
                expected = row
            if expected != row:
                raise RuntimeError(f"Seeded transport result changed on CPU {cpu}")
        return dict(backend=backend, checked_workers=len(active), seeded_replay=True)
    finally:
        for proc, rx, _ in active:
            rx.close()
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def single_thread_libraries():
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
