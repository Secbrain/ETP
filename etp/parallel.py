"""Parallel scoring within a single epoch, followed by one ordered commit."""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from . import scale
from .campaign import estimate, write_csv
from .hardware import CORES, host, pin, single_thread_libraries, validate_placement
from .model import config

CAPACITY = max(scale.SIZES) * 10
METRICS = ("decisions_s", "flow_decisions_s", "p99_ms", "telemetry_MB_s")


def partition(state, i, workers):
    n = len(state)
    return state[n * i // workers : n * (i + 1) // workers]


def evaluate(shard, now, c, buffers):
    debt, priorities, codes, values, counts = buffers
    start = shard[0][0]
    offers = scale.rank(shard, values, now, c, debt)
    if len(offers) > 2 * len(shard):
        raise RuntimeError("Unexpected action count")
    for k, (negative, code) in enumerate(offers, 2 * start):
        priorities[k] = negative
        codes[k] = code
    counts[start] = len(offers)


def worker(pipe, i, cpus, c, buffers):
    try:
        pin(cpus[i])
        pipe.send(("ready", os.getpid()))
        while True:
            message = pipe.recv()
            if message is None:
                break
            if isinstance(message, tuple):
                n, seed = message
                shard = partition(scale.jobs(n, seed, c), i, len(cpus))
            else:
                evaluate(shard, message, c, buffers)
            pipe.send(("ok", message))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Team:
    def __init__(self, cpus, c):
        if not 1 <= len(cpus) <= min(scale.SIZES) * 10:
            raise ValueError("Each controller worker requires at least one flow")
        self.cpus = cpus
        self.c = c
        self.ctx = mp.get_context("spawn")
        self.debt = self.ctx.RawArray("d", CAPACITY)
        self.buffers = (
            self.debt,
            self.ctx.RawArray("d", CAPACITY * 2),
            self.ctx.RawArray("I", CAPACITY * 2),
            self.ctx.RawArray("d", CAPACITY * scale.STRIDE),
            self.ctx.RawArray("I", CAPACITY),
        )
        self.workers = []
        self.pipes = []
        self.original = None

    def receive(self, conn, status):
        if not conn.poll(120):
            raise TimeoutError("Controller worker timed out")
        kind, value = conn.recv()
        if kind != status:
            raise RuntimeError(f"Controller worker failed ({value})")
        return value

    def __enter__(self):
        try:
            if self.cpus[0] is not None:
                self.original = os.sched_getaffinity(0)
            for i in range(1, len(self.cpus)):
                master, child = self.ctx.Pipe()
                process = self.ctx.Process(
                    target=worker, args=(child, i, self.cpus, self.c, self.buffers)
                )
                process.start()
                child.close()
                self.pipes.append(master)
                self.workers.append(process)
            pin(self.cpus[0])
            self.pids = [os.getpid()] + [self.receive(p, "ready") for p in self.pipes]
            if len(set(self.pids)) != len(self.cpus):
                raise RuntimeError("Missing controller workers")
            self.check_affinity()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        for p in self.pipes:
            try:
                p.send(None)
            except (EOFError, OSError):
                pass
            p.close()
        for proc in self.workers:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        if self.original is not None:
            os.sched_setaffinity(0, self.original)

    def check_affinity(self):
        for pid, cpu in zip(self.pids, self.cpus):
            if cpu is not None and os.sched_getaffinity(pid) != {cpu}:
                raise RuntimeError(f"Controller process {pid} lost affinity to CPU {cpu}")

    def wait(self, message):
        for pipe in self.pipes:
            if self.receive(pipe, "ok") != message:
                raise RuntimeError("Worker epoch mismatch")

    def reset(self, n, seed):
        if n not in scale.SIZES:
            raise ValueError(n)
        for pipe in self.pipes:
            pipe.send((n, seed))
        self.state = scale.stream(n, seed, self.c, self.buffers[3])
        self.reference = scale.stream(n, seed, self.c)
        self.n = n
        self.shard = partition(self.state.flows, 0, len(self.cpus))
        self.debt[: len(self.state)] = [0.0] * len(self.state)
        self.wait((n, seed))

    def dispatch(self, epoch):
        now = epoch * self.state.period
        self.state.prepare(now, self.c, self.debt)
        for pipe in self.pipes:
            pipe.send(now)
        evaluate(self.shard, now, self.c, self.buffers)
        self.wait(now)
        self.ordered = self.read_buffer()
        return scale.commit(self.ordered, self.state, self.n, now, self.c)

    def read_buffer(self):
        _, priorities, codes, _, counts = self.buffers
        ordered = []
        for j in range(len(self.cpus)):
            start = len(self.state) * j // len(self.cpus)
            stop = len(self.state) * (j + 1) // len(self.cpus)
            if counts[start] > 2 * (stop - start):
                raise RuntimeError("Invalid action count in worker shard")
            first, last = 2 * start, 2 * start + counts[start]
            ordered.extend(zip(priorities[first:last], codes[first:last]))
        ordered.sort()
        return ordered


def check_epoch(team, epoch, reference_debt, result):
    reference = team.reference
    now = epoch * reference.period
    reference.prepare(now, team.c, reference_debt)
    offers = scale.rank(reference.flows, reference.data, now, team.c, reference_debt)
    if team.ordered != offers or team.read_buffer() != offers:
        raise RuntimeError(f"Parallel candidate mismatch at {team.n} nodes, epoch {epoch}")
    expected = scale.commit(offers, reference, team.n, now, team.c)
    if result != expected or team.debt[: len(team.state)] != reference_debt:
        raise RuntimeError(f"Parallel action or debt mismatch at {team.n} nodes, epoch {epoch}")
    reference.feedback(now, team.c)
    team.state.feedback(now, team.c)
    if (
        team.state.memory != reference.memory
        or team.state.recent != reference.recent
        or team.state.data[: len(reference.data)] != reference.data
    ):
        raise RuntimeError(f"Controller feedback mismatch at {team.n} nodes, epoch {epoch}")


def functional(cpus, c, sizes=scale.SIZES, epochs=3, seeds=1):
    if not sizes or epochs < 1 or seeds < 1:
        raise ValueError("Positive size, epoch and seed counts required")
    with Team(cpus, c) as team:
        for n in sizes:
            for seed in range(c["base_seed"], c["base_seed"] + seeds):
                team.reset(n, seed)
                debt = [0.0] * len(team.state)
                for epoch in range(epochs):
                    check_epoch(team, epoch, debt, team.dispatch(epoch))
        team.check_affinity()
        return dict(
            processes=len(team.pids),
            nodes=list(sizes),
            seeds=seeds,
            checked_epochs=len(sizes) * epochs * seeds,
            candidates_equal=True,
            action_bytes_equal=True,
            debts_equal=True,
            timing=False,
        )


def benchmark(team, n, seed, epochs):
    if epochs < 1:
        raise ValueError("Positive epoch count required")
    team.reset(n, seed)
    initial = [0.0] * len(team.state)
    check_epoch(team, 0, initial, team.dispatch(0))
    team.check_affinity()
    samples = []
    digest = hashlib.sha256()
    actions = volume = 0
    for epoch in range(epochs):
        start = time.perf_counter_ns()
        count, wire = team.dispatch(epoch + 1)
        ns = time.perf_counter_ns() - start
        samples.append(
            dict(
                nodes=n, seed=seed, epoch=epoch, elapsed_ns=ns, actions=count, wire_bytes=len(wire)
            )
        )
        actions += count
        volume += len(wire)
        digest.update(wire)
        team.state.feedback((epoch + 1) * team.state.period, team.c)
    team.check_affinity()
    times = sorted(row["elapsed_ns"] for row in samples)
    elapsed = sum(times) / 1e9
    return (
        dict(
            nodes=n,
            flows=10 * n,
            seed=seed,
            epochs=epochs,
            actions=actions,
            wire_bytes=volume,
            seconds=elapsed,
            decisions_s=actions / elapsed,
            flow_decisions_s=10 * n * epochs / elapsed,
            p99_ms=times[math.ceil(0.99 * epochs) - 1] / 1e6,
            telemetry_MB_s=volume / 1e6 / elapsed,
            action_sha256=digest.hexdigest(),
        ),
        samples,
    )


def check_matrix(sizes, seeds, epochs):
    if (
        type(epochs) is not int
        or epochs < 1
        or not seeds
        or not sizes
        or any(type(s) is not int for s in seeds)
        or any(type(n) is not int or n not in scale.SIZES for n in sizes)
        or len(set(seeds)) != len(seeds)
        or len(set(sizes)) != len(sizes)
    ):
        raise ValueError("Invalid controller sizes, seeds or epoch count")


def verify_host(machine):
    validate_placement(machine)
    if host(machine["cpus"]) != machine:
        raise RuntimeError("Server allocation changed since preflight")


def run(out, seeds, epochs, c, machine, existing=False):
    check_matrix(scale.SIZES, seeds, epochs)
    verify_host(machine)
    out.mkdir(parents=True, exist_ok=existing)
    records, summary = [], []
    meta = dict(
        machine,
        seeds=seeds,
        epochs=epochs,
        sizes=scale.SIZES,
        settings=c,
        controller="parallel",
        warmup_epochs=1,
        clock="perf_counter_ns",
        workload=scale.WORKLOAD,
        timed=scale.TIMED + ", shared memory and IPC",
    )
    with Team(machine["cpus"], c) as team, (out / "scale_epochs.csv").open(
        "w", encoding="utf8", newline=""
    ) as fp:
        (out / "scale_host.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        writer = None
        for n in scale.SIZES:
            group = []
            for seed in seeds:
                row, samples = benchmark(team, n, seed, epochs)
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(samples[0]), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(samples)
                fp.flush()
                group.append(row)
            print(n, "nodes,", len(group), "parallel trials", flush=True)
            records.extend(group)
            for metric in METRICS:
                count, avg, half = estimate([r[metric] for r in group])
                summary.append(dict(nodes=n, metric=metric, n=count, mean=avg, half_ci95=half))
    verify_host(machine)
    write_csv(out / "scale_runs.csv", records)
    write_csv(out / "scale_summary.csv", summary)
    check_output(out)


def audit_actions(meta, n, seed, group, expected_hash):
    c = meta["settings"]
    state = scale.stream(n, seed, c)
    debt = [0.0] * len(state)
    scale.dispatch(state, n, 0, c, debt)
    digest = hashlib.sha256()
    for epoch, (_, actions, length) in enumerate(group):
        count, payload = scale.decide(state, n, epoch + 1, c, debt)
        state.feedback((epoch + 1) * state.period, c)
        if count != actions or len(payload) != length:
            raise ValueError(f"Controller replay mismatch at {n} nodes, seed {seed}, epoch {epoch}")
        digest.update(payload)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Controller digest mismatch at {n} nodes, seed {seed}")


def check_output(out, *, write=True, replay=False):
    """Reconstruct every rate and interval from the raw epoch table."""
    from .validate import check, equal

    meta = json.loads((out / "scale_host.json").read_text(encoding="utf8"))

    check_matrix(meta["sizes"], meta["seeds"], meta["epochs"])
    if "controller" in meta or "cpus" in meta:
        check(meta.get("controller") == "parallel", "Unexpected controller")
        validate_placement(meta)
        check(
            meta["warmup_epochs"] == 1 and meta["clock"] == "perf_counter_ns",
            "Unexpected controller timing method",
        )

    def read(name):
        with (out / name).open(encoding="utf8", newline="") as fp:
            reader = csv.DictReader(fp)
            fields = reader.fieldnames
            check(fields and len(set(fields)) == len(fields), f"Invalid columns in {name}")
            rows = list(reader)
            check(all(None not in r and None not in r.values() for r in rows), f"Bad row in {name}")
            return rows

    slots = meta["settings"]["slots"]
    check(type(slots) is int and slots > 0, "Invalid controller memory capacity")
    samples = {}
    for row in read("scale_epochs.csv"):
        key = int(row["nodes"]), int(row["seed"])
        group = samples.setdefault(key, [])
        check(int(row["epoch"]) == len(group), "Unexpected epoch order")
        duration, actions, volume = (int(row[k]) for k in ("elapsed_ns", "actions", "wire_bytes"))
        check(
            duration > 0
            and 0 < actions <= min(3 * key[0], key[0] * slots // 2)
            and volume == actions * scale.TELEMETRY.size,
            "Invalid controller observation",
        )
        group.append((duration, actions, volume))
    expected = {(n, s) for n in meta["sizes"] for s in meta["seeds"]}
    check(set(samples) == expected, "Incomplete controller matrix")
    means = {}
    for row in read("scale_runs.csv"):
        key = n, seed = int(row["nodes"]), int(row["seed"])
        check(key in expected, "Duplicate controller run")
        expected.remove(key)
        group = samples[key]
        count = len(group)
        check(count == meta["epochs"] == int(row["epochs"]), "Incomplete epoch sequence")
        check(int(row["flows"]) == 10 * n, "Incorrect flow population")
        digest = row["action_sha256"]
        check(
            len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
            f"Invalid action digest at {key}",
        )
        if replay:
            audit_actions(meta, n, seed, group, digest)
        times, installed, payload = zip(*group)
        sec = sum(times) / 1e9
        derived = dict(
            seconds=sec,
            actions=sum(installed),
            wire_bytes=sum(payload),
            decisions_s=sum(installed) / sec,
            flow_decisions_s=10 * n * count / sec,
            telemetry_MB_s=sum(payload) / 1e6 / sec,
            p99_ms=sorted(times)[math.ceil(0.99 * count) - 1] / 1e6,
        )
        for name, value in derived.items():
            observed = int(row[name]) if name in ("actions", "wire_bytes") else float(row[name])
            check(equal(value, observed), f"Incorrect {name} at {key}")
        for metric in METRICS:
            means.setdefault((n, metric), []).append(derived[metric])
    check(not expected, "Missing controller runs")
    for row in read("scale_summary.csv"):
        key = int(row["nodes"]), row["metric"]
        check(key in means, "Duplicate or unknown controller summary")
        k, m, h = estimate(means.pop(key))
        check(
            k == int(row["n"])
            and equal(m, float(row["mean"]))
            and equal(h, float(row["half_ci95"]) if row["half_ci95"] else None),
            "Controller summary mismatch",
        )
    check(not means, "Missing summary entries")
    result = dict(
        checked_runs=len(samples),
        checked_epochs=sum(map(len, samples.values())),
        checked_summaries=len(meta["sizes"]) * len(METRICS),
    )
    if write:
        (out / "scale_validation.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--functional", action="store_true", help="Check 16 processes without timing or affinity"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--cpus", type=int, nargs=CORES)
    p.add_argument("--seeds", type=int, help="Trial count per size (functional default: 1)")
    p.add_argument("--epochs", type=int)
    args = p.parse_args()
    single_thread_libraries()
    c = config()
    if args.seeds is not None and args.seeds < 1:
        p.error("Choose a positive seed count")
    if args.epochs is not None and args.epochs < 1:
        p.error("Choose a positive epoch count")
    if args.functional:
        if args.out or args.cpus:
            p.error("Functional checks do not write measurements or set affinity")
        result = functional([None] * CORES, c, epochs=args.epochs or 3, seeds=args.seeds or 1)
        print(json.dumps(result, indent=2))
        return
    if not args.out:
        p.error("--out is required for a benchmark")
    try:
        machine = host(args.cpus)
    except RuntimeError as exc:
        p.error(str(exc))
    c.update(
        seeds=args.seeds or c["seeds"], controller_epochs=args.epochs or c["controller_epochs"]
    )
    run(
        args.out,
        list(range(c["base_seed"], c["base_seed"] + c["seeds"])),
        c["controller_epochs"],
        c,
        machine,
    )


if __name__ == "__main__":
    main()
