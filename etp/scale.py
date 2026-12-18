"""Replay ETP scheduling epochs on the five Figure 10 controller populations."""
import argparse
import hashlib
import json
import platform
import math
import random
from pathlib import Path
from statistics import mean
import struct
import time
from types import SimpleNamespace
from .control import Controller, score, debt_update, use_purification
from .model import config, edge, decay, swap, purify, Route, Request
from .campaign import write_csv, estimate

TELEMETRY = struct.Struct("<IIBBHHH")
SIZES = (25, 50, 100, 250, 500)
# Slot 0 or 1 distinguishes simultaneous generation actions on the same flow.
GEN, RETRY, SWAP, PURIFY = range(4)
WIDTH = 8
# Per flow, the shared state holds the input mask, attempted links, two
# fidelities, two birth times, deadline, pairs remaining and lease expiry.
STRIDE = 9
WORKLOAD = "active-lane-v2"
TIMED = (
    "feedback ingestion, debt, expiration, action scoring, ordering, reservations, serialization"
)


def jobs(n, seed, c):
    """Admitted direct or two-link routes on the degree-four circulant graph."""
    rng = random.Random(seed)
    links = {edge(u, (u + delta) % n) for u in range(n) for delta in (1, 3)}
    ctl = Controller(c, SimpleNamespace(edges=sorted(links), n=n), "ETP", seed)
    flows = []
    for i in range(n * 10):
        src = i // 10
        first = rng.choice((-3, -1, 1, 3))
        via = (src + first) % n
        tenant = rng.choice("AABBC")
        if tenant == "A":
            amount, ttl = rng.randint(1, 4), rng.randint(20_000, 80_000)
        elif tenant == "B":
            amount, ttl = rng.randint(16, 64), rng.randint(500_000, 2_000_000)
        else:
            amount, ttl = rng.randint(1, 9), rng.randint(80_000, 500_000)
        fmin = rng.uniform(0.93, 0.95) if tenant == "C" else rng.uniform(0.8, 0.93)
        if rng.getrandbits(1) and tenant != "C":
            dst = (via + rng.choice([i for i in (-3, -1, 1, 3) if i != -first])) % n
            route = Route.make((src, via, dst))
        else:
            dst = via
            route = Route.make((src, dst))
        req = Request(0, src, dst, amount, fmin, ttl, rng.uniform(0.90, 0.999), tenant)
        profile = ctl.profile(route, fmin)
        flows.append((i, req, route, profile))
    return flows


class Replay:
    def __init__(self, n, seed, c, values):
        self.flows = jobs(n, seed, c)
        self.rng = random.Random(seed ^ 0x455450)
        self.memory = [0] * n
        self.data = values if values is not None else [0.0] * (STRIDE * len(self.flows))
        self.recent = [0] * len(self.flows)
        self.last_debt = 0
        self.generation = round(1e6 / c["link_hz"])
        # Every operation has completed before the next input snapshot.
        self.period = max(
            self.generation + c["signal_us"],
            c["swap_us"] + 2 * c["signal_us"],
            c["purify_us"] + 2 * c["signal_us"],
        )
        self.total_delivered = 0
        self.held = set()
        self.pending = []
        self.done = set()
        self.next_deadline = min(req.deadline for _, req, _, _ in self.flows)
        for uid, req, _, _ in self.flows:
            i = STRIDE * uid
            self.data[i : i + STRIDE] = (0, 0, 0, 0, 0, 0, req.deadline, req.n, 0)

    def __len__(self):
        return len(self.flows)

    def release(self, uid):
        i = uid * STRIDE
        x = self.data
        mask = int(x[i])
        route = self.flows[uid][2]
        for slot in (0, 1):
            if mask & (1 << slot):
                u, v = route.links[slot % route.h]
                self.memory[u] -= 1
                self.memory[v] -= 1
        self.held.discard(uid)
        x[i] = 0

    def usable(self, uid, now, c):
        i = uid * STRIDE
        x = self.data
        left = min(x[i + 8], x[i + 6]) - now
        if left <= 0:
            return False
        _, q, route, profile = self.flows[uid]
        if x[i] == 3:
            op = SWAP if route.h == 2 else PURIFY
            keep, f, delay = gate(x, i, now, c, op)
            if f < q.fmin or delay > left:
                return False
            return op == SWAP or use_purification(
                keep, 1.0, delay, left, 2.0, profile.prob / profile.cost, c["hysteresis"]
            )
        # A missing input must still arrive in time for a gate and handoff.
        if route.h == 1 and not c["purify_rounds"]:
            return False
        slot = int(x[i]) - 1
        signal = c["signal_us"]
        t2 = c["t2_ms"] * 1000
        latency = c["swap_us"] if route.h == 2 else c["purify_us"] + signal
        if self.period + latency + route.h * signal > left:
            return False
        age = now + self.period + latency - x[i + 4 + slot]
        f = decay(x[i + 2 + slot], age, t2)
        if route.h == 2:
            projected = swap(f, 1.0)
        else:
            _, projected = purify(f, 1.0)
        return decay(projected, route.h * signal, t2) >= q.fmin

    def prepare(self, now, c, debt):
        x = self.data
        period = c["debt_epoch_us"]
        if now - self.last_debt >= period:
            eligible = [
                (uid, req.weight)
                for uid, req, _, p in self.flows
                if x[uid * STRIDE + 6] - now >= p.minimum and uid not in self.done
            ]
            avg = sum(self.recent[u] for u, _ in eligible) / max(
                1.0e-9, sum(w for _, w in eligible)
            )
            for uid, weight in eligible:
                debt[uid] = debt_update(debt[uid], weight * avg, self.recent[uid], c["debt_gain"])
                self.recent[uid] = 0
            self.last_debt = now
        if now >= self.next_deadline:
            self.done.update(uid for uid in range(len(self)) if x[STRIDE * uid + 6] <= now)
            self.next_deadline = math.inf
        for uid in self.done:
            self.release(uid)
            i = uid * STRIDE
            req = self.flows[uid][1]
            x[i + 1] = x[i + 8] = 0
            x[i + 6], x[i + 7] = now + req.deadline, req.n
            self.recent[uid] = 0
            debt[uid] = 0.0
        if self.next_deadline == math.inf:
            self.next_deadline = min(x[i * STRIDE + 6] for i in range(len(self)))
        self.done.clear()
        for uid in tuple(self.held):
            i = uid * STRIDE
            if not self.usable(uid, now, c):
                self.release(uid)
                x[i + 1] = 3

    def delivered(self, uid):
        i = uid * STRIDE
        self.recent[uid] += 1
        self.total_delivered += 1
        self.data[i + 7] -= 1
        self.data[i + 1] = 0
        if self.data[i + 7] == 0:
            self.done.add(uid)

    def feedback(self, now, c):
        """Generate operation results outside the controller timing interval."""
        x = self.data
        t2 = c["t2_ms"] * 1000
        rng = self.rng
        for uid, op, slot in self.pending:
            i = uid * STRIDE
            _, q, route, _ = self.flows[uid]
            if op in (GEN, RETRY):
                u, v = route.links[slot % route.h]
                x[i + 1] = int(x[i + 1]) | (1 << slot)
                if rng.random() >= c["link_p"]:
                    self.memory[u] -= 1
                    self.memory[v] -= 1
                    continue
                f = min(1.0, max(0.25, rng.gauss(c["f_mean"], c["f_sd"])))
                if route.h == 1 and decay(f, c["signal_us"], t2) >= q.fmin:
                    self.memory[u] -= 1
                    self.memory[v] -= 1
                    self.release(uid)
                    self.delivered(uid)
                    continue
                if not x[i]:
                    x[i + 8] = min(x[i + 6], now + c["lease_us"])
                x[i] = int(x[i]) | (1 << slot)
                self.held.add(uid)
                x[i + 2 + slot], x[i + 4 + slot] = f, now + self.generation
            else:
                keep, projected, _ = gate(x, i, now, c, op)
                self.release(uid)
                if rng.random() < keep and projected >= q.fmin:
                    self.delivered(uid)
                else:
                    x[i + 1] = 3
        self.pending.clear()


def stream(n, seed, c=None, values=None):
    return Replay(n, seed, c or config(), values)


def gate(x, i, now, c, op):
    signal = c["signal_us"]
    t2 = c["t2_ms"] * 1000
    delay = c["swap_us"] if op == SWAP else c["purify_us"] + signal
    a = decay(x[i + 2], now + delay - x[i + 4], t2)
    b = decay(x[i + 3], now + delay - x[i + 5], t2)
    if op == SWAP:
        keep, f = c["swap_p"], swap(a, b)
        signal *= 2
    else:
        keep, f = purify(a, b)
    return keep, decay(f, signal, t2), delay + signal


def rank(flows, x, now, c, debt):
    """Rank dependency-ready actions. Code order breaks ties across shards."""
    offers = []
    step = round(1e6 / c["link_hz"])
    for uid, q, route, profile in flows:
        i = uid * STRIDE
        mask = int(x[i])
        ttl = x[i + 6] - now
        age = 0 if not mask else now - (x[i + 5] if mask == 2 else x[i + 4])
        if mask == 3:
            op = SWAP if route.h == 2 else PURIFY
            keep, projected, delay = gate(x, i, now, c, op)
            if projected < q.fmin or delay > min(ttl, x[i + 8] - now):
                continue
            age = now - min(x[i + 4], x[i + 5])
            value = score(q.weight, 1.0, keep, 2.0, ttl - delay, age, debt[uid], c)
            if value > 0:
                offers.append((-value, uid * WIDTH + op * 2))
            continue
        if mask and (x[i + 8] - now < step or (route.h == 1 and not c["purify_rounds"])):
            continue
        if ttl < profile.minimum or step > c["lease_us"]:
            continue
        remaining = max(profile.minimum, profile.latency * x[i + 7])
        probability = c["link_p"] * profile.prob
        value = score(
            q.weight,
            1.0 + bool(mask),
            probability,
            profile.cost,
            ttl - remaining,
            age,
            debt[uid],
            c,
        )
        if value <= 0:
            continue
        attempts = int(x[i + 1])
        if not mask & 1:
            offers.append((-value, uid * WIDTH + (2 if attempts & 1 else 0)))
        if (route.h == 2 and not mask & 2) or (route.h == 1 and mask == 1):
            offers.append((-value, uid * WIDTH + 1 + (2 if attempts & 2 else 0)))
    offers.sort()
    return offers


def commit(offers, state, n, now, c):
    links, gates = set(), set()
    mem = state.memory
    traffic = bytearray()
    for _, code in offers:
        uid, key = divmod(code, WIDTH)
        op, slot = divmod(key, 2)
        _, req, route, _ = state.flows[uid]
        if op < SWAP:
            u, v = link = route.links[slot % route.h]
            if link in links or mem[u] >= c["slots"] or mem[v] >= c["slots"]:
                continue
            links.add(link)
            mem[u] += 1
            mem[v] += 1
        elif op == SWAP:
            via = route.nodes[1]
            if via in gates:
                continue
            gates.add(via)
        else:
            if req.src in gates or req.dst in gates:
                continue
            gates.update((req.src, req.dst))
        state.pending.append((uid, op, slot))
        traffic.extend(TELEMETRY.pack(uid, now, op, slot, req.src, req.dst, route.nodes[1]))
    return len(state.pending), traffic


def decide(state, n, epoch, c, debt):
    now = epoch * state.period
    state.prepare(now, c, debt)
    offers = rank(state.flows, state.data, now, c, debt)
    return commit(offers, state, n, now, c)


def dispatch(state, n, epoch, c, debt):
    actions, wire = decide(state, n, epoch, c, debt)
    state.feedback(epoch * state.period, c)
    return actions, len(wire)


def benchmark(n, seed, epochs, c):
    state = stream(n, seed, c)
    debt = [0.0] * len(state)
    dispatch(state, n, 0, c, debt)
    samples = []
    digest = hashlib.sha256()
    actions = volume = 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter_ns()
        count, wire = decide(state, n, epoch, c, debt)
        samples.append(time.perf_counter_ns() - start)
        actions += count
        volume += len(wire)
        digest.update(wire)
        state.feedback(epoch * state.period, c)
    elapsed = sum(samples) / 1e9
    return dict(
        nodes=n,
        flows=10 * n,
        seed=seed,
        epochs=epochs,
        actions=actions,
        wire_bytes=volume,
        seconds=elapsed,
        decisions_s=actions / elapsed,
        flow_decisions_s=len(state) * epochs / elapsed,
        p99_ms=sorted(samples)[math.ceil(0.99 * epochs) - 1] / 1e6,
        telemetry_MB_s=volume / 1e6 / elapsed,
        action_sha256=digest.hexdigest(),
    )


def run(out, seeds, epochs, first_seed=None, settings=None, existing=False):
    if epochs <= 0 or seeds <= 0:
        raise ValueError("Positive sample sizes required")
    out.mkdir(exist_ok=existing, parents=True)
    c = settings or config()
    first_seed = c["base_seed"] if first_seed is None else first_seed
    meta = dict(
        controller="serial",
        processes=1,
        clock="perf_counter_ns",
        platform=platform.system(),
        python=platform.python_version(),
        settings=c,
        sizes=SIZES,
        seeds=list(range(first_seed, first_seed + seeds)),
        epochs=epochs,
        warmup_epochs=1,
        workload=WORKLOAD,
        timed=TIMED,
    )
    (out / "scale_design.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    records = []
    summary = []
    for n in SIZES:
        group = [benchmark(n, first_seed + i, epochs, c) for i in range(seeds)]
        records.extend(group)
        for metric in ("decisions_s", "flow_decisions_s", "p99_ms", "telemetry_MB_s"):
            samples, m, ci = estimate([row[metric] for row in group])
            summary.append(dict(nodes=n, metric=metric, n=samples, mean=m, half_ci95=ci))
        print(
            n,
            "nodes,",
            round(mean(r["decisions_s"] for r in group)),
            "installed actions/s",
            flush=True,
        )
    write_csv(out / "scale_runs.csv", records)
    write_csv(out / "scale_summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=int, default=config()["seeds"])
    p.add_argument("--epochs", type=int, default=config()["controller_epochs"])
    a = p.parse_args()
    run(a.out, a.seeds, a.epochs)
