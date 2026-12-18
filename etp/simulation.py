"""Discrete-event transport with explicit endpoint slots and one-shot pair identities."""
from collections import Counter
from dataclasses import dataclass, field
from itertools import count
import json
import math
import random

from .backend import calendar
from .control import Controller, debt_update
from .gates import GateScheduler
from .transport import ResidualBudget
from .model import POLICIES, TENANTS, network, workload, trace_id, decay, swap, purify, jain


@dataclass
class Pair:
    uid: int
    f: float
    born: int
    cost: int = 1
    level: int = 0
    delay: int = 0
    eta: int = 0


@dataclass
class Lane:
    key: int
    profile: object
    start: int
    lease: int
    pending: list
    held: Counter
    inputs: dict = field(default_factory=dict)
    index: int = 0
    state: str = "GEN"


@dataclass
class Flow:
    uid: int
    q: object
    plan: list
    loads: dict
    static_budget: int
    status: str = "ACTIVE"
    delivered: int = 0
    raw: int = 0
    recent: int = 0
    debt: float = 0.0
    launched: int = 0
    next_plan: int = 0
    lanes: dict = field(default_factory=dict)
    pool: dict = field(default_factory=dict)
    waiting: dict = field(default_factory=dict)
    recurrences: dict = field(default_factory=dict)
    batch: list = field(default_factory=list)
    busy: int = 0
    load_n: int = 0
    planned_n: int = 0
    feasible: bool = True
    ramp: int = 0
    purifying: dict = field(default_factory=dict)
    used: int = 0

    @property
    def remaining(self):
        return self.q.n - self.delivered


def ratio(a, b):
    return a / b if b else None


class Simulation(ResidualBudget, GateScheduler):
    def __init__(self, c, policy, seed, backend="local", requests=None, trace=None):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.c, self.policy, self.seed = c, policy, seed
        self.g = network(c)
        self.init_gates()
        self.requests = workload(c, seed) if requests is None else list(requests)
        self.clock = calendar(backend)
        self.quantum = None
        if backend == "netsquid":
            self.clock.setup = self.start_register
        self.ctl = Controller(c, self.g, policy, seed)
        self.start = c["warmup_ms"] * 1000
        self.end = self.start + c["duration_ms"] * 1000
        self.stop = max([self.end] + [q.deadline + 1 for q in self.requests])
        self.trace = trace
        self.slots = [0] * self.g.n
        self.limit = [c["slots"]] * self.g.n
        self.ctl.limit = self.limit
        self.next_ids = count(1)
        self.active = {}
        self.flows = []
        self.busy_links = Counter()
        self.failed = set()
        self.mem_node = None
        self.log = Counter()
        self.live = set()
        self.balance = 0
        self.ready = []
        self.next_epoch = None
        self.last_fair = 0
        self.hold_time = 0.0
        self.rng = {e: random.Random(7919 * seed + i) for i, e in enumerate(self.g.edges)}
        self.ops = random.Random(103 * seed + 73)
        self.fault = c.get("fault")
        self.failure_at = self.start + c["duration_ms"] * 1000 // 2
        self.restore_at = self.failure_at + c["failure_ms"] * 1000
        self.cohort = set()
        self.failed_resource = None

    @property
    def now(self):
        return self.clock.now

    def event(self, kind, f=None, **payload):
        if self.trace is not None:
            self.trace.write(
                json.dumps(
                    dict(us=self.now, event=kind, flow=f.uid if f else None, **payload),
                    separators=(",", ":"),
                )
                + "\n"
            )

    def observe(self, name, n=1):
        if self.start <= self.now < self.end:
            self.log[name] += n

    def start_register(self):
        from .quantum import Register

        self.quantum = Register(self.seed, self.c["t2_ms"] * 1000)

    def new_pair(self, f, value, cost=1, level=0, delay=0, parents=(), state=None, ends=None):
        uid = next(self.next_ids)
        if self.quantum is not None:
            if parents:
                if state is None:
                    raise RuntimeError("Derived pair missing its quantum state")
                self.quantum.add(uid, state)
                value = self.quantum.fidelity(state)
            else:
                self.quantum.generate(uid, value, ends, self.now)
        self.live.add(uid)
        if not parents:
            self.balance += 1
        if self.trace is not None:
            self.event("PAIR", f, pair=uid, F=value, parents=parents, level=level)
        return Pair(uid, value, self.now, cost, level, delay)

    def read(self, pair, extra=0, est=False):
        if self.quantum is not None and not est and not extra:
            return self.quantum.read(pair.uid, self.now)
        return decay(
            pair.f, self.now - pair.born + extra, self.ctl.t2 if est else self.c["t2_ms"] * 1000
        )

    def retire(self, f, p, why):
        self.live.remove(p.uid)
        if self.ctl.etp:
            self.hold_time += self.c["feedback"] * (self.now - p.born - self.hold_time)
        if self.quantum is not None:
            if why in ("swap", "purify", "purify_fail"):
                if p.uid in self.quantum.live:
                    raise RuntimeError("Quantum operation left an input allocated")
            else:
                self.quantum.release(p.uid)
        if self.trace is not None:
            self.event("RELEASE", f, pair=p.uid, reason=why)
        if why not in ("swap", "purify", "qualified"):
            self.observe("lost_" + why, p.cost)
            self.observe("wasted", p.cost)
            self.balance -= p.cost
        if why == "qualified":
            self.observe("useful_inputs", p.cost)
            self.balance -= p.cost

    def wake(self):
        t = (self.now // self.ctl.step + 1) * self.ctl.step
        if self.next_epoch is None and t < self.stop:
            self.clock.at(t, self.epoch)
            self.next_epoch = t

    def request(self, i, q):
        if not 0 <= q.src < self.g.n or not 0 <= q.dst < self.g.n:
            raise ValueError("Endpoint outside topology")
        first_epoch = self.next_epoch
        if first_epoch is None:
            first_epoch = (self.now // self.ctl.step + 1) * self.ctl.step
        plan = self.ctl.candidates(q, first_epoch, self.failed)
        f = Flow(i, q, plan, {}, 0)
        self.flows.append(f)
        self.event("OPEN", f)
        if not self.ctl.admit(q, plan, first_epoch, self.active.values()):
            f.status = "REJECTED"
            self.event("REJECT", f)
            return
        if self.ctl.etp:
            proposal = self.ctl.envelope(q, plan, q.n, first_epoch)
            f.static_budget = proposal.total
            f.loads = self.ctl.demands(q, plan, q.n, first_epoch, proposal)
            f.load_n = f.planned_n = q.n
        else:
            f.static_budget = math.inf
        self.active[i] = f
        self.event(
            "ACCEPT", f, attempt_budget=f.static_budget if math.isfinite(f.static_budget) else None
        )
        f.next_plan = self.now + self.c["debt_epoch_us"]
        self.clock.at(q.deadline + 1, self.finish, f, "DEADLINE")
        self.wake()

    def free_output(self, f, p, why):
        self.retire(f, p, why)
        self.slots[f.q.src] -= 1
        self.slots[f.q.dst] -= 1

    def drop_lane(self, f, lane, reason):
        if f.lanes.pop(lane.key, None) is None:
            return
        self.gates.pop(lane.key, None)
        for p in lane.inputs.values():
            self.retire(f, p, reason)
        for v, n in lane.held.items():
            self.slots[v] -= n
        if self.trace is not None:
            self.event("END-PLAN", f, plan=lane.key, reason=reason)

    def finish(self, f, reason):
        if f.status != "ACTIVE":
            return
        f.status = reason
        self.active.pop(f.uid)
        if self.quantum is not None:
            self.quantum.count["recurrences_cancelled"] += f.busy
        f.busy = 0
        f.purifying.clear()
        for lane in list(f.lanes.values()):
            self.drop_lane(f, lane, "cancel")
        for p in list(f.pool.values()) + f.batch + list(f.waiting.values()):
            self.free_output(f, p, "cancel")
        for uid, (a, b) in f.recurrences.items():
            self.gates.pop(uid, None)
            self.free_output(f, a, "cancel")
            self.free_output(f, b, "cancel")
        f.recurrences.clear()
        f.batch.clear()
        f.pool.clear()
        f.waiting.clear()
        self.event(
            "COMPLETE" if reason == "COMPLETE" else "FAIL" if reason != "CANCELLED" else "CANCEL",
            f,
            status=reason,
            qualified=f.delivered,
        )

    def cancel(self, uid):
        if uid in self.active:
            self.finish(self.active[uid], "CANCELLED")

    def update_plan(self, f):
        f.planned_n = f.load_n = max(1, f.remaining - len(f.batch))
        f.plan = self.ctl.candidates(f.q, self.now, self.failed, f.planned_n, f.plan)
        f.next_plan = self.now + self.c["debt_epoch_us"]
        f.loads = self.ctl.demands(f.q, f.plan, f.load_n, self.now)
        self.event("REPLAN", f, paths=len(f.plan))

    def plan_lane(self, f, profile):
        path = profile.path
        held = Counter(v for e in path.links for v in e)
        if any(self.slots[v] + n > self.limit[v] for v, n in held.items()):
            return None
        for v, n in held.items():
            self.slots[v] += n
        key = next(self.next_ids)
        lane = Lane(
            key,
            profile,
            self.now,
            min(f.q.deadline, self.now + self.c["lease_us"]),
            list(path.links),
            held,
        )
        f.lanes[key] = lane
        f.launched += 1
        self.observe("attempts")
        if self.trace is not None:
            self.event("PLAN", f, plan=key, nodes=path.nodes, expires=lane.lease)
        return lane

    def ranks(self, f):
        if self.ctl.etp:
            yield from self.ranks_etp(f)
            return
        if f.remaining <= len(f.batch):
            return
        for lane in f.lanes.values():
            if lane.state == "GEN":
                yield (-1.0, f.uid, lane.key, f, lane.profile, lane)
        taken = len(f.lanes) + len(f.waiting) - f.busy + len(f.recurrences)
        limit = len(f.plan) if self.policy == "MP-Routing" else min(f.remaining - len(f.batch), 2)
        if taken < limit:
            active = [x.profile.path for x in f.lanes.values()]
            for i, profile in enumerate(f.plan):
                if profile.path not in active:
                    yield (-1.0, f.uid, 10**12 + i, f, profile, None)
                    taken += 1
                    if taken >= limit:
                        break

    def epoch(self):
        self.next_epoch = None
        ctl = self.ctl
        active = list(self.active.values())
        if not active:
            return
        if ctl.etp:
            ctl.pressure_feedback(self.slots, self.limit, self.hold_time)
        actions = []
        for f in active:
            for lane in list(f.lanes.values()):
                if lane.state == "GEN" and self.now + ctl.step > lane.lease:
                    self.observe("expired_leases")
                    self.drop_lane(f, lane, "expired")
                elif (
                    ctl.etp
                    and lane.state == "GEN"
                    and lane.inputs
                    and any(self.read(p, est=True) <= 0.5 for p in lane.inputs.values())
                ):
                    self.drop_lane(f, lane, "expired")
            for p in list(f.batch):
                if self.read(p) < f.q.fmin:
                    f.batch.remove(p)
                    self.free_output(f, p, "expired")
            for level, p in list(f.pool.items()):
                if self.read(p) <= 0.5:
                    f.pool.pop(level)
                    self.free_output(f, p, "expired")
                    self.observe("expired_input")
            actions.extend(self.ranks(f))
        self.dispatch(actions)
        if ctl.fair and self.now - self.last_fair >= self.c["debt_epoch_us"]:
            eligible = [
                f for f in active if f.status == "ACTIVE" and f.feasible and f.plan
            ]
            target = sum(f.recent for f in eligible) / max(1e-9, sum(f.q.weight for f in eligible))
            for f in eligible:
                f.debt = debt_update(f.debt, target * f.q.weight, f.recent, self.c["debt_gain"])
                f.recent = 0
            self.last_fair = self.now
        if self.active:
            self.wake()

    def dispatch(self, actions):
        ctl = self.ctl
        if self.gates:
            self.gate_ranks(actions)
        actions.sort(key=lambda x: x[:3])
        used = set()
        for neg, _, key, f, profile, lane in actions:
            if profile is None:
                self.issue_gate(f, key, lane, -neg)
                continue
            if lane is None:
                if not used.isdisjoint(profile.path.links) or not self.failed.isdisjoint(
                    profile.path.links
                ):
                    continue
                lane = self.plan_lane(f, profile)
                if lane is None:
                    continue
            if self.now + ctl.step > lane.lease:
                self.observe("expired_leases")
                self.drop_lane(f, lane, "expired")
                continue
            edges = [e for e in lane.pending if e not in used and e not in self.failed]
            if not edges:
                continue
            if self.trace is not None:
                self.event("ISSUE", f, op="generate" if self.now == lane.start else "retry",
                           edges=edges, key=lane.key, score=-neg)
            used.update(edges)
            for e in edges:
                self.busy_links[e] += 1
            lane.state = "WAIT"
            self.clock.at(self.now + ctl.step, self.herald, f, lane, edges)

    def herald(self, f, lane, edges):
        if lane.key not in f.lanes:
            return
        for e in edges:
            rng = self.rng[e]
            success = rng.random() < self.c["link_p"] and e not in self.failed
            self.ctl.feedback(e, success)
            self.observe("link_trials")
            if success:
                value = min(1, max(0.25, rng.gauss(self.c["f_mean"], self.c["f_sd"])))
                ends = None
                if self.quantum is not None:
                    path = lane.profile.path
                    i = path.links.index(e)
                    ends = tuple(path.nodes[i : i + 2])
                lane.inputs[e] = self.new_pair(f, value, ends=ends)
                lane.pending.remove(e)
                self.observe("elementary")
            if self.trace is not None:
                self.event(
                    "GEN-RESULT",
                    f,
                    plan=lane.key,
                    edge=e,
                    success=success,
                    pair=lane.inputs[e].uid if success else None,
                )
        if lane.pending:
            lane.state = "GEN"
        elif len(lane.inputs) > 1:
            self.queue_swap(f, lane)
        else:
            self.output(f, lane)

    def do_swap(self, f, lane):
        if lane.key not in f.lanes:
            return
        path = lane.profile.path
        a = lane.inputs.pop(path.links[0])
        lane.index += 1
        b = lane.inputs.pop(path.links[lane.index])
        ok = self.ops.random() < self.c["swap_p"]
        self.observe("swaps")
        if self.ctl.etp:
            self.ctl.operation_feedback(ok)
        state = value = None
        if ok:
            if self.quantum is None:
                value = swap(self.read(a), self.read(b))
            else:
                state, bits = self.quantum.swap(a.uid, b.uid, self.now)
                self.event("BELL-MEASURE", f, bits=bits, inputs=[a.uid, b.uid])
        if self.trace is not None:
            self.event("OP-RESULT", f, operation="swap", success=ok, inputs=[a.uid, b.uid])
        for p in (a, b):
            self.retire(f, p, "swap" if ok else "swap_fail")
        if not ok:
            self.drop_lane(f, lane, "swap_fail")
            return
        v = path.nodes[lane.index]
        lane.held[v] -= 2
        self.slots[v] -= 2
        lane.inputs[path.links[0]] = self.new_pair(
            f, value, a.cost + b.cost, parents=(a.uid, b.uid), state=state
        )
        if len(lane.inputs) > 1:
            self.queue_swap(f, lane)
        else:
            self.output(f, lane)

    def output(self, f, lane):
        p = next(iter(lane.inputs.values()))
        p.delay = lane.profile.path.h * self.c["signal_us"]
        f.lanes.pop(lane.key)
        self.consider(f, p)

    def consider(self, f, p):
        q = f.q
        if self.policy == "SP-Rate" or self.read(p, p.delay, True) >= q.fmin:
            if self.ctl.etp and len(f.waiting) >= f.remaining - len(f.batch):
                usable = [x for x in f.waiting.values() if x.eta and x.eta <= q.deadline]
                if len(usable) >= f.remaining - len(f.batch) and usable:
                    # Under Eq. 10, maximal current F implies longest residual lifetime.
                    worst = min(usable, key=lambda x: self.read(x, est=True))
                    if (self.now + p.delay > q.deadline
                            or self.read(p, est=True) <= self.read(worst, est=True)):
                        self.free_output(f, p, "cancel")
                        return
                    del f.waiting[worst.uid]
                    self.free_output(f, worst, "cancel")
            p.eta = self.now + p.delay
            f.waiting[p.uid] = p
            self.clock.at(self.now + p.delay, self.deliver, f, p)
            return
        if p.level >= self.c["purify_rounds"] or self.read(p) <= 0.5:
            self.free_output(f, p, "fidelity")
            return
        other = f.pool.pop(p.level, None)
        if other is None:
            f.pool[p.level] = p
            self.observe("pooled")
            return
        self.queue_purify(f, other, p)

    def finish_purify(self, f, a, b):
        if f.status != "ACTIVE":
            return
        f.busy -= 1
        del f.purifying[a.uid]
        f.waiting.pop(a.uid)
        f.waiting.pop(b.uid)
        state = out = None
        if self.quantum is None:
            keep, out = purify(self.read(a), self.read(b))
            ok = self.ops.random() < keep
        else:
            state, bits = self.quantum.purify(a.uid, b.uid, self.now)
            ok = state is not None
            self.event("PARITY-MEASURE", f, bits=bits, inputs=[a.uid, b.uid])
        if self.trace is not None:
            self.event("OP-RESULT", f, operation="purify", success=ok, inputs=[a.uid, b.uid])
        if ok:
            self.free_output(f, a, "purify")
            self.retire(f, b, "purify")
            self.observe("purified")
            delay = max(a.delay, b.delay)
            if self.now + delay > f.q.deadline:
                self.observe("late_purified")
            self.consider(
                f,
                self.new_pair(
                    f, out, a.cost + b.cost, a.level + 1, delay, (a.uid, b.uid), state=state
                ),
            )
        else:
            for p in (a, b):
                self.free_output(f, p, "purify_fail")

    def deliver(self, f, p):
        if f.status != "ACTIVE":
            return
        if f.waiting.pop(p.uid, None) is None:
            return
        q = f.q
        if q.mode == "atomic":
            f.batch.append(p)
            for x in list(f.batch):
                if self.read(x) < q.fmin:
                    f.batch.remove(x)
                    self.free_output(f, x, "expired")
            if len(f.batch) < q.n:
                return
            hand = f.batch[:]
            f.batch.clear()
        else:
            hand = [p]
        for x in hand:
            f.raw += 1
            self.observe("raw")
            fidelity = self.read(x)
            ok = fidelity >= q.fmin and self.now <= q.deadline
            if self.trace is not None:
                self.event("PAIR-READY", f, pair=x.uid, F=fidelity, qualified=ok)
            if ok:
                f.delivered += 1
                f.recent += 1
                self.observe("qualified")
                self.observe(q.tenant)
                if self.fault:
                    self.ready.append(self.now)
            self.free_output(f, x, "qualified" if ok else "fidelity")
            if self.trace is not None:
                self.event("CONSUMED", f, pair=x.uid)
        if f.delivered >= q.n:
            self.finish(f, "COMPLETE")
        elif self.policy == "SP-Rate" and f.raw >= q.n:
            self.finish(f, "FIDELITY")

    def disrupt(self):
        self.cohort = set(self.active)
        if self.fault == "edge":
            target = max(self.g.edges, key=lambda e: self.busy_links[e])
            self.failed.add(target)
        elif self.fault == "link":
            target = self.g.failure_target("link")
            self.failed.update(target)
        else:
            target = self.g.failure_target(self.fault)
            self.limit[target] = min(4, self.c["slots"])
            self.mem_node = target
        self.failed_resource = str(target)
        self.event("FAULT", resource=str(target))
        if self.ctl.etp:
            for f in list(self.active.values()):
                for a in list(f.lanes.values()):
                    if not self.failed.isdisjoint(a.pending):
                        self.drop_lane(f, a, "outage")
                self.update_plan(f)

    def restore(self):
        self.failed.clear()
        if self.mem_node is not None:
            self.limit[self.mem_node] = self.c["slots"]
        self.event("RESTORE")
        if self.ctl.etp:
            for f in self.active.values():
                self.update_plan(f)

    def run(self, cancellations=()):
        for i, q in enumerate(self.requests):
            self.clock.at(q.at, self.request, i, q)
        for uid, t in cancellations:
            self.clock.at(t, self.cancel, uid)
        if self.fault:
            if self.restore_at >= self.end:
                raise ValueError("Increase duration for the recovery window")
            self.clock.at(self.failure_at, self.disrupt)
            self.clock.at(self.restore_at, self.restore)
        try:
            self.clock.run()
            if self.live or self.active or self.gates or self.balance != 0 or any(self.slots):
                raise RuntimeError("Unreleased pair, flow or memory")
            row = self.summary()
            if self.quantum is not None:
                if self.quantum.live:
                    raise RuntimeError("Unreleased quantum register")
                row.update(self.quantum.metrics())
                from .quantum import check_counters

                check_counters(row)
            return row
        finally:
            if self.quantum is not None:
                self.quantum.close()

    def summary(self):
        cohort = [f for f in self.flows if self.start <= f.q.at < self.end]
        admitted = [f for f in cohort if f.status != "REJECTED"]
        status = Counter(f.status for f in cohort)
        completed = status["COMPLETE"]
        s = self.log
        secs = (self.end - self.start) / 1e6
        good = s["qualified"]
        if good > s["raw"]:
            raise RuntimeError("Qualified count exceeds raw")
        row = dict(
            seed=self.seed,
            policy=self.policy,
            trace_id=trace_id(self.requests),
            capacity=self.g.capacity(self.c),
            requests=len(cohort),
            admitted=len(admitted),
            completed=completed,
            rejected=status["REJECTED"],
            deadline=status["DEADLINE"],
            fidelity=status["FIDELITY"],
            confidence_lost=status["CONFIDENCE-LOST"],
            cancelled=status["CANCELLED"],
            goodput=good / secs,
            raw_rate=s["raw"] / secs,
            success=ratio(completed, len(cohort)),
            conditional_success=ratio(completed, len(admitted)),
            miss=ratio(status["DEADLINE"], len(cohort)),
            miss_admitted=ratio(status["DEADLINE"], len(admitted)),
            admission=ratio(len(admitted), len(cohort)),
            cost=ratio(s["elementary"], good),
            attempts_per_needed=ratio(
                sum(f.launched for f in admitted), sum(f.q.n for f in admitted)
            ),
            purif_cost=ratio(s["purifications"], good),
            late_purif=ratio(s["late_purified"], s["purified"]),
            expired=ratio(s["expired_input"], s["pooled"]),
            jain=jain([s[t] for t in TENANTS]),
            **{f"tenant_{t}": s[t] / secs for t in TENANTS},
        )
        for k in (
            "qualified",
            "raw",
            "link_trials",
            "elementary",
            "attempts",
            "swaps",
            "purifications",
            "purified",
            "late_purified",
            "expired_input",
            "pooled",
            "expired_leases",
            "wasted",
            "useful_inputs",
        ):
            row[k] = s[k]
        for reason in (
            "expired",
            "outage",
            "cancel",
            "swap_fail",
            "purify_fail",
            "retry",
            "fidelity",
        ):
            row["lost_" + reason] = s["lost_" + reason]
        row.update(
            during=None,
            recovery_ms=None,
            affected_fail=None,
            affected=0,
            resource=self.failed_resource,
        )
        if self.fault:
            b = self.c["recovery_bin_ms"] * 1000
            dt = self.restore_at - self.failure_at

            def rate(a, b):
                return sum(a <= t < b for t in self.ready) * 1e6 / (b - a)

            pre = rate(self.failure_at - dt, self.failure_at)
            recovery = next(
                (
                    (t - self.restore_at) / 1000
                    for t in range(self.restore_at + b, self.end + 1, b)
                    if pre and rate(t - b, t) >= 0.9 * pre
                ),
                None,
            )
            affected = [f for f in self.flows if f.uid in self.cohort]
            row.update(
                during=rate(self.failure_at, self.restore_at),
                recovery_ms=recovery,
                affected_fail=ratio(sum(f.status != "COMPLETE" for f in affected), len(affected)),
                affected=len(affected),
            )
        return row
