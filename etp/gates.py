"""Local quantum operations competing for node gates in the transport scheduler."""
from .control import score, use_purification
from .model import decay, purify, swap


class GateScheduler:
    def init_gates(self):
        self.gates = {}
        self.free_at = [0] * self.g.n
        self.gate_wake = None

    def notify_gates(self, t):
        if self.gate_wake is None or t < self.gate_wake:
            self.gate_wake = t
            self.clock.at(t, self.run_gates)

    def queue_swap(self, f, lane):
        lane.state = "READY"
        self.gates[lane.key] = (f, lane, None)
        self.notify_gates(self.now)

    def queue_purify(self, f, a, b):
        f.recurrences[a.uid] = (a, b)
        self.gates[a.uid] = (f, a, b)
        self.notify_gates(self.now)

    def run_gates(self):
        if self.gate_wake != self.now:
            return
        self.gate_wake = None
        if self.gates:
            self.dispatch([])

    def swap_rank(self, f, lane):
        path = lane.profile.path
        left = path.h - 1 - lane.index
        delay = path.h * self.c["signal_us"]
        dt = self.c["swap_us"]
        slack = f.q.deadline - self.now - left * dt - delay
        if slack < 0:
            return 0.0
        x = lane.inputs[path.links[0]]
        age = self.now - x.born
        out = self.read(x, dt, True)
        for i in range(1, left + 1):
            y = lane.inputs[path.links[lane.index + i]]
            age = max(age, self.now - y.born)
            if i > 1:
                out = decay(out, dt, self.ctl.t2)
            out = swap(out, self.read(y, i * dt, True))
        chance = self.c["swap_p"] ** left
        if decay(out, delay, self.ctl.t2) < f.q.fmin:
            if out <= 0.5 or not self.c["purify_rounds"]:
                return 0.0
            # Rescue depends on another usable input from the same contract.
            chance *= lane.profile.prob
        return score(f.q.weight, 1, chance, left, slack, age, f.debt, self.c,
                     self.policy == "NoAge")

    def recurrence_rank(self, f, a, b):
        q = f.q
        delay = max(a.delay, b.delay)
        latency = self.c["purify_us"] + delay
        keep, out = purify(self.read(a, latency, True), self.read(b, latency, True))
        projected = decay(out, delay, self.ctl.t2)
        qual = float(projected >= q.fmin)
        elapsed = latency + delay
        if not qual and a.level + 1 < self.c["purify_rounds"]:
            elapsed += latency
            second = decay(out, latency, self.ctl.t2)
            pp, next_f = purify(second, second)
            if decay(next_f, delay, self.ctl.t2) >= q.fmin:
                qual = pp / 2
        if self.policy == "AlwaysPurify":
            return score(q.weight, 1, keep, a.cost + b.cost,
                         max(0, q.deadline - self.now - latency - delay),
                         self.now - min(a.born, b.born), f.debt, self.c)
        retry = max((x.prob / x.cost for x in f.plan), default=0.0)
        cost = a.cost + b.cost
        if not use_purification(keep, qual, elapsed, q.deadline - self.now, cost,
                                retry, self.c["hysteresis"]):
            return 0.0
        return score(q.weight, 1, keep * qual, cost, q.deadline - self.now - elapsed,
                     self.now - min(a.born, b.born), f.debt, self.c, self.policy == "NoAge")

    def gate_ranks(self, actions):
        for key, (f, x, y) in list(self.gates.items()):
            if y is None:
                nodes = (x.profile.path.nodes[x.index + 1],)
                priority = self.swap_rank(f, x) if self.ctl.etp else 1.0
            else:
                nodes = (f.q.src, f.q.dst)
                priority = self.recurrence_rank(f, x, y) if self.ctl.etp else 1.0
            if priority > 0:
                actions.append((-priority, f.uid, key, f, None, (x, y, nodes)))
                continue
            self.gates.pop(key)
            if y is None:
                self.drop_lane(f, x, "retry")
            else:
                del f.recurrences[key]
                self.free_output(f, x, "retry")
                self.free_output(f, y, "retry")

    def issue_gate(self, f, key, item, priority):
        x, y, nodes = item
        ready = max(self.free_at[v] for v in nodes)
        if ready > self.now:
            self.notify_gates(ready)
            return
        del self.gates[key]
        op = "swap" if y is None else "purify"
        duration = self.c[op + "_us"]
        for v in nodes:
            self.free_at[v] = self.now + duration
        if self.trace is not None:
            self.event("ISSUE", f, op=op, nodes=nodes, key=key, score=priority)
        if y is None:
            x.state = "SWAP"
            self.clock.at(self.now + duration, self.do_swap, f, x)
        else:
            del f.recurrences[key]
            self.observe("purifications")
            if self.quantum is not None:
                self.quantum.count["recurrences_started"] += 1
            f.busy += 1
            f.waiting[x.uid] = x
            f.waiting[y.uid] = y
            f.purifying[x.uid] = (x, y, self.now + duration + max(x.delay, y.delay))
            self.clock.at(self.now + duration + max(x.delay, y.delay),
                          self.finish_purify, f, x, y)

