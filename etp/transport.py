"""Remaining-contract accounting and dispatch of generation opportunities."""
import math
from .control import completion, score
from .model import decay, purify


class ResidualBudget:
    def in_transit(self, f):
        """Unacknowledged endpoint deliveries and outstanding bilateral gates."""
        q = f.q
        pending = []
        for p in f.waiting.values():
            if p.eta and p.eta <= q.deadline:
                if self.read(p, max(0, p.eta - self.now), True) >= q.fmin:
                    pending.append(1.0)
        for a, b, t in f.purifying.values():
            wait = max(0, t - self.now)
            delay = max(a.delay, b.delay)
            if t + delay <= q.deadline:
                keep, out = purify(self.read(a, wait, True), self.read(b, wait, True))
                if decay(out, delay, self.ctl.t2) >= q.fmin:
                    pending.append(keep)
        return pending

    def usable_partial(self, lane, f):
        """Optimistic final fidelity with perfect missing links and no contention."""
        if not lane.inputs:
            return True
        # A Werner chain cannot exceed its weakest link before recurrence.
        delay = lane.profile.path.h * self.c["signal_us"]
        latency = self.ctl.step + (lane.profile.path.h - 1) * self.c["swap_us"]
        bound = min(self.read(p, latency, True) for p in lane.inputs.values())
        if decay(bound, delay, self.ctl.t2) >= f.q.fmin:
            return True
        return (bound > 0.5 and self.c["purify_rounds"] > 0
                and latency + 2 * delay + self.c["purify_us"] <= f.q.deadline - self.now)

    def trim(self, f, need, pending):
        """Retain useful partial chains. Release only removable speculative work."""
        def effective(lanes):
            live = []
            values = list(pending)
            for lane in lanes:
                profile = lane.profile
                values.append(profile.prob * self.ctl.diversity(profile, live))
                live.append(profile)
            return values

        lanes = list(f.lanes.values())
        if len(pending) + len(lanes) > need:
            # A removed path must leave the tail at or above R, not just its mean.
            for lane in sorted(lanes, key=lambda x: (len(x.inputs), x.profile.prob)):
                if lane.state != "GEN":
                    continue
                other = [x for x in lanes if x is not lane]
                if completion(need, effective(other)) >= f.q.reliability:
                    self.drop_lane(f, lane, "cancel")
                    lanes = other
        return effective(lanes)

    def ranks_etp(self, f):
        q = f.q
        now, ctl, c = self.now, self.ctl, self.c
        need = f.remaining - len(f.batch)
        if need <= 0:
            return
        if now >= f.next_plan or f.planned_n != need:
            self.update_plan(f)
        slack = q.deadline - now
        static = self.policy == "StaticRetry"
        for lane in tuple(f.lanes.values()):
            if lane.state != "GEN":
                continue
            if lane.profile.minimum > slack:
                self.drop_lane(f, lane, "cancel")
            elif not self.usable_partial(lane, f):
                self.drop_lane(f, lane, "expired")
        if not f.plan and not (f.lanes or f.waiting or f.recurrences):
            if not self.failed:
                self.finish(f, "CONFIDENCE-LOST")
            return
        # Even perfect links cannot produce more than one new end-to-end
        # opportunity per path and generation period.
        available = len(f.lanes) + len(f.waiting) - f.busy + len(f.recurrences)
        if f.plan and need > available + sum(
            1 + (slack - p.minimum) // ctl.step for p in f.plan if slack >= p.minimum
        ) and not self.failed:
            self.finish(f, "CONFIDENCE-LOST")
            return
        pending = self.in_transit(f)
        if not static:
            pending = self.trim(f, need, pending)
        noage = self.policy == "NoAge"
        taken = len(f.lanes) + len(f.waiting) - f.busy + len(f.recurrences)
        if static:
            count = max(0, f.static_budget - f.launched)
            if not count and not taken:
                self.finish(f, "CONFIDENCE-LOST")
                return
            quotas = [count] * len(f.plan)
            duration = min(slack, min((p.latency for p in f.plan), default=slack))
        else:
            allocation = ctl.envelope(q, f.plan, need, now, pending)
            quotas, count = allocation.attempts, allocation.total
            duration = allocation.duration
            if self.trace is not None:
                self.event("BUDGET", f, need=need, pending=pending, attempts=quotas,
                           probability=allocation.probability, feasible=allocation.feasible)
            if not allocation.feasible and not count and not taken:
                # Last opportunity if even the fastest outcome fits but the mean does not.
                quotas = [int(p.minimum <= slack) for p in f.plan]
                count = sum(quotas)
                if not count and not self.failed:
                    self.finish(f, "CONFIDENCE-LOST")
                    return
        f.feasible = (bool(count or taken) if static else allocation.feasible)
        residual = slack - duration
        for lane in f.lanes.values():
            if lane.state != "GEN":
                continue
            age = max((now - x.born for x in lane.inputs.values()), default=0)
            priority = score(q.weight, 1.0, lane.profile.prob, max(1, len(lane.pending)),
                             min(residual, slack - lane.profile.minimum), age, f.debt, c, noage)
            if priority > 0:
                yield (-priority, f.uid, lane.key, f, lane.profile, lane)
        limit = c["parallel_limit"]
        if not static:
            # Do not use more speculative paths in response to memory congestion.
            pressure = math.ceil((limit - 1) * max(0.0, ctl.memory_pressure - 1 / limit))
            limit = max(1, limit - pressure)
            requested = min(limit, taken + count)
            f.ramp = min(requested, f.ramp + 1)
            limit = f.ramp
        if not count or taken >= limit:
            return
        active = [x.profile for x in f.lanes.values()]
        candidates = []
        for pi, (p, quota) in enumerate(zip(f.plan, quotas)):
            if not quota or p.minimum > slack or any(p.path == x.path for x in active):
                continue
            probability = p.prob * ctl.diversity(p, active)
            priority = score(q.weight, 1.0, probability, p.path.h,
                             min(residual, slack - p.minimum), 0, f.debt, c, noage)
            if priority > 0:
                candidates.append((-priority, f.uid, 10**12 + pi, f, p, None))
        # The static ablation keeps its original launch cap even after feedback.
        yield from sorted(candidates)[:min(count, limit - taken)]

