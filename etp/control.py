"""Path estimation, reliability budgets, admission and epoch scheduling."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
import random
from statistics import NormalDist, mean
from .model import decay, purify, swap
from .planning import allocate, extend, reach as completion


def overlap(path, other):
    return len(path.risk & other.risk) / min(len(path.risk), len(other.risk))


def _tail_budget(n, p, target):
    """Invert P[Binomial(k,p) < n] in log space for extreme quantiles."""
    log_q = math.log1p(-p)
    log_odds = math.log(p) - log_q
    allowed = math.log1p(-target)

    def enough(k):
        terms = [k * log_q]
        for j in range(1, n):
            terms.append(terms[-1] + math.log((k + 1 - j) / j) + log_odds)
        peak = max(terms)
        total = math.fsum(math.exp(x - peak) for x in terms)
        return peak + math.log(total) <= allowed

    lo, hi = n - 1, math.ceil(n / p)
    while not enough(hi):
        hi *= 2
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


@lru_cache(32768)
def budget(n, p, target):
    """Negative binomial quantile of attempts to obtain n successes."""
    if n <= 0 or target <= 0:
        return 0
    if p >= 1:
        return n
    if p <= 0 or target >= 1:
        return math.inf
    if n == 1:
        k = math.ceil(math.log1p(-target) / math.log1p(-p))
        # A rounded logarithmic ratio can land just above an integer.
        if target > 0.999 and k > 1 and (1 - p) ** (k - 1) <= 1 - target:
            return k - 1
        return k
    k = n
    term = p**n
    if term < 1e-300 or target > 0.999 or p < 0.005:
        return _tail_budget(n, p, target)
    cdf = term
    while cdf < target:
        term *= k * (1 - p) / (k + 1 - n)
        if cdf + term == cdf:
            return _tail_budget(n, p, target)
        cdf += term
        k += 1
    return k


def goal(n, p, r):
    # The last open reliability interval cannot be rounded up to certainty.
    target = r if r > 0.999 else math.ceil(1000 * r) / 1000
    return budget(n, max(0.005, math.floor(200 * p) / 200), target)


def error_sigma(median):
    if not median:
        return 0.0
    normal = NormalDist()
    lo, hi = 0.00001, 5.0
    for _ in range(50):
        sigma = (lo + hi) / 2
        mass = normal.cdf(math.log1p(median) / sigma) - normal.cdf(math.log1p(-median) / sigma)
        if mass > 0.5:
            lo = sigma
        else:
            hi = sigma
    return hi


def _swap_chain(values, swap_us, t2):
    f = values[0]
    for i, other in enumerate(values[1:], 1):
        f = swap(decay(f, swap_us, t2), decay(other, i * swap_us, t2))
    return f


@lru_cache(1024)
def calibration(h, step, p, mu, sd, swap_p, swap_us, signal, t2, count, pur_us):
    """Independent, unloaded Monte Carlo estimate per hop count."""
    rng = random.Random(811 + h)
    first, second, times = [], [], []
    for _ in range(count):
        dt = (
            [step] * h
            if p == 1
            else [step * (1 + int(math.log1p(-rng.random()) / math.log1p(-p))) for _ in range(h)]
        )
        t = max(dt)
        values = [decay(min(1, max(0.25, rng.gauss(mu, sd))), t - a, t2) for a in dt]
        first.append(_swap_chain(values, swap_us, t2))
        times.append(t + (h - 1) * swap_us + h * signal)
    aged = [decay(f, pur_us + h * signal, t2) for f in first]
    for i, f in enumerate(aged):
        prob, fp = purify(f, aged[i - 1])
        if rng.random() < prob:
            second.append(fp)
    return tuple(sorted(first)), tuple(sorted(second)), mean(times)


@dataclass(frozen=True)
class Estimate:
    path: object
    latency: float
    prob: float
    fidelity: float
    cost: float
    minimum: int


def score(weight, utility, prob, cost, slack, age, debt, c, noage=False):
    if slack < 0:
        return 0.0
    urgency = 1 + c["slack_us"] / (c["slack_us"] + slack)
    aging = 1 if noage else 1 + c["age_boost"] * age / (c["t2_ms"] * 1000)
    return weight * utility * prob * urgency * aging / cost + c["fairness_weight"] * debt


def debt_update(old, weighted_target, delivered, eta):
    return max(0.0, old + eta * (weighted_target - delivered))


def use_purification(keep, qual, latency, slack, cost, retry_value, hysteresis):
    return latency <= slack and keep * qual / cost > retry_value * (1 + hysteresis)


def feasible_load(demands, cap):
    total = 0.0
    for end, work in sorted(demands):
        total += work
        if total > cap * end:
            return False
    return True


@lru_cache(4096)
def projected_rates(profiles, beta):
    rates = []
    for i, p in enumerate(profiles):
        risk = max((overlap(p.path, r.path) for r in profiles[:i]), default=0.0)
        rates.append((p.prob * (1.0 - beta * risk), max(p.minimum, p.latency)))
    return tuple(rates)


class Controller:
    def __init__(self, c, g, policy, seed):
        self.c = c
        self.g = g
        self.policy = policy
        self.etp = policy not in ("SP-Rate", "FA-Routing", "MP-Routing")
        self.fair = self.etp and policy != "ETP-NoFair"
        self.step = round(1e6 / c["link_hz"])
        self.epoch = self.step
        sigma = error_sigma(c.get("error", 0))
        rng = random.Random(36731 + seed)
        self.rate = {
            e: min(1.0, max(0.001, c["link_p"] * math.exp(rng.gauss(0, sigma)))) for e in g.edges
        }
        self.t2 = max(1.0, 1000 * c["t2_ms"] * math.exp(rng.gauss(0, sigma)))
        self.cal = {}
        self.limit = [c["slots"]] * g.n
        self.bounds = {}
        self.swap_yield = c["swap_p"]
        self.memory_pressure = 0.0

    def operation_feedback(self, success):
        self.swap_yield += self.c["feedback"] * (int(success) - self.swap_yield)

    def pressure_feedback(self, occupied, limits, residence):
        # Congestion is separate from optical loss. An EWMA suppresses bursts.
        ratio = sum(x >= y for x, y in zip(occupied, limits)) / len(limits)
        ratio = max(ratio, min(1.0, residence / self.t2))
        self.memory_pressure += self.c["feedback"] * (ratio - self.memory_pressure)

    def feedback(self, e, success):
        self.rate[e] += self.c["feedback"] * (int(success) - self.rate[e])

    def profile(self, path, threshold):
        c = self.c
        h = path.h
        if h not in self.cal:
            a, b, d = calibration(
                h,
                self.step,
                c["link_p"],
                c["f_mean"],
                c["f_sd"],
                c["swap_p"],
                c["swap_us"],
                c["signal_us"],
                round(self.t2),
                c["calibration_samples"],
                c["purify_us"],
            )
            self.cal[h] = (a, b, d, sum(a) / len(a))
            upper = 1.0 if c["f_sd"] else min(1.0, max(0.25, c["f_mean"]))
            best = _swap_chain([upper] * h, c["swap_us"], self.t2)
            signal = h * c["signal_us"]
            self.bounds[h] = (decay(best, signal, self.t2), decay(1.0, signal, self.t2))
        a, b, d, f = self.cal[h]
        p = sum(self.rate[e] for e in path.links) / h
        time = d * max(0.5, c["link_p"] / max(0.001, p))
        limit = 0.25 + (threshold - 0.25) * math.exp(min(40.0, h * c["signal_us"] / self.t2))
        direct = (len(a) - bisect_left(a, limit)) / len(a)
        rescue = (len(b) - bisect_left(b, limit)) / len(a) if c["purify_rounds"] else 0.0
        sp = (self.swap_yield if self.etp else c["swap_p"]) ** (h - 1)
        y = sp * (direct + (1 - direct) * rescue / 2)
        prob = min(1.0, max(c["confidence_floor"], y * min(1, p / c["link_p"])))
        return Estimate(
            path,
            time,
            prob,
            decay(f, h * c["signal_us"], self.t2),
            h / prob,
            self.step + (h - 1) * c["swap_us"] + h * c["signal_us"],
        )

    def possible(self, q, profile, now):
        """Optimistic bounds for a new attempt starting at a scheduling epoch."""
        path = profile.path
        remaining = q.deadline - now - profile.minimum
        if remaining < 0:
            return False
        if path.h > 1 and (
            not self.c["swap_p"] or any(self.limit[v] < 2 for v in path.nodes[1:-1])
        ):
            return False
        direct, purified = self.bounds[path.h]
        if q.fmin <= direct:
            return True
        # Even a perfect recurrence output must survive the final handoff.
        return (
            self.c["purify_rounds"] > 0
            and min(self.limit[q.src], self.limit[q.dst]) >= 2
            and remaining >= self.c["purify_us"] + path.h * self.c["signal_us"]
            and q.fmin <= purified
        )

    def candidates(self, q, now, failed, remaining=None, previous=()):
        routes = [p for p in self.g.paths(q.src, q.dst) if not failed.intersection(p.links)]
        profiles = [self.profile(p, q.fmin) for p in routes]
        if self.policy == "SP-Rate":
            return sorted(profiles, key=lambda p: p.latency)[:1]
        if self.policy == "FA-Routing":
            return sorted(profiles, key=lambda p: -p.fidelity)[:1]
        if not self.etp:
            return profiles
        result = []
        profiles = [p for p in profiles if self.possible(q, p, now)]
        need = q.n if remaining is None else remaining
        if need <= 0 or not profiles:
            return []
        # The incremental tail for one more opportunity is Pr[X = N-1] y.
        # If no path can complete the contract in a single wave yet, all
        # increments are zero. Break this tie by the shortest positive
        # continuation: the new route supplies the missing successes.
        mass = [1.0] + [0.0] * (need - 1)
        achieved = 0.0
        while profiles and achieved < q.reliability:
            best = None
            best_key = None
            for candidate in profiles:
                discount = self.diversity(candidate, result)
                y = candidate.prob * discount
                if y <= 0:
                    continue
                delta = mass[-1] * candidate.prob
                score = delta * discount / candidate.cost
                key = (score, max(1, need - len(result)) * math.log(y) - math.log(candidate.cost))
                if best is None or key > best_key:
                    best, best_key, probability = candidate, key, y
            if best is None:
                break
            if len(result) < len(previous):
                old = previous[len(result)].path
                incumbent = next((x for x in profiles if x.path == old), None)
                if incumbent is not None and best.path != old:
                    y = incumbent.prob * self.diversity(incumbent, result)
                    if y > 0:
                        tol = 1 + self.c["hysteresis"]
                        inc = mass[-1] * y / incumbent.cost
                        tie = max(1, need-len(result))*math.log(y) - math.log(incumbent.cost)
                        if (inc > 0 and best_key[0] <= tol * inc) or (
                            best_key[0] == 0 and best_key[1] <= tie + math.log(tol)
                        ):
                            best, probability = incumbent, y
            achieved += extend(mass, probability)
            result.append(best)
            profiles.remove(best)
            if self.policy == "SinglePath":
                break
        return result

    def diversity(self, profile, previous):
        risk = max((overlap(profile.path, p.path) for p in previous), default=0.0)
        return 1.0 - self.c["risk_discount"] * risk

    def rates(self, profiles):
        return projected_rates(tuple(profiles), self.c["risk_discount"])

    def envelope(self, q, profiles, remaining, now, pending=()):
        return allocate(remaining, q.reliability, self.rates(profiles), pending,
                        q.deadline - now, q.deadline - q.at)

    def demands(self, q, profiles, n, now, allocation=None):
        loads = defaultdict(float)
        if not profiles or not self.etp or self.policy == "NoAdmission":
            return loads
        if allocation is None:
            allocation = self.envelope(q, profiles, n, now)
        # Eq. 7 distributes the remaining deliveries in proportion to each
        # path's expected contribution to the allocated reliability budget.
        rates = self.rates(profiles)
        weights = [a * y for a, (y, _) in zip(allocation.attempts, rates)]
        total = sum(weights)
        if total <= 0:
            return loads
        for w, p, (y, _) in zip(weights, profiles, rates):
            if not w:
                continue
            expected = n * (w / total) / y
            for e in p.path.links:
                loads[e] += expected
            for v in p.path.nodes[1:-1]:
                loads[v] += 2 * expected * p.latency
            loads[q.src] += expected * p.latency
            loads[q.dst] += expected * p.latency
        return loads

    def admit(self, q, profiles, now, flows):
        if not profiles:
            return False
        if not self.etp or self.policy == "NoAdmission":
            return True
        c = self.c
        if q.mode == "atomic" and q.n > min(self.limit[q.src], self.limit[q.dst]):
            return False
        rates = self.rates(profiles)
        expected = sum(y * int((q.deadline - now) // time) for y, time in rates)
        if expected < q.n * q.reliability:
            return False
        allocation = self.envelope(q, profiles, q.n, now)
        if not allocation.feasible:
            return False
        loads = self.demands(q, profiles, q.n, now, allocation)
        windows = {k: [(q.deadline - now, v)] for k, v in loads.items()}
        for f in flows:
            if not f.plan or f.q.deadline <= now:
                continue
            remaining = max(0, f.remaining - len(f.batch))
            scale = remaining / (f.load_n or f.q.n)
            for k, x in f.loads.items():
                if k in windows:
                    windows[k].append((f.q.deadline - now, x * scale))
        for k, demands in windows.items():
            rate = self.limit[k] if isinstance(k, int) else self.rate[k] / self.step
            if not feasible_load(demands, c["admission_margin"] * rate):
                return False
        return True
