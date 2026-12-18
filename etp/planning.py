"""Contract-level reliability estimates for deadline-constrained path attempts."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heapreplace
import math
from statistics import NormalDist

try:
    from math import sumprod
except ImportError:
    from operator import mul

    def sumprod(x, y):
        return math.fsum(map(mul, x, y))



@dataclass(frozen=True)
class Allocation:
    attempts: tuple[int, ...]
    total: int
    _probability: float | tuple
    feasible: bool
    duration: float

    @property
    def probability(self):
        # A rigorous bound may already establish infeasibility. In that case
        # evaluate the exact probability only for queries and event traces.
        if isinstance(self._probability, tuple):
            return _by_deadline(*self._probability, self.attempts)
        return self._probability


def extend(mass, p):
    """Append one Bernoulli trial and return the newly completed mass."""
    extra = mass[-1] * p
    miss = 1.0 - p
    for k in range(len(mass) - 1, 0, -1):
        mass[k] = miss * mass[k] + p * mass[k - 1]
    mass[0] *= miss
    return extra


def reach(n, probabilities):
    if n <= 0:
        return 1.0
    if isinstance(probabilities, (tuple, list)) and len(probabilities) < n:
        return 0.0
    mass = [1.0] + [0.0] * (n - 1)
    return min(1.0, math.fsum(extend(mass, p) for p in probabilities))


def _counts_at(rates, until):
    def count(time):
        k = int(until / time)
        if (k + 1) * time <= until:
            return k + 1
        return k - 1 if k * time > until else k

    return tuple(count(time) for _, time in rates)


@lru_cache(8192)
def _block(count, p, n):
    """Binomial coefficients below n and the positive upper tail at n."""
    if p == 1.0:
        return (0.0,) * min(n, count) + (1.0,) * (count < n), float(count >= n)
    if p == 0.0:
        return (1.0,), 0.0
    q = 1.0 - p
    odds = p / q
    stop = min(n - 1, count)
    first = q ** count
    if first < 1e-200:
        # Anchor at the mode or right boundary, whichever comes first.
        anchor = min(int((count + 1) * p), stop)
        value = math.exp(math.log(math.comb(count, anchor)) +
                         anchor * math.log(p) + (count - anchor) * math.log1p(-p))
        block = [0.0] * (anchor + 1)
        block[anchor] = value
        for i in range(anchor, 0, -1):
            block[i - 1] = block[i] * i / ((count + 1 - i) * odds)
    else:
        block = [first]
        anchor = 0
    for i in range(anchor + 1, stop + 1):
        block.append(block[-1] * odds * (count + 1 - i) / i)
    if count < n:
        tail = 0.0
    elif count * p >= n:
        tail = 1.0 - math.fsum(block)
    else:
        # Sum from n upward. In this branch the terms decrease monotonically.
        tail = 0.0
        value = block[-1]
        for i in range(n, count + 1):
            value *= odds * (count + 1 - i) / i
            if tail + value == tail:
                break
            tail += value
    return tuple(block), tail


def _distribution(n, rates, pending, counts):
    """Truncated Poisson-binomial convolution with an absorbing success bin."""
    mass = [1.0] + [0.0] * (n - 1)
    done = sum(extend(mass, p) for p in pending)
    used = min(n, len(pending) + 1)
    for (p, _), count in zip(rates, counts):
        if not count or p == 0:
            continue
        if count <= 3:
            for _ in range(count):
                done += extend(mass, p)
            used = min(n, used + count)
            continue
        block, tail = _block(count, p, n)
        size = len(block)
        if used == 1:
            done += mass[0] * tail
            mass[:size] = [x * mass[0] for x in block]
            used = size
            continue
        # Crossing probability P[X + Y >= n] without subtracting from 1.
        crossing = [tail]
        for i in range(n - 1, n - used, -1):
            if i < size:
                tail += block[i]
            crossing.append(tail)
        done += sumprod(mass[:used], crossing)
        new = [0.0] * n
        stop = min(n, used + size - 1)
        for j in range(stop):
            start = max(0, j + 1 - size)
            end = min(j + 1, used)
            new[j] = sumprod(mass[start:end], block[j+1-end:j+1-start][::-1])
        mass, used = new, stop
    return mass, min(1.0, done)


@lru_cache(4096)
def _by_deadline(n, rates, pending, counts):
    if sum(counts) + len(pending) < n:
        return 0.0
    return _distribution(n, rates, pending, counts)[1]


@lru_cache(4096)
def _z(target):
    return NormalDist().inv_cdf(target)


def _start_time(n, target, rates, pending, limit):
    """Predict a search start only. Every prefix is checked by the exact law."""
    mean = sum(p / t for p, t in rates)
    if mean <= 0:
        return 0
    variance = sum(p * (1 - p) / t for p, t in rates)
    offset = n - 0.5 - sum(pending)
    pending_var = sum(p * (1 - p) for p in pending)
    z = _z(target)
    if z <= 0:
        return 0
    # Solve mean * t - z * sqrt(pending_var + variance * t) = offset.
    b = 2 * mean * offset + z * z * variance
    disc = b * b - 4 * mean * mean * (offset * offset - z * z * pending_var)
    return min(limit, max(0.0, (b + math.sqrt(max(disc, 0))) / (2 * mean * mean)))


@lru_cache(8192)
def _first_prefix(n, target, rates, pending, limit):
    """Smallest prefix in predicted completion order satisfying the contract."""
    attempts = [0] * len(rates)
    if n <= 0:
        return Allocation(tuple(attempts), 0, 1.0, True, 0)
    mass = [1.0] + [0.0] * (n - 1)
    done = sum(extend(mass, p) for p in pending)
    if done >= target or not rates:
        return Allocation(tuple(attempts), 0, min(done, 1.0), done >= target, 0)
    if n >= 10 or (n > 1 and max(p for p, _ in rates) < 0.1):
        start = _start_time(n, target, rates, pending, limit)
        step = max(time for _, time in rates)
        while start > 0:
            initial = _counts_at(rates, start)
            before, tail = _distribution(n, rates, pending, initial)
            if tail < target:
                mass, done, attempts = before, tail, list(initial)
                break
            start -= step
            step *= 2
    queue = [((attempts[i] + 1) * time, i) for i, (_, time) in enumerate(rates)]
    heapify(queue)
    duration = max(k * t for k, (_, t) in zip(attempts, rates))
    total = sum(attempts)
    while done < target and queue[0][0] <= limit:
        duration, i = queue[0]
        p, time = rates[i]
        attempts[i] += 1
        total += 1
        done += extend(mass, p)
        heapreplace(queue, ((attempts[i] + 1) * time, i))
    return Allocation(tuple(attempts), total, min(done, 1.0), done >= target, duration)


def allocate(n, target, rates, pending, slack, lifetime):
    """In-flight attempts cost no new slots. They contribute to the same tail."""
    rates = tuple(rates)
    pending = tuple(pending)
    slack = max(0, slack)
    if n <= 0 or not rates:
        return _first_prefix(n, target, rates, pending, slack)
    counts = _counts_at(rates, slack)
    expected = sum(pending) + sum(p * k for (p, _), k in zip(rates, counts))
    # Markov's inequality rules out a feasible prefix before the deadline.
    if expected >= n * target:
        answer = _first_prefix(n, target, rates, pending, max(slack, lifetime))
        if answer.duration <= slack and answer.feasible:
            return answer
    # With nonnegative Bernoulli increments every prefix ending no later
    # than the deadline is infeasible, even when all opportunities are used.
    duration = max((k * t for k, (_, t) in zip(counts, rates)), default=0)
    return Allocation(counts, sum(counts), (n, rates, pending), False, duration)
