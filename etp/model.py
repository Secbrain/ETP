"""Contract, topology, offered traffic and Werner-pair physics."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from heapq import heappop, heappush
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGIES = ("chain9", "grid9", "mesh25", "geo50", "isp40")
POLICIES = (
    "SP-Rate",
    "FA-Routing",
    "MP-Routing",
    "ETP-NoFair",
    "ETP",
    "NoAdmission",
    "SinglePath",
    "StaticRetry",
    "AlwaysPurify",
    "NoAge",
)
TENANTS = "ABC"


@dataclass(frozen=True)
class Request:
    at: int
    src: int
    dst: int
    n: int
    fmin: float
    deadline: int
    reliability: float
    tenant: str = "A"
    mode: str = "streaming"
    weight: float = 1.0

    def __post_init__(self):
        if not (
            all(type(v) is int for v in (self.at, self.src, self.dst, self.n, self.deadline))
            and all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (self.fmin, self.reliability, self.weight)
            )
            and 0 <= self.at < self.deadline
            and min(self.src, self.dst) >= 0
            and self.src != self.dst
            and self.n > 0
            and 0.25 <= self.fmin <= 1
            and 0 < self.reliability < 1
            and self.weight > 0
            and self.mode in ("streaming", "atomic")
            and self.tenant in tuple(TENANTS)
        ):
            raise ValueError(f"Invalid contract {self}")


def config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf8"))


def decay(f, age_us, t2_us):
    return 0.25 + (f - 0.25) * math.exp(-age_us / t2_us)


def swap(a, b):
    return a * b + (1 - a) * (1 - b) / 3


def purify(a, b):
    """One ideal bilateral recurrence step with twirling."""
    u, v = (1 - a) / 3, (1 - b) / 3
    keep = (a + u) * (b + v) + 4 * u * v
    return keep, (a * b + u * v) / keep


def jain(x):
    norm = sum(y * y for y in x)
    return sum(x) ** 2 / (len(x) * norm) if norm else None


def edge(u, v):
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class Route:
    nodes: tuple
    links: tuple
    risk: frozenset

    @classmethod
    def make(cls, nodes):
        links = tuple(edge(a, b) for a, b in zip(nodes, nodes[1:]))
        return cls(tuple(nodes), links, frozenset((*links, *nodes[1:-1])))

    @property
    def h(self):
        return len(self.links)


def shortest(adj, s, d, weights):
    q = [(0, (s,))]
    seen = set()
    while q:
        cost, path = heappop(q)
        v = path[-1]
        if v in seen:
            continue
        if v == d:
            return Route.make(path)
        seen.add(v)
        for u in adj[v]:
            if u not in seen:
                heappush(q, (cost + weights.get(edge(u, v), 1), path + (u,)))
    raise ValueError("Disconnected graph")


class Network:
    def __init__(self, n, links, k):
        self.n = n
        self.edges = tuple(sorted(set(edge(u, v) for u, v in links)))
        a = [[] for _ in range(n)]
        for u, v in self.edges:
            a[u].append(v)
            a[v].append(u)
        self.adj = tuple(tuple(sorted(neighbors)) for neighbors in a)
        if not all(self.adj):
            raise ValueError("Isolated node")
        self.k = k
        self.cache = {}
        # Uniform endpoint demand over deterministic shortest routes.
        costs = dict.fromkeys(self.edges, 0.0)
        for s in range(n):
            parent = {s: None}
            order = [s]
            for v in order:
                for u in self.adj[v]:
                    if u not in parent:
                        parent[u] = v
                        order.append(u)
            if len(order) != n:
                raise ValueError("Disconnected graph")
            for d in range(n):
                v = d
                while v != s:
                    costs[edge(v, parent[v])] += 1
                    v = parent[v]
        self.util = {e: c / (n * (n - 1)) for e, c in costs.items()}

    @lru_cache(maxsize=64)
    def failure_target(self, fault):
        """Select a common target using the same uniform demand as offered load."""
        if fault == "memory":
            return max(
                range(self.n), key=lambda v: math.fsum(self.util[e] for e in self.edges if v in e)
            )
        if fault != "link":
            raise ValueError("Unknown fault")
        # Compare demand per crossing link over all nontrivial hop-distance balls.
        best, weight, size = None, 0, 1
        for root in range(self.n):
            side = {root}
            while len(side) < self.n:
                cut = tuple((u, v) for u, v in self.edges if (u in side) != (v in side))
                demand = len(side) * (self.n - len(side))
                if demand * size > weight * len(cut):
                    best, weight, size = cut, demand, len(cut)
                side.update(v for e in cut for v in e)
        return best

    def paths(self, s, d):
        if (s, d) not in self.cache:
            weights = {}
            out = []
            for _ in range(self.k * 2):
                r = shortest(self.adj, s, d, weights)
                if r not in out:
                    out.append(r)
                if len(out) >= self.k:
                    break
                for e in r.links:
                    weights[e] = weights.get(e, 1) + 2
            self.cache[s, d] = tuple(out)
        return self.cache[s, d]

    def capacity(self, c):
        return c["link_hz"] * c["link_p"] / max(self.util.values())


@lru_cache(None)
def topology(name, seed, radius, k):
    rng = random.Random(seed)
    if name == "chain9":
        return Network(9, [(i, i + 1) for i in range(8)], k)
    if name in ("grid9", "mesh25"):
        w = 3 if name == "grid9" else 5
        return Network(
            w * w,
            [
                (i, i + step)
                for i in range(w * w)
                for step in (1, w)
                if (step == 1 and i % w < w - 1) or (step == w and i + step < w * w)
            ],
            k,
        )
    if name == "isp40":
        # Five access rings, two gateways in each, and a sparse backbone.
        edges = [(8 * g + i, 8 * g + (i + 1) % 8) for g in range(5) for i in range(8)]
        edges += [(8 * g, 8 * ((g + 1) % 5)) for g in range(5)]
        edges += [(4, 20), (12, 28), (20, 36)] + [(8 * g + 1, 8 * g + 5) for g in range(5)]
        return Network(40, edges, k)
    if name.startswith("geo"):
        n = int(name[3:])
        for _ in range(1000):
            xy = [(rng.random(), rng.random()) for i in range(n)]
            edges = [
                (i, j) for i in range(n) for j in range(i) if math.dist(xy[i], xy[j]) <= radius
            ]
            try:
                return Network(n, edges, k)
            except ValueError:
                pass
        raise ValueError("Choose a larger geometric radius")
    raise ValueError(name)


def network(c):
    return topology(c.get("topology", "geo50"), c["topology_seed"], c["radius"], c["paths"])


def workload(c, seed):
    net = network(c)
    rng = random.Random(seed)
    fair = c.get("tenant", "all")
    avg = 12.333333333333334 if fair != "all" else 18.0
    rate = net.capacity(c) * c["load"] / avg
    if rate <= 0:
        raise ValueError("Load must be positive")
    at = 0.0
    result = []
    while True:
        at += rng.expovariate(rate) * 1e6
        if at >= (c["warmup_ms"] + c["duration_ms"]) * 1000:
            break
        s, d = rng.sample(range(net.n), 2)
        tenant = rng.choice("ABC" if fair != "all" else "AABBC")
        small = tenant == "A"
        n = (
            rng.randint(1, 4)
            if small
            else rng.randint(16, 64)
            if tenant == "B"
            else rng.randint(1, 9)
        )
        f = rng.uniform(0.93, 0.95) if tenant == "C" else rng.uniform(0.8, 0.93)
        ttl = (
            rng.randint(20000, 80000)
            if small
            else rng.randint(500000, 2000000)
            if tenant == "B"
            else rng.randint(80000, 500000)
        )
        if fair != "all":
            n = {"A": 1, "B": 32, "C": 4}[tenant]
        request = Request(
            int(at),
            s,
            d,
            n,
            c.get("fmin", f),
            int(at) + ttl,
            c.get("reliability", rng.uniform(0.90, 0.999)),
            tenant,
        )
        if fair in ("all", "mixed", tenant):
            result.append(request)
    return result


def write_workload(path, requests):
    with Path(path).open("w", encoding="utf8", newline="\n") as f:
        for q in requests:
            f.write(json.dumps(asdict(q), separators=(",", ":")) + "\n")


def load_workload(path):
    with Path(path).open(encoding="utf8") as f:
        return [Request(**json.loads(s)) for s in f if s.strip()]


def trace_id(requests):
    return hashlib.sha256(repr(requests).encode()).hexdigest()
