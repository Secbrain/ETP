"""Microsecond simulation clocks with stable ordering at equal timestamps."""
import heapq
import itertools
import math


class Calendar:
    def __init__(self):
        self.now = 0
        self.q = []
        self.ids = itertools.count()

    def at(self, t, fn, *args):
        if not math.isfinite(t):
            raise ValueError("Nonfinite event time")
        if t < self.now:
            raise ValueError("Past event")
        heapq.heappush(self.q, (t, next(self.ids), fn, args))

    def dispatch(self):
        t, _, fn, args = heapq.heappop(self.q)
        self.now = t
        fn(*args)

    def run(self):
        while self.q:
            self.dispatch()


class NetSquidCalendar(Calendar):
    """Run scheduled transitions as a NetSquid protocol, with a nanosecond clock."""

    setup = None
    ns_per_us = 1000

    def run(self):
        try:
            import netsquid as ns
            from netsquid.protocols import Protocol
        except ImportError as exc:
            raise RuntimeError(
                "NetSquid is required for --backend netsquid. See the NetSquid section of README.md."
            ) from exc
        queue = self
        complete = False

        class Transport(Protocol):
            def run(self):
                nonlocal complete
                while queue.q:
                    target = queue.q[0][0] * queue.ns_per_us
                    wait = target - ns.sim_time()
                    if wait > 0:
                        yield self.await_timer(wait)
                    if not math.isclose(ns.sim_time(), target, rel_tol=0, abs_tol=0.01):
                        raise RuntimeError("Unexpected NetSquid clock unit")
                    while queue.q and queue.q[0][0] * queue.ns_per_us == target:
                        queue.dispatch()
                complete = True

        ns.sim_reset()
        if self.setup is not None:
            self.setup()
        protocol = Transport(name="ETP")
        protocol.start()
        ns.sim_run()
        if self.q or not complete:
            raise RuntimeError("NetSquid stopped before completing the event queue")
        if not math.isclose(ns.sim_time(), self.now * self.ns_per_us, rel_tol=0, abs_tol=0.01):
            raise RuntimeError("NetSquid and the transport clock diverged at shutdown")


def calendar(name):
    return {"local": Calendar, "netsquid": NetSquidCalendar, "netsquid-clock": NetSquidCalendar}[
        name
    ]()


def check_clock(name):
    """Check timer units and FIFO order for callbacks inserted during dispatch."""
    clock = calendar(name)
    observed = []

    def record(label):
        observed.append((clock.now, label))
        if label == "first":
            clock.at(clock.now, record, "nested")
            clock.at(clock.now + 1, record, "next")

    clock.at(0, record, "start")
    clock.at(1001, record, "last")
    clock.at(1, record, "first")
    clock.at(1, record, "second")
    clock.run()
    if observed != [
        (0, "start"),
        (1, "first"),
        (1, "second"),
        (1, "nested"),
        (2, "next"),
        (1001, "last"),
    ]:
        raise RuntimeError("Event clock did not preserve callback times and order")
