"""NetSquid density-matrix operations for isolated links and four-qubit circuits."""
from collections import Counter
from dataclasses import dataclass
from io import StringIO
import json
import math


def bell_measure(api, gates, first, second):
    a, b = first
    c, d = second
    api.operate([b, c], gates.CNOT)
    api.operate(b, gates.H)
    phase = int(api.measure(b, gates.Z, discard=True)[0])
    bit = int(api.measure(c, gates.Z, discard=True)[0])
    if bit:
        api.operate(d, gates.X)
    if phase:
        api.operate(d, gates.Z)
    return (a, d), (phase, bit)


def bilateral(api, gates, source, target):
    for control, child in zip(source, target):
        api.operate([control, child], gates.CNOT)
    bits = tuple(int(api.measure(q, gates.Z, discard=True)[0]) for q in target)
    if bits[0] != bits[1]:
        for q in source:
            api.discard(q)
        return None, bits
    return source, bits


def storage_map(dm, identity, elapsed_us, t2_us):
    """Apply the pair-level depolarizing channel in the computational basis."""
    if not math.isfinite(elapsed_us) or elapsed_us < 0:
        raise ValueError("Invalid storage duration")
    if not math.isfinite(t2_us) or t2_us <= 0:
        raise ValueError("Invalid memory lifetime")
    exponent = -elapsed_us / t2_us
    return math.exp(exponent) * dm - math.expm1(exponent) * identity / 4


def runtime():
    try:
        import netsquid as ns
        import numpy as np
        from netsquid.qubits import qubitapi, operators
    except ImportError as exc:
        raise RuntimeError(
            f"NetSquid and its dependencies are required ({exc}). See the NetSquid section of README.md."
        ) from exc
    return ns, np, qubitapi, operators


@dataclass
class State:
    qubits: tuple
    ends: tuple
    updated: int


class Register:
    """Each UID owns a pair until release or a destructive operation."""

    def __init__(self, seed, t2_us):
        if not math.isfinite(t2_us) or t2_us <= 0:
            raise ValueError("Invalid memory lifetime")
        ns, np, self.api, self.gates = runtime()
        ns.set_qstate_formalism(ns.QFormalism.DM)
        ns.set_random_state(seed=int(seed) % (2**32))
        self.np = np
        self.version = str(ns.__version__)
        self.t2 = t2_us
        phi = np.array([1, 0, 0, 1], dtype=complex)
        self.projector = np.outer(phi, phi.conj()) / 2
        self.identity = np.eye(4, dtype=complex)
        self.live = {}
        self.count = Counter()
        self._unbound = {}

    def werner(self, f):
        if not 0 <= f <= 1:
            raise ValueError("Invalid Werner fidelity")
        return f * self.projector + (1 - f) / 3 * (self.identity - self.projector)

    def assign(self, qubits, dm):
        self.api.assign_qstate(list(qubits), dm)

    def density(self, state):
        dm = self.np.asarray(self.api.reduced_dm(list(state.qubits)), dtype=complex)
        if dm.shape != (4, 4) or not self.np.isfinite(dm).all():
            raise ArithmeticError("Invalid two-qubit density matrix")
        return dm

    def fidelity(self, state):
        dm = self.density(state)
        value = self.np.trace(self.projector @ dm)
        if (
            abs(self.np.trace(dm) - 1) > 1e-8
            or abs(value.imag) > 1e-8
            or not -1e-8 <= value.real <= 1 + 1e-8
        ):
            raise ArithmeticError("Nonphysical density matrix")
        return max(0.0, min(1.0, float(value.real)))

    def add(self, uid, state):
        if uid in self.live:
            raise ValueError("Duplicate quantum pair")
        if len(state.ends) != 2 or state.ends[0] == state.ends[1]:
            raise ValueError("Two distinct endpoints required")
        if not math.isfinite(state.updated) or state.updated < 0:
            raise ValueError("Invalid quantum timestamp")
        if len(state.qubits) != 2 or state.qubits[0] is state.qubits[1]:
            raise ValueError("Two distinct qubits required")
        if any(self._unbound.get(id(q)) is not q for q in state.qubits):
            raise ValueError("Qubit unavailable for registration")
        for q in state.qubits:
            del self._unbound[id(q)]
        self.live[uid] = state
        self.count["peak_pairs"] = max(len(self.live), self.count["peak_pairs"])

    def generate(self, uid, f, ends, now):
        if uid in self.live:
            raise ValueError("Duplicate quantum pair")
        if not math.isfinite(now) or now < 0:
            raise ValueError("Invalid quantum timestamp")
        if len(ends) != 2 or ends[0] == ends[1]:
            raise ValueError("Two distinct endpoints required")
        dm = self.werner(f)
        qubits = tuple(self.api.create_qubits(2, no_state=True))
        self._unbound.update((id(q), q) for q in qubits)
        self.assign(qubits, dm)
        self.add(uid, State(qubits, ends, now))
        self.count["generated"] += 1

    def advance(self, uid, now):
        state = self.live[uid]
        elapsed = now - state.updated
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Time reversal in quantum register")
        if elapsed:
            dm = storage_map(self.density(state), self.identity, elapsed, self.t2)
            self.assign(state.qubits, dm)
            state.updated = now
            self.count["memory_maps"] += 1
        return state

    def read(self, uid, now):
        return self.fidelity(self.advance(uid, now))

    def _detach(self, uid):
        """Retain ownership across a destructive circuit and its output handoff."""
        state = self.live.pop(uid)
        self._unbound.update((id(q), q) for q in state.qubits)
        return state

    def operate(self, qubits, gate):
        self.api.operate(qubits, gate)

    def measure(self, q, observable, discard):
        result = self.api.measure(q, observable, discard=discard)
        if discard:
            del self._unbound[id(q)]
        return result

    def discard(self, q):
        if getattr(q, "qstate", True) is not None:
            self.api.discard(q)
        del self._unbound[id(q)]

    def inputs(self, a, b, now, *, swapping):
        if a == b:
            raise ValueError("Two distinct input pairs required")
        x, y = self.live[a], self.live[b]
        if not math.isfinite(now) or now < max(x.updated, y.updated):
            raise ValueError("Time reversal in quantum register")
        if swapping:
            if x.ends[1] != y.ends[0] or x.ends[0] == y.ends[1]:
                raise ValueError("Bell measurement requires a shared repeater and distinct ends")
        elif x.ends != y.ends:
            raise ValueError("Purification endpoints differ")
        self.advance(a, now)
        self.advance(b, now)
        return self._detach(a), self._detach(b)

    def swap(self, a, b, now):
        x, y = self.inputs(a, b, now, swapping=True)
        keep, bits = bell_measure(self, self.gates, x.qubits, y.qubits)
        self.count["bell_measurements"] += 1
        return State(keep, (x.ends[0], y.ends[1]), now), bits

    def purify(self, a, b, now):
        x, y = self.inputs(a, b, now, swapping=False)
        keep, bits = bilateral(self, self.gates, x.qubits, y.qubits)
        self.count["bilateral_trials"] += 1
        if keep is None:
            return None, bits
        state = State(keep, x.ends, now)
        self.assign(keep, self.werner(self.fidelity(state)))
        self.count["twirls"] += 1
        return state, bits

    def release(self, uid):
        for q in self._detach(uid).qubits:
            self.discard(q)

    def close(self):
        for uid in list(self.live):
            self._detach(uid)
        failure = None
        for q in list(self._unbound.values()):
            try:
                self.discard(q)
            except Exception as exc:
                failure = failure or exc
        if failure is not None:
            raise RuntimeError("Failed to release quantum register") from failure

    def metrics(self):
        if self._unbound:
            raise RuntimeError("Incomplete quantum state handoff")
        return {
            "dm_" + name: self.count[name]
            for name in (
                "peak_pairs",
                "generated",
                "memory_maps",
                "bell_measurements",
                "recurrences_started",
                "recurrences_cancelled",
                "bilateral_trials",
                "twirls",
            )
        }


def check_counters(row):
    """Check full-lifetime recurrence accounting, including work cancelled in flight."""
    for key, value in row.items():
        if key.startswith("dm_") and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid operation count for {key}")
    started = row["dm_recurrences_started"]
    cancelled = row["dm_recurrences_cancelled"]
    measured = row["dm_bilateral_trials"]
    if started != measured + cancelled:
        raise ValueError("Unaccounted recurrence")
    if started < row["purifications"] or row["dm_generated"] < row["elementary"]:
        raise ValueError("Incomplete NetSquid operation counts")
    if not 0 <= row["purified"] <= row["dm_twirls"] <= measured:
        raise ValueError("Inconsistent purification outcomes")
    # A Bell circuit consumes one net pair. Each started recurrence reserves
    # two inputs and returns at most one pair, including cancellation on drain.
    consumed = row.get("dm_bell_measurements", 0) + 2 * started - row["dm_twirls"]
    if row["dm_generated"] < consumed + row.get("raw", 0):
        raise ValueError("Insufficient pairs for quantum operations and deliveries")
    if "dm_peak_pairs" in row:
        generated, peak = row["dm_generated"], row["dm_peak_pairs"]
        if peak > generated or (generated and peak == 0):
            raise ValueError("Inconsistent peak register size")


def _cancel_probe(c, policy, backend, request, operation, early):
    """Schedule a cancellation relative to actual gate dispatch or completion."""
    from .model import decay, purify
    from .simulation import Simulation

    class Probe(Simulation):
        started = None
        measured = None

        def event(self, kind, f=None, **payload):
            super().event(kind, f, **payload)
            if kind == "ISSUE" and payload.get("op") == operation and self.started is None:
                self.started = self.now
                if early:
                    self.clock.at(self.now + 1, self.cancel, 0)
            if kind == "OP-RESULT" and payload.get("operation") == operation:
                self.measured = self.now
                if not early:
                    self.clock.at(self.now, self.cancel, 0)

    sim = Probe(c, policy, 11001, backend, [request], trace=StringIO())
    row = sim.run()
    if (
        row["cancelled"] != 1
        or sim.started is None
        or early != (sim.measured is None)
        or (not early and sim.measured < sim.started + c[operation + "_us"])
    ):
        raise RuntimeError(f"Incorrect {operation} cancellation timing")
    if operation == "purify" and not early:
        if sim.measured != sim.started + c["purify_us"] + c["signal_us"]:
            raise RuntimeError("Incorrect one-hop recurrence latency")
        events = [json.loads(line) for line in sim.trace.getvalue().splitlines()]
        pairs = {event["pair"]: event for event in events if event["event"] == "PAIR"}
        retained = [pair for pair in pairs.values() if pair["parents"]]
        if len(retained) != row["purified"]:
            raise RuntimeError("Missing or unexpected recurrence output")
        for output in retained:
            inputs = [pairs[uid] for uid in output["parents"]]
            xi, xj = [
                decay(q["F"], sim.measured - q["us"], c["t2_ms"] * 1000) for q in inputs
            ]
            if not math.isclose(output["F"], purify(xi, xj)[1], rel_tol=0, abs_tol=1e-8):
                raise RuntimeError("Recurrence did not age both inputs to the measurement")
    return row


def check_transport(c, backend):
    """Cancel the same flow during a recurrence and just after its measurement."""
    from .model import Request

    settings = dict(c, link_hz=2000, signal_us=250, purify_us=20, f_mean=0.90)
    pair = Request(0, 1, 0, 2, 0.91, 16000, 0.90)
    rows = [
        _cancel_probe(settings, "ETP", backend, pair, "purify", early)
        for early in (True, False)
    ]
    if any(row["purifications"] != 1 for row in rows):
        raise RuntimeError("Recurrence cancellation probe failed")
    if backend == "netsquid":
        if [r["dm_recurrences_cancelled"] for r in rows] != [1, 0] or [
            r["dm_bilateral_trials"] for r in rows
        ] != [0, 1]:
            raise RuntimeError("Incorrect recurrence lifecycle")
    return rows


def check_contracts(c, backend):
    """Run competing two-pair contracts with deterministic two-hop links."""
    from .model import Request
    from .simulation import Simulation

    requests = [
        Request(0, 0, 2, 2, 0.80, 18000, 0.90),
        Request(0, 2, 0, 2, 0.80, 18000, 0.90, tenant="B", mode="atomic"),
    ]
    # A gate slower than one link period forces contention at the shared repeater.
    settings = dict(c, swap_us=750)
    trace = StringIO()
    sim = Simulation(settings, "ETP", 11001, backend, requests, trace=trace)
    row = sim.run()
    if row["completed"] != 2 or row["qualified"] != 4 or row["swaps"] < 4:
        raise RuntimeError("Incomplete bidirectional ETP transfers")
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    issued = [e["us"] for e in events if e["event"] == "ISSUE" and e["op"] == "swap"]
    if len(issued) < 4 or any(b - a < settings["swap_us"] for a, b in zip(issued, issued[1:])):
        raise RuntimeError("Overlapping swaps at one repeater")
    handoffs = [
        (e["flow"], e["us"], e["F"]) for e in events if e["event"] == "PAIR-READY"
    ]
    if (
        len(handoffs) != 4
        or len({t for f, t, _ in handoffs if f == 1}) != 1
        or any(t > requests[f].deadline or x < requests[f].fmin for f, t, x in handoffs)
    ):
        raise RuntimeError("Incorrect atomic or streaming handoff")
    if backend == "netsquid":
        if row["dm_bell_measurements"] < 4 or not row["dm_memory_maps"]:
            raise RuntimeError("Missing ETP native operations")
        if sim.quantum.live or sim.quantum._unbound:
            raise RuntimeError("ETP transfer leaked a qubit")
    return handoffs


def check_abort(c, backend):
    """Release both successfully heralded inputs before the first gate completes."""
    from .model import Request

    request = Request(0, 2, 0, 1, 0.80, 18000, 0.90)
    row = _cancel_probe(c, "ETP", backend, request, "swap", early=True)
    if (row["cancelled"], row["elementary"], row["lost_cancel"], row["swaps"]) != (1, 2, 2, 0):
        raise RuntimeError("Gate cancellation leaked or consumed an input")
    if backend == "netsquid" and (row["dm_generated"] != 2 or row["dm_bell_measurements"]):
        raise RuntimeError("Unexpected Bell circuit after cancellation")
    return row


def check_failed_swap(c, backend):
    """Force one failed two-hop swap and check its complete input accounting."""
    from .model import Request
    from .simulation import Simulation

    request = Request(0, 2, 0, 1, 0.80, 1500, 0.90)
    settings = dict(c, swap_p=0)
    row = Simulation(settings, "SP-Rate", 11001, backend, [request]).run()
    if (row["swaps"], row["elementary"], row["lost_swap_fail"], row["qualified"]) != (1, 2, 2, 0):
        raise RuntimeError("Incorrect failed swap accounting")
    if backend == "netsquid" and (row["dm_generated"] != 2 or row["dm_bell_measurements"]):
        raise RuntimeError("Failed herald produced a Bell circuit")
    return row


def _circuit_probe(ns, np):
    from .model import decay, purify, swap

    outcomes = []
    ns.sim_reset()
    r = Register(11001, 100000)

    def check(uid, now, expected):
        actual = r.read(uid, now)
        if not math.isclose(actual, expected, abs_tol=1e-8):
            raise RuntimeError(f"NetSquid circuit returned {actual}, expected {expected}")
        dm = r.density(r.live[uid])
        if not np.allclose(dm, r.werner(expected), atol=1e-8, rtol=0):
            raise RuntimeError("Unexpected density matrix after quantum operation")

    try:
        r.generate(1, 0.93, (0, 1), 0)
        r.generate(2, 0.89, (1, 2), 0)
        a, b = decay(0.93, 1000, r.t2), decay(0.89, 1000, r.t2)
        check(1, 0, 0.93)
        check(1, 300, decay(0.93, 300, r.t2))
        check(1, 1000, a)
        output, bits = r.swap(1, 2, 1000)
        outcomes.append(bits)
        r.add(3, output)
        check(3, 1000, swap(a, b))
        r.release(3)
        kept = 0
        for _ in range(64):
            r.generate(4, 0.81, (0, 2), 0)
            r.generate(5, 0.76, (0, 2), 0)
            r.count["recurrences_started"] += 1
            output, bits = r.purify(4, 5, 0)
            outcomes.append(bits)
            if (output is not None) != (bits[0] == bits[1]):
                raise RuntimeError("Incorrect parity rule")
            if output is not None:
                kept += 1
                r.add(6, output)
                check(6, 0, purify(0.81, 0.76)[1])
                r.release(6)
        check_counters(dict(r.metrics(), elementary=130, purifications=64, purified=kept))
        if r.live or not 0 < kept < 64:
            raise RuntimeError("Expected both purification outcomes and an empty register")
    finally:
        r.close()

    return r.version, r.metrics(), kept, outcomes


def preflight():
    from .backend import check_clock
    from .model import config, Request
    from .simulation import Simulation

    ns, np, _, _ = runtime()
    check_clock("netsquid-clock")
    version, counts, kept, bits = _circuit_probe(ns, np)
    if _circuit_probe(ns, np) != (version, counts, kept, bits):
        raise RuntimeError("Seeded quantum measurement replay failed")
    c = dict(
        config(),
        topology="chain9",
        warmup_ms=0,
        duration_ms=20,
        calibration_samples=16,
        link_p=1,
        swap_p=1,
        f_sd=0,
    )
    requests = [Request(0, 2, 0, 1, 0.60, 18000, 0.90)]

    def run():
        return Simulation(c, "SP-Rate", 11001, "netsquid", requests).run()

    if (
        Simulation(c, "SP-Rate", 11001, "netsquid-clock", requests).run()
        != Simulation(c, "SP-Rate", 11001, "local", requests).run()
    ):
        raise RuntimeError("Event-clock replay differs from the analytic baseline")
    check_transport(c, "netsquid")
    check_abort(c, "netsquid")
    check_failed_swap(c, "netsquid")
    reference = check_contracts(c, "local")
    for backend in ("netsquid-clock", "netsquid"):
        observed = check_contracts(c, backend)
        if len(reference) != len(observed) or any(
            a[:2] != b[:2] or not math.isclose(a[2], b[2], rel_tol=0, abs_tol=1e-8)
            for a, b in zip(reference, observed)
        ):
            raise RuntimeError(f"{backend}: ETP handoff timestamps or fidelities differ")
    result = run()
    if result["qualified"] != 1 or not result["dm_bell_measurements"] or run() != result:
        raise RuntimeError("End-to-end NetSquid replay failed")
    return dict(
        netsquid=version,
        numpy=np.__version__,
        formalism="DM",
        clock="ns",
        cancellation_checked=True,
        gate_abort_checked=True,
        failed_swap_checked=True,
        etp_handoffs=len(reference),
        circuit_replays=2,
        clock_checked=True,
        purification_accepted=kept,
        trials=64,
        qualified=result["qualified"],
        **counts,
    )


if __name__ == "__main__":
    try:
        print(json.dumps(preflight(), indent=2))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
