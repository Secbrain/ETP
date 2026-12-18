"""Enumerate pure Bell components and Z outcomes independently of NetSquid."""
from itertools import product
from unittest.mock import Mock, patch
import math
import unittest

from etp.model import config, decay, purify, swap
from etp.quantum import (
    Register,
    State,
    bell_measure,
    bilateral,
    check_abort,
    check_contracts,
    check_failed_swap,
)
from etp.simulation import Simulation


def bell(label):
    basis = [0.0] * 4
    bit, phase = label % 2, label // 2
    basis[bit] = math.sqrt(0.5)
    basis[3 ^ bit] = (-1) ** phase * math.sqrt(0.5)
    return basis


class Branch:
    """Keep amplitudes unnormalized so their squared norm gives branch probability."""

    CNOT, H, X, Z = range(4)

    def __init__(self, a, b, bits):
        self.vector = [x * y for x in bell(a) for y in bell(b)]
        self.bits = iter(bits)
        self.discarded = set()

    def operate(self, qubits, gate):
        old = self.vector
        if gate == self.CNOT:
            control, target = [8 >> i for i in qubits]
            self.vector = [old[i ^ target if i & control else i] for i in range(16)]
            return
        bit = 8 >> qubits
        if gate == self.X:
            self.vector = [old[i ^ bit] for i in range(16)]
        elif gate == self.Z:
            self.vector = [-v if i & bit else v for i, v in enumerate(old)]
        elif gate == self.H:
            self.vector = [
                (old[i ^ bit] + (-v if i & bit else v)) / math.sqrt(2) for i, v in enumerate(old)
            ]
        else:
            raise ValueError(gate)

    def discard(self, q):
        if q in self.discarded:
            raise ValueError("Repeated discard")
        self.discarded.add(q)

    def measure(self, q, observable, discard):
        if observable != self.Z or not discard:
            raise ValueError("Expected destructive Z measurement")
        value = next(self.bits)
        self.vector = [v if bool(i & (8 >> q)) == value else 0.0 for i, v in enumerate(self.vector)]
        self.discard(q)
        return value, None

    def overlap(self, keep):
        mask = sum(8 >> q for q in keep)
        return sum(
            (self.vector[i] + self.vector[i | mask]) ** 2 / 2 for i in range(16) if not i & mask
        )


def probabilities(f):
    return [f] + [(1 - f) / 3] * 3


def enumerate_circuit(circuit, x, y):
    outcomes = {}
    for bits in product((0, 1), repeat=2):
        p = good = 0.0
        for a, b in product(range(4), repeat=2):
            weight = probabilities(x)[a] * probabilities(y)[b]
            branch = Branch(a, b, bits)
            keep, observed = circuit(branch, branch, (0, 1), (2, 3))
            if observed != bits or set(keep or ()) != set(range(4)) - branch.discarded:
                raise ValueError("Incorrect survivor set or measurement bits")
            p += weight * sum(v * v for v in branch.vector)
            if keep is not None:
                good += weight * branch.overlap(keep)
        outcomes[bits] = (p, good)
    return outcomes


class Circuits(unittest.TestCase):
    @staticmethod
    def deterministic_chain():
        return dict(
            config(),
            topology="chain9",
            warmup_ms=0,
            duration_ms=20,
            calibration_samples=16,
            link_p=1,
            swap_p=1,
            f_sd=0,
        )

    def test_bell_measurement_all_corrections(self):
        for x, y in [(1, 1), (0.25, 0.81), (0.93, 0.89)]:
            for p, good in enumerate_circuit(bell_measure, x, y).values():
                self.assertAlmostEqual(p, 0.25)
                self.assertAlmostEqual(good / p, swap(x, y))

    def test_recurrence_all_branches(self):
        for x, y in [(1, 1), (0.25, 0.81), (0.93, 0.89)]:
            keep, fidelity = purify(x, y)
            for bits, (p, good) in enumerate_circuit(bilateral, x, y).items():
                if bits[0] == bits[1]:
                    self.assertAlmostEqual(p, keep / 2)
                    self.assertAlmostEqual(good / p, fidelity)
                else:
                    self.assertAlmostEqual(p, (1 - keep) / 2)
                    self.assertEqual(good, 0)

    def test_recurrence_accounting(self):
        from etp.quantum import check_counters, check_transport

        c = self.deterministic_chain()
        before, after = check_transport(c, "local")
        self.assertEqual(before["purified"], 0)
        for i, row in enumerate((before, after)):
            counts = dict(
                row,
                dm_recurrences_started=1,
                dm_recurrences_cancelled=1 - i,
                dm_bilateral_trials=i,
                dm_twirls=row["purified"],
                dm_generated=row["elementary"],
            )
            check_counters(counts)
            with self.assertRaises(ValueError):
                check_counters(dict(counts, dm_recurrences_cancelled=2))

    def test_cancel_during_swap_releases_both_inputs(self):
        row = check_abort(self.deterministic_chain(), "local")
        self.assertEqual(row["wasted"], 2)
        self.assertEqual(row["raw"], 0)
        self.assertEqual(row["qualified"], 0)

    def test_failed_herald_consumes_both_inputs(self):
        row = check_failed_swap(self.deterministic_chain(), "local")
        self.assertEqual(row["deadline"], 1)
        self.assertEqual(row["raw"], 0)
        self.assertEqual(row["wasted"], 2)

    def test_contention_atomic_and_streaming_handoffs(self):
        c = self.deterministic_chain()
        events = check_contracts(c, "local")
        stream = [(t, x) for flow, t, x in events if flow == 0]
        batch = [(t, x) for flow, t, x in events if flow == 1]
        self.assertEqual((len(stream), len(batch)), (2, 2))
        self.assertLess(stream[0][0], stream[1][0])
        self.assertEqual(batch[0][0], batch[1][0])
        self.assertLess(batch[0][1], batch[1][1])
        lifetime = c["t2_ms"] * 1000
        link = decay(c["f_mean"], 750, lifetime)
        best = decay(swap(link, link), 2 * c["signal_us"], lifetime)
        self.assertLessEqual(max(x for _, _, x in events), best + 1e-10)

    def test_register_invalid_times_leave_live_states_untouched(self):
        r = Register.__new__(Register)
        r.api = Mock()
        r.live = {
            1: State((object(), object()), (0, 1), 0),
            2: State((object(), object()), (1, 2), 0),
        }
        for bad in (math.nan, math.inf, -1):
            with self.assertRaises(ValueError):
                r.generate(3, 0.9, (2, 3), bad)
            with self.assertRaises(ValueError):
                r.swap(1, 2, bad)
            with self.assertRaises(ValueError):
                r.read(1, bad)
        self.assertEqual(set(r.live), {1, 2})
        self.assertFalse(r.api.mock_calls)

    def test_quantum_backend_required(self):
        with patch.dict("sys.modules", {"netsquid": None}):
            with self.assertRaisesRegex(RuntimeError, "NetSquid"):
                Simulation(config(), "ETP", 1, "netsquid", []).run()
