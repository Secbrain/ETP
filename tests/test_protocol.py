import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from etp.backend import Calendar
from etp.control import (
    budget,
    completion,
    debt_update,
    feasible_load,
    overlap,
    score,
    use_purification,
    error_sigma,
)
from etp.model import (
    config,
    decay,
    swap,
    purify,
    Request,
    Route,
    network,
    workload,
    jain,
    write_workload,
    load_workload,
    TOPOLOGIES,
)
from etp.campaign import design, estimate
from etp.simulation import Simulation
from etp.scale import dispatch, stream, TELEMETRY


class Models(unittest.TestCase):
    def test_storage(self):
        self.assertEqual(decay(0.91, 0, 1), 0.91)
        self.assertAlmostEqual(decay(0.91, 1, 1), 0.25 + 0.66 / math.e)
        self.assertAlmostEqual(decay(0.80, 1e6, 1), 0.25)

    def test_werner_recurrence(self):
        self.assertEqual(purify(1, 1), (1, 1))
        self.assertAlmostEqual(purify(0.5, 0.5)[1], 0.5)
        self.assertGreater(purify(0.91, 0.91)[1], 0.91)
        self.assertAlmostEqual(swap(0.85, 1), 0.85)
        self.assertAlmostEqual(swap(0.25, 0.95), 0.25)

    def test_bell_parity_enumeration(self):
        # Bell labels carry a bit error and a phase error.
        for a, b in [(1, 0.91), (0.78, 0.88), (0.68, 0.9), (0.25, 0.25)]:
            total = kept = correct = 0.0
            for i in range(4):
                for j in range(4):
                    p = (a if i == 0 else (1 - a) / 3) * (b if j == 0 else (1 - b) / 3)
                    if i == j:
                        total += p
                    if (i & 1) == (j & 1):
                        kept += p
                        if (i & 1) == 0 and (i >> 1) == (j >> 1):
                            correct += p
            self.assertAlmostEqual(swap(a, b), total)
            self.assertAlmostEqual(purify(a, b)[0], kept)
            self.assertAlmostEqual(purify(a, b)[1], correct / kept)

    def test_probability_and_minimal_budget(self):
        self.assertAlmostEqual(completion(1, [0.75, 0.68]), 0.92)
        self.assertAlmostEqual(completion(2, [0.75, 0.68]), 0.51)
        for n in [1, 2, 12]:
            for p in [0.2, 0.7, 1.0]:
                k = budget(n, p, 0.97)
                self.assertGreaterEqual(completion(n, [p] * k), 0.97 - 1e-10)
                self.assertLess(completion(n, [p] * (k - 1)), 0.97)

    def test_shared_components(self):
        x = Route.make((0, 1, 2, 3))
        y = Route.make((0, 4, 2, 3))
        self.assertGreater(overlap(x, y), 0)
        self.assertEqual(overlap(x, Route.make((0, 5, 3))), 0)

    def test_priority(self):
        c = config()

        def value(slack, age=0, debt=0):
            return score(1, 1, 0.8, 2, slack, age, debt, c)

        self.assertGreater(value(1), value(10000))
        self.assertGreater(value(100, 1), value(100))
        self.assertEqual(value(-1, 0, 100), 0.0)
        self.assertGreater(value(100, 0, 1), value(100))

    def test_admission_windows(self):
        self.assertTrue(feasible_load([(1, 1), (2, 1)], 1))
        self.assertFalse(feasible_load([(2, 1), (1, 1.01)], 1))
        self.assertFalse(feasible_load([(2, 1.1), (1, 1)], 1))

    def test_debt_and_jain(self):
        self.assertEqual(debt_update(1, 1, 4, 0.5), 0.0)
        self.assertAlmostEqual(debt_update(0, 2, 1, 0.5), 0.5)
        self.assertIsNone(jain([0, 0]))
        self.assertEqual(jain([1, 1, 1]), 1.0)
        self.assertAlmostEqual(jain([1, 0, 0]), 1 / 3)

    def test_purification_tradeoff(self):
        self.assertTrue(use_purification(0.9, 1, 10, 11, 2, 0.1, 0.03))
        self.assertFalse(use_purification(0.9, 1, 10, 9, 2, 0.1, 0.03))
        self.assertFalse(use_purification(0.9, 1, 10, 11, 2, 0.45, 0.03))

    def test_estimation_error(self):
        self.assertEqual(error_sigma(0), 0.0)
        self.assertGreater(error_sigma(0.4), error_sigma(0.2))

    def test_calendar_ties(self):
        cal = Calendar()
        order = []
        cal.at(7, order.append, 1)
        cal.at(7, order.append, 2)
        cal.at(2, order.append, 0)
        cal.run()
        self.assertEqual(order, [0, 1, 2])

    def test_topologies(self):
        for name, n in zip(TOPOLOGIES, [9, 9, 25, 50, 40]):
            g = network(dict(config(), topology=name))
            self.assertEqual(g.n, n)
            for p in g.paths(0, n - 1):
                self.assertEqual(len(set(p.nodes)), p.h + 1)
                self.assertTrue(set(p.links).issubset(g.edges))
            self.assertLessEqual(len(g.paths(0, n - 1)), 4)

    def test_paired_arrivals(self):
        c = config()
        a = workload(c, 11001)
        self.assertEqual(a, workload(dict(c, t2_ms=25), 11001))
        self.assertNotEqual(a, workload(c, 11002))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            write_workload(f, a)
            self.assertEqual(a, load_workload(f))

    def test_isolation_preserves_arrivals(self):
        c = dict(config(), tenant="mixed")
        x = workload(c, 11005)
        for tenant in "ABC":
            self.assertEqual(
                [q for q in x if q.tenant == tenant], workload(dict(c, tenant=tenant), 11005)
            )

    def test_matrix(self):
        pts = design()
        self.assertEqual(len({p["key"] for p in pts}), 116)
        self.assertEqual(len(pts), 127)
        self.assertEqual(estimate([None, 1]), (1, 1, None))

    def test_controller_replay(self):
        c = config()
        count, size = dispatch(stream(25, 2), 25, 1, c, [0.0] * 250)
        self.assertGreater(count, 0)
        self.assertEqual(size, TELEMETRY.size * count)
        self.assertLessEqual(count, 75)


class Transport(unittest.TestCase):
    def setUp(self):
        self.c = dict(
            config(),
            topology="chain9",
            link_p=1.0,
            swap_p=1.0,
            f_mean=1.0,
            f_sd=0.0,
            warmup_ms=0,
            duration_ms=25,
            calibration_samples=16,
        )

    def simulate(self, q, policy="SP-Rate", cancel=()):
        self.trace = io.StringIO()
        sim = Simulation(self.c, policy, 42, requests=[q], trace=self.trace)
        row = sim.run(cancel)
        self.events = [json.loads(l) for l in self.trace.getvalue().splitlines()]
        self.assertEqual(sim.slots, [0] * 9)
        self.assertFalse(sim.live)
        return row

    def test_inclusive_deadline(self):
        row = self.simulate(Request(0, 0, 1, 1, 0.8, 1250, 0.9))
        self.assertEqual(row["completed"], 1)
        row = self.simulate(Request(0, 0, 1, 1, 0.8, 1249, 0.9))
        self.assertEqual(row["deadline"], 1)
        self.assertEqual(row["qualified"], 0)

    def test_atomic_sync(self):
        row = self.simulate(Request(0, 0, 1, 3, 0.8, 20000, 0.9, mode="atomic"))
        self.assertEqual(row["qualified"], 3)
        self.assertEqual(len({x["us"] for x in self.events if x["event"] == "PAIR-READY"}), 1)

    def test_no_partial_atomic_credit(self):
        row = self.simulate(Request(0, 0, 1, 3, 0.8, 1450, 0.9, mode="atomic"))
        self.assertEqual(row["qualified"], 0)
        row = self.simulate(Request(0, 0, 1, 3, 0.8, 1450, 0.9))
        self.assertEqual(row["qualified"], 1)

    def test_cancel(self):
        row = self.simulate(Request(0, 0, 2, 3, 0.8, 20000, 0.9), cancel=[(0, 1010)])
        self.assertEqual(row["cancelled"], 1)
        self.assertEqual(row["qualified"], 0)
        self.assertEqual(row["elementary"], row["wasted"])

    def test_failed_swap_consumes(self):
        self.c["swap_p"] = 0.0
        row = self.simulate(Request(0, 0, 2, 1, 0.8, 10000, 0.9))
        self.assertGreater(row["swaps"], 0)
        self.assertEqual(row["wasted"], row["elementary"])
        self.assertEqual(row["qualified"], 0)

    def test_dependencies(self):
        row = self.simulate(Request(0, 0, 4, 1, 0.8, 12000, 0.9))
        self.assertEqual(row["swaps"], 3)
        self.assertEqual(row["useful_inputs"], 4)
        born = set()
        retired = set()
        for x in self.events:
            if x["event"] == "PAIR":
                self.assertTrue(set(x["parents"]) <= retired)
                self.assertNotIn(x["pair"], born)
                born.add(x["pair"])
            if x["event"] == "RELEASE":
                self.assertNotIn(x["pair"], retired)
                retired.add(x["pair"])
        self.assertEqual(born, retired)

    def test_stored_decay_and_purification(self):
        self.c.update(f_mean=0.90)
        q = Request(0, 0, 1, 1, 0.91, 20000, 0.9)
        self.assertEqual(self.simulate(q)["qualified"], 0)
        r = self.simulate(q, "FA-Routing")
        self.assertGreater(r["purifications"], 0)
        self.assertEqual(r["qualified"], 1)

    def test_hard_memory_limit(self):
        self.c["slots"] = 1
        row = self.simulate(Request(0, 0, 2, 1, 0.8, 20000, 0.9))
        self.assertEqual(row["link_trials"], 0)

    def test_admission(self):
        self.c.update(link_p=0.22)
        row = self.simulate(Request(0, 0, 2, 1, 0.8, 100, 0.9), "ETP")
        self.assertEqual(row["rejected"], 1)
        self.assertIsNone(row["conditional_success"])

    def test_lease(self):
        self.c.update(lease_us=100, link_p=0.0001)
        row = self.simulate(Request(0, 0, 1, 1, 0.8, 20000, 0.9))
        self.assertGreater(row["expired_leases"], 0)

    def test_both_fault_models(self):
        self.c.update(duration_ms=50, failure_ms=5, recovery_bin_ms=1)
        for k in ("link", "memory"):
            self.c["fault"] = k
            row = self.simulate(Request(0, 0, 2, 50, 0.8, 49000, 0.9))
            self.assertIsNotNone(row["resource"])
            self.assertEqual(row["affected"], 1)
            self.assertIn("RESTORE", [r["event"] for r in self.events])

    def test_repeatability(self):
        self.c["link_p"] = 0.3
        q = Request(0, 0, 2, 1, 0.8, 20000, 0.9)
        self.assertEqual(self.simulate(q, "ETP"), self.simulate(q, "ETP"))
