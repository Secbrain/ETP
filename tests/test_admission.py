import math
import unittest
from dataclasses import replace
from decimal import Decimal

from etp.control import Controller, budget, calibration, completion, goal
from etp.model import Request, config, decay, network, purify, swap
from etp.simulation import Simulation


class ContractChecks(unittest.TestCase):
    def test_replay_field_types(self):
        request = Request(0, 0, 1, 1, 0.8, 1250, 0.9)
        for field, value in (
            ("at", 0.5),
            ("src", -1),
            ("dst", 1.0),
            ("n", 1.5),
            ("n", True),
            ("fmin", "0.9"),
            ("deadline", 1250.5),
            ("reliability", math.nan),
            ("weight", math.inf),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(request, **{field: value})

    def test_high_reliability(self):
        self.assertEqual(goal(1, 0.5, 0.9995), 11)
        self.assertEqual(goal(2, 0.5, 0.9995), 15)
        for exponent in range(10, 54):
            self.assertEqual(goal(1, 0.5, 1 - 2.0**-exponent), exponent)
        self.assertEqual(budget(2, 0.5, 1.0), math.inf)
        self.assertEqual(budget(2, 1.0, 1.0), 2)

    def test_large_budget_is_minimal(self):
        n, p, target = 150, 0.005, 0.90
        attempts = goal(n, p, target)
        self.assertIsInstance(attempts, int)

        def failure(k):
            prob = Decimal("0.005")
            return sum(math.comb(k, j) * prob**j * (1 - prob) ** (k - j) for j in range(n))

        self.assertLessEqual(failure(attempts), 1 - target)
        self.assertGreater(failure(attempts - 1), 1 - target)

    def test_rare_completion(self):
        self.assertEqual(completion(2, [1e-12, 1e-12]), 1e-24)
        self.assertEqual(completion(3, [0.3, 0.7]), 0.0)


class EpochAdmission(unittest.TestCase):
    def setUp(self):
        self.c = dict(
            config(),
            topology="chain9",
            link_p=1.0,
            swap_p=1.0,
            f_mean=1.0,
            f_sd=0.0,
            warmup_ms=0,
            duration_ms=300,
            calibration_samples=16,
        )
        self.q = Request(0, 0, 1, 1, 0.8, 300000, 0.9)

    def run_request(self, q, **changes):
        sim = Simulation(dict(self.c, **changes), "ETP", 42, requests=[q])
        row = sim.run()
        self.assertFalse(sim.live)
        self.assertFalse(any(sim.slots))
        return row

    def test_first_epoch_deadline(self):
        row = self.run_request(replace(self.q, deadline=1249))
        self.assertEqual(row["rejected"], 1)
        self.assertEqual(row["attempts"], 0)
        row = self.run_request(replace(self.q, deadline=1250))
        self.assertEqual(row["completed"], 1)

    def test_arrival_at_pending_epoch(self):
        early = replace(self.q, src=2, dst=3)
        same_tick = replace(self.q, at=500, deadline=1300)
        row = Simulation(self.c, "ETP", 42, requests=[early, same_tick]).run()
        self.assertEqual(row["completed"], 2)

    def test_rounding_does_not_force_certainty(self):
        row = self.run_request(replace(self.q, reliability=0.9995))
        self.assertEqual(row["completed"], 1)

    def test_physical_bounds(self):
        for settings in ({"swap_p": 0}, {"slots": 1}):
            with self.subTest(**settings):
                row = self.run_request(replace(self.q, dst=2), **settings)
                self.assertEqual(row["rejected"], 1)
                self.assertEqual(row["link_trials"], 0)
        row = self.run_request(replace(self.q, fmin=1.0))
        self.assertEqual(row["rejected"], 1)
        self.assertEqual(row["attempts"], 0)

    def test_recurrence_requires_time_and_support(self):
        c = dict(self.c, f_mean=0.90)
        ctl = Controller(c, network(c), "ETP", 42)
        q = replace(self.q, fmin=0.91, deadline=1019)
        self.assertFalse(ctl.candidates(q, 0, set()))
        self.assertTrue(ctl.candidates(replace(q, deadline=1020), 0, set()))
        row = self.run_request(replace(self.q, fmin=0.91), f_mean=0.90, purify_rounds=0)
        self.assertEqual(row["rejected"], 1)

    def test_reduced_endpoint_capacity(self):
        q = replace(self.q, mode="atomic", n=5)
        sim = Simulation(self.c, "ETP", 42, requests=[q])
        sim.limit[q.src] = 4
        self.assertEqual(sim.run()["rejected"], 1)

    def test_calibrated_input_aging(self):
        direct, recovered, time = calibration(2, 500, 1, 1, 0, 1, 20, 250, 100000, 16, 20)
        at_swap = decay(1, 20, 100000)
        output = swap(at_swap, at_swap)
        at_recurrence = decay(output, 520, 100000)
        self.assertEqual(time, 1020)
        self.assertEqual(set(direct), {output})
        self.assertEqual(set(recovered), {purify(at_recurrence, at_recurrence)[1]})

    def test_zero_link_feedback(self):
        c = dict(self.c, feedback=1)
        ctl = Controller(c, network(c), "ETP", 42)
        ctl.feedback((0, 1), False)
        profiles = ctl.candidates(self.q, 0, set())
        self.assertFalse(ctl.admit(self.q, profiles, 0, []))
