"""Equations 4, 5, 7, 8 and 11 checked against enumerated trials."""
import itertools
import math
import random
import unittest

from etp.control import Controller, Estimate, completion
from etp.model import Request, Route, config, network
from etp.planning import allocate


class ContractAllocation(unittest.TestCase):
    def test_heterogeneous_tail_enumeration(self):
        ps = (0.12, 0.83, 0.91, 0.7, 0.33)
        for need in range(1, 7):
            oracle = sum(
                math.prod(p if ok else 1 - p for p, ok in zip(ps, outcome))
                for outcome in itertools.product((0, 1), repeat=len(ps))
                if sum(outcome) >= need
            )
            self.assertAlmostEqual(completion(need, ps), oracle)

    def test_budget_prefix_against_independent_recurrence(self):
        rng = random.Random(433)
        for _ in range(48):
            rates = tuple(
                (rng.uniform(0.002, 1.0), rng.randint(9, 38))
                for _ in range(rng.randint(1, 4))
            )
            pending = [rng.random() for _ in range(rng.randint(0, 4))]
            need = rng.randint(1, 64)
            slack = rng.randint(100, 2300)
            target = rng.uniform(0.9, 0.999)
            plan = allocate(need, target, rates, pending, slack, 2500)
            events = sorted(
                (k * dt, i, p)
                for i, (p, dt) in enumerate(rates)
                for k in range(1, slack // dt + 1)
            )
            launched = events[:plan.total]
            self.assertEqual(
                plan.attempts,
                tuple(sum(j == i for _, j, _ in launched) for i in range(len(rates)))
            )
            ps = pending + [p for _, _, p in launched]
            self.assertAlmostEqual(plan.probability, completion(need, ps), places=11)
            self.assertEqual(plan.feasible, plan.probability >= target)
            self.assertEqual(plan.duration, launched[-1][0] if launched else 0)
            if not plan.feasible:
                self.assertEqual(plan.total, len(events))
            elif plan.total:
                self.assertLess(completion(need, ps[:-1]), target)

    def test_rare_success_with_many_attempts(self):
        rates = ((0.005, 1), (0.007, 2))
        plan = allocate(60, 0.99, rates, [], 700, 700)
        self.assertFalse(plan.feasible)
        value = completion(60, [0.005] * 700 + [0.007] * 350)
        self.assertGreater(value, 0)
        self.assertTrue(math.isclose(plan.probability, value, rel_tol=1e-10))

    def test_pending_covers_contract(self):
        a = allocate(2, 0.95, ((0.8, 10),), [1.0, 0.99], 300, 300)
        self.assertEqual(a.total, 0)
        self.assertAlmostEqual(a.probability, 0.99)
        self.assertTrue(a.feasible)
        b = allocate(2, 0.95, ((0.8, 10),), [1.0], 19, 300)
        self.assertEqual(b.total, 1)
        self.assertFalse(b.feasible)
        self.assertAlmostEqual(b.probability, 0.80)

    def test_time_boundary(self):
        for deadline in (2999, 3000):
            plan = allocate(3, 0.999, ((1.0, 1000),), (), deadline, 10000)
            self.assertEqual(plan.feasible, deadline == 3000)
            self.assertEqual(plan.total, deadline // 1000)


class MultipathSelection(unittest.TestCase):
    def setUp(self):
        c = config()
        self.controller = Controller(c, network(c), "ETP", 42)
        self.q = Request(0, 0, 4, 2, 0.8, 10000, 0.9)
        self.routes = tuple(Route.make((0, i, 4)) for i in (1, 2, 3))
        self.controller.g = self
        self.controller.possible = lambda q, p, now: True
        self.controller.profile = lambda r, f: Estimate(r, 2000, 0.82, 0.91, 2.0, 1500)

    def paths(self, src, dst):
        return self.routes

    def test_replan_changes_with_remaining_work(self):
        ctl = self.controller
        one = ctl.candidates(self.q, 0, set(), 1)
        two = ctl.candidates(self.q, 0, set())
        self.assertEqual(len(one), 2)
        self.assertEqual(len(two), 3)
        plan = ctl.envelope(self.q, two, 2, 0)
        self.assertEqual(plan.attempts, (1, 1, 1))
        self.assertAlmostEqual(plan.probability, 0.914464)
        self.assertEqual(ctl.candidates(self.q, 0, set(), 0), [])
        self.assertEqual(len(ctl.candidates(self.q, 0, {(0, 3)})), 2)

    def test_duplicate_risk_cannot_count_as_independent(self):
        ctl = self.controller
        path = ctl.profile(self.routes[0], 0.8)
        plan = ctl.envelope(self.q, [path, path], 2, 8000)
        self.assertAlmostEqual(plan.probability, 0.82 ** 2 * (1 - ctl.c["risk_discount"]))
        self.assertFalse(plan.feasible)

    def test_allocated_resource_demand(self):
        ctl = self.controller
        selected = ctl.candidates(self.q, 0, set())
        costs = ctl.demands(self.q, selected, 2, 0)
        for p in selected:
            self.assertAlmostEqual(costs[p.path.links[0]], 2 / (3 * 0.82))
            self.assertAlmostEqual(costs[p.path.nodes[1]], 2 * 2000 * 2 / (3 * 0.82))
        for node in (0, 4):
            self.assertAlmostEqual(costs[node], 2000 * 2 / 0.82)
