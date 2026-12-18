"""Joint operation priorities, cancellation, feedback and trace invariants."""
import io
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from etp.control import Estimate
from etp.model import Request, Route, config
from etp.simulation import Flow, Simulation


class JointDispatch(unittest.TestCase):
    def setUp(self):
        self.c = dict(config(), topology="chain9", link_p=1.0, swap_p=1.0,
                      f_mean=1.0, f_sd=0, duration_ms=60, warmup_ms=0,
                      calibration_samples=16)
        self.q = Request(0, 0, 2, 1, 0.80, 50_000, 0.90)

    def test_bilateral_gate_competes_with_swap(self):
        sim = Simulation(self.c, "ETP", 12, requests=[])
        q = self.q
        left = Flow(0, q, [], {}, 0)
        right = Flow(1, replace(q, src=1, dst=3), [], {}, 0)
        x = SimpleNamespace(key=1, profile=SimpleNamespace(path=Route.make((0, 1, 2))),
                            index=0, state="READY")
        a, b = SimpleNamespace(uid=2, delay=250), SimpleNamespace(uid=3, delay=250)
        sim.queue_swap(left, x)
        sim.queue_purify(right, a, b)
        with patch.object(sim, "swap_rank", return_value=1.0), \
             patch.object(sim, "recurrence_rank", return_value=2.0):
            sim.dispatch([])
            self.assertEqual(x.state, "READY")
            self.assertEqual(right.busy, 1)
            self.assertEqual(sim.free_at[1], self.c["purify_us"])
            sim.clock.now = self.c["purify_us"]
            sim.dispatch([])
            self.assertEqual(x.state, "SWAP")
            self.assertEqual(sim.free_at[1], self.c["purify_us"] + self.c["swap_us"])

    def test_partial_chain_released_only_with_sufficient_confidence(self):
        sim = Simulation(self.c, "ETP", 2, requests=[])
        profile = Estimate(Route.make((0, 1, 2)), 1100, 0.9, 0.99, 2, 1020)
        f = Flow(0, self.q, [profile], {}, 2)
        lane = sim.plan_lane(f, profile)
        lane.inputs[(0, 1)] = sim.new_pair(f, 1)
        lane.pending.remove((0, 1))
        sim.trim(f, 1, [0.89])
        self.assertIn(lane.key, f.lanes)
        sim.trim(f, 1, [0.90])
        self.assertFalse(f.lanes)
        self.assertFalse(sim.live)
        self.assertFalse(any(sim.slots))
        self.assertEqual(sim.balance, 0)
        self.assertEqual(sim.log["lost_cancel"], 1)

    def test_longer_residual_lifetime_wins(self):
        sim = Simulation(self.c, "ETP", 2, requests=[])
        f = Flow(0, self.q, [], {}, 2)
        sim.active[0] = f
        a = sim.new_pair(f, .85, delay=250)
        b = sim.new_pair(f, .97, delay=250)
        sim.slots[0] = sim.slots[2] = 2
        sim.consider(f, a)
        sim.consider(f, b)
        self.assertEqual(sim.live, {b.uid})
        sim.clock.run()
        self.assertEqual(f.delivered, 1)
        self.assertFalse(any(sim.slots))
        self.assertEqual(sim.balance, 0)

    def test_hysteresis_and_path_withdrawal(self):
        sim = Simulation(self.c, "ETP", 2, requests=[])
        old, new = Route.make((0, 1, 2)), Route.make((0, 3, 2))
        a, b = Estimate(old, 1100, .92, 1., 2, 1020), Estimate(new, 1100, .93, 1., 2, 1020)
        with patch.object(sim.g, "paths", return_value=(old, new)), \
             patch.object(sim.ctl, "possible", return_value=True), \
             patch.object(sim.ctl, "profile", side_effect=lambda path, _: a if path == old else b):
            self.assertEqual(sim.ctl.candidates(self.q, 0, set())[0], b)
            self.assertEqual(sim.ctl.candidates(self.q, 0, set(), previous=[a])[0], a)
            self.assertEqual(sim.ctl.candidates(self.q, 0, {(0, 1)}, previous=[a])[0], b)

    def test_feedback_is_separate_from_optical_loss(self):
        sim = Simulation(self.c, "ETP", 2, requests=[])
        rates = sim.ctl.rate.copy()
        sim.ctl.pressure_feedback([16] * 9, [16] * 9, 10_000)
        self.assertGreater(sim.ctl.memory_pressure, 0)
        self.assertEqual(rates, sim.ctl.rate)
        sim.ctl.operation_feedback(False)
        self.assertLess(sim.ctl.swap_yield, 1)
        self.assertEqual(rates, sim.ctl.rate)

    def test_budget_trace_and_simultaneous_opportunity(self):
        stream = io.StringIO()
        sim = Simulation(self.c, "ETP", 2, requests=[self.q], trace=stream)
        row = sim.run()
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        actions = [ev for ev in events if ev["event"] == "ISSUE"]
        self.assertEqual([a["op"] for a in actions], ["generate", "swap"])
        self.assertEqual(len(actions[0]["edges"]), 2)
        self.assertTrue(any(e["event"] == "BUDGET" and e["feasible"] for e in events))
        self.assertEqual(row["completed"], 1)

