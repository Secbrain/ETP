"""Independent channel, event-order and destructive-operation lifecycle tests."""
from collections import Counter
import math
import unittest
from unittest.mock import Mock

from etp.backend import calendar, check_clock
from etp.model import decay
from etp.quantum import Register, State, check_counters, storage_map


class Memory(unittest.TestCase):
    def test_bell_density_after_storage(self):
        # Apply the channel entry by entry to the pure Phi+ density matrix.
        for age in (0, 1, 9000, 100000, 10**9):
            dm = [
                [
                    storage_map(0.5 if i in (0, 3) and j in (0, 3) else 0, int(i == j), age, 100000)
                    for j in range(4)
                ]
                for i in range(4)
            ]
            self.assertAlmostEqual(sum(dm[i][i] for i in range(4)), 1)
            overlap = (dm[0][0] + dm[0][3] + dm[3][0] + dm[3][3]) / 2
            self.assertAlmostEqual(overlap, decay(1, age, 100000))
            self.assertAlmostEqual(dm[0][3], 0.5 * math.exp(-age / 100000))
            self.assertAlmostEqual(dm[1][1], dm[2][2])

    def test_read_does_not_restart_storage(self):
        for value, unit in ((0.5, 1), (0.5, 0), (0, 1)):
            step = storage_map(value, unit, 192, 78000)
            self.assertAlmostEqual(
                storage_map(step, unit, 907, 78000), storage_map(value, unit, 1099, 78000)
            )

    def test_invalid_time(self):
        for age, lifetime in ((-1, 100), (0, 0), (10, -1), (math.nan, 1), (1, math.inf)):
            with self.assertRaises(ValueError):
                storage_map(0.5, 1, age, lifetime)

    def test_clock_order(self):
        check_clock("local")
        for name in ("local", "netsquid", "netsquid-clock"):
            clock = calendar(name)
            for invalid in (math.nan, math.inf, -1):
                with self.assertRaises(ValueError):
                    clock.at(invalid, lambda: None)
            self.assertEqual(clock.q, [])


class Ownership(unittest.TestCase):
    """Track handle ownership independently of numerical state evolution."""

    def setUp(self):
        self.q = [object() for _ in range(4)]
        self.r = Register.__new__(Register)
        self.r.api = Mock()
        self.r.gates = Mock()
        self.r.count = Counter()
        self.r._unbound = {}
        self.r.live = {
            1: State(tuple(self.q[:2]), (0, 1), 0),
            2: State(tuple(self.q[2:]), (1, 2), 0),
        }

    def discarded(self):
        return [call.args[0] for call in self.r.api.discard.call_args_list]

    def test_invalid_inputs_are_atomic(self):
        r = self.r
        with self.assertRaises(ValueError):
            r.purify(1, 2, 15)
        with self.assertRaises(ValueError):
            r.swap(2, 1, 15)
        r.live[2].updated = 20
        with self.assertRaises(ValueError):
            r.swap(1, 2, 15)
        with self.assertRaises(KeyError):
            r.swap(1, 9, 15)
        self.assertEqual(r.live[1].updated, 0)
        self.assertEqual(r.api.mock_calls, [])
        r.close()
        self.assertCountEqual(self.discarded(), self.q)

    def test_invalid_generation_precedes_allocation(self):
        with self.assertRaises(ValueError):
            self.r.generate(1, 0.92, (1, 3), 0)
        with self.assertRaises(ValueError):
            self.r.generate(3, 1.2, (1, 3), 0)
        self.r.api.create_qubits.assert_not_called()

    def test_interrupted_measurement(self):
        self.r.api.measure.side_effect = [(1, 0.5), RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.r.swap(1, 2, 0)
        self.r.close()
        self.r.close()
        self.assertCountEqual(self.discarded(), [self.q[i] for i in (0, 2, 3)])

    def test_unclaimed_output(self):
        self.r.api.measure.return_value = (0, 0.5)
        self.r.swap(1, 2, 0)
        with self.assertRaisesRegex(RuntimeError, "handoff"):
            self.r.metrics()
        self.r.close()
        self.assertCountEqual(self.discarded(), [self.q[0], self.q[3]])

    def test_swap_output_has_one_owner(self):
        self.r.api.measure.return_value = (0, 0.5)
        result, _ = self.r.swap(1, 2, 0)
        self.r.add(3, result)
        self.assertEqual(result.ends, (0, 2))
        with self.assertRaises(ValueError):
            self.r.add(4, result)
        self.r.release(3)
        self.r.close()
        self.assertCountEqual(self.discarded(), [self.q[0], self.q[3]])

    def test_rejection_discards_only_surviving_source(self):
        self.r.live[2].ends = (0, 1)
        self.r.api.measure.side_effect = [(1, 0.5), (0, 0.5)]
        output, _ = self.r.purify(1, 2, 0)
        self.assertIsNone(output)
        self.r.close()
        self.assertCountEqual(self.discarded(), self.q[:2])

    def test_failed_release_preserves_remaining_handles(self):
        self.r.api.discard.side_effect = [RuntimeError("interrupted"), None, None, None, None]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.r.release(1)
        self.r.close()
        self.assertCountEqual(self.discarded()[1:], self.q)


class Accounting(unittest.TestCase):
    def test_pair_conservation_across_cancellations(self):
        row = dict(
            dm_generated=7,
            dm_peak_pairs=4,
            dm_memory_maps=3,
            dm_recurrences_started=3,
            dm_recurrences_cancelled=1,
            dm_bilateral_trials=2,
            dm_twirls=1,
            dm_bell_measurements=1,
            elementary=4,
            raw=1,
            purifications=2,
            purified=1,
        )
        check_counters(row)
        for change in (
            {"dm_generated": 6},
            {"dm_bell_measurements": 2},
            {"dm_peak_pairs": 8},
            {"dm_memory_maps": -1},
            {"dm_bilateral_trials": 2.5},
        ):
            with self.assertRaises(ValueError):
                check_counters(dict(row, **change))
