"""Figure 10 action dependencies and service counters."""
import unittest
from unittest.mock import patch

from etp import scale
from etp.model import config


class EpochReplay(unittest.TestCase):
    def test_wire_dependencies_and_resource_conservation(self):
        c = config()
        s = scale.stream(100, 11001, c)
        debt = [0.0] * len(s)
        seen = set()
        for t in range(100):
            count, wire = scale.decide(s, 100, t, c, debt)
            self.assertEqual(count, len(s.pending))
            self.assertEqual(len(wire), scale.TELEMETRY.size * count)
            links, gates = set(), set()
            for rec, action in zip(scale.TELEMETRY.iter_unpack(wire), s.pending):
                uid, now, op, slot, src, dst, via = rec
                self.assertEqual(action, (uid, op, slot))
                self.assertEqual(now, t * s.period)
                _, q, route, _ = s.flows[uid]
                self.assertEqual((src, dst, via), (q.src, q.dst, route.nodes[1]))
                i = uid * scale.STRIDE
                mask = int(s.data[i])
                seen.add(op)
                if op in (scale.GEN, scale.RETRY):
                    link = route.links[slot % route.h]
                    self.assertNotIn(link, links)
                    links.add(link)
                    self.assertFalse(mask & (1 << slot))
                    self.assertEqual(op == scale.RETRY, bool(int(s.data[i + 1]) & (1 << slot)))
                else:
                    self.assertEqual(mask, 3)
                    needed = {via} if op == scale.SWAP else {src, dst}
                    self.assertTrue(gates.isdisjoint(needed))
                    gates.update(needed)
                    self.assertLess(now, s.data[i + 8])
            self.assertTrue(all(0 <= m <= c["slots"] for m in s.memory))
            s.feedback(t * s.period, c)
            expected = [0] * 100
            for uid, _, route, _ in s.flows:
                mask = int(s.data[uid * scale.STRIDE])
                self.assertEqual(uid in s.held, bool(mask))
                for slot in (0, 1):
                    if mask & (1 << slot):
                        for node in route.links[slot % route.h]:
                            expected[node] += 1
            self.assertEqual(expected, s.memory)
        self.assertEqual(seen, {scale.GEN, scale.RETRY, scale.SWAP, scale.PURIFY})
        self.assertGreater(s.total_delivered, 0)
        self.assertGreater(max(debt), 0)

    def test_unsuccessful_installations_never_count_as_service(self):
        c = config()
        s = scale.stream(25, 11001, c)
        debt = [0.0] * len(s)
        with patch.object(s.rng, "random", return_value=1.0):
            for t in range(12):
                count, _ = scale.dispatch(s, 25, t, c, debt)
                self.assertGreater(count, 0)
        self.assertEqual(s.total_delivered, 0)
        self.assertFalse(any(debt))
        self.assertFalse(any(s.memory))

    def test_lease_reclamation_and_gate_conflicts(self):
        c = config()
        s = scale.stream(25, 11001, c)
        uid, q, route, _ = next(job for job in s.flows if job[2].h == 2)
        other = next(
            u for u, _, r, _ in s.flows if u != uid and r.h == 2 and r.nodes[1] == route.nodes[1]
        )
        for u in (uid, other):
            i = scale.STRIDE * u
            s.data[i] = 3
            s.data[i + 2 : i + 4] = [0.999] * 2
            s.data[i + 8] = 1000
            s.held.add(u)
            for link in s.flows[u][2].links:
                for v in link:
                    s.memory[v] += 1
        offers = [(-1.0, u * scale.WIDTH + scale.SWAP * 2) for u in (uid, other)]
        installed, _ = scale.commit(offers, s, 25, 0, c)
        self.assertEqual(installed, 1)
        s.feedback(0, c)
        self.assertEqual(sum(s.memory), 4)
        s.prepare(1000, c, [0.0] * len(s))
        self.assertFalse(s.held)
        self.assertFalse(any(s.memory))
