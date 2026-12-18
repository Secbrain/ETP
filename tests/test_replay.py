from unittest.mock import patch
import io
import contextlib
from pathlib import Path
import tempfile
import unittest
from etp.model import POLICIES, Request, config
from etp.campaign import run
from etp.crosscheck import compare, paired
from etp.simulation import Simulation
from etp.validate import check_records


class Integration(unittest.TestCase):
    def test_all_policies_share_input(self):
        c = dict(config(), topology="grid9", warmup_ms=0, duration_ms=40, calibration_samples=20)
        reqs = [Request(0, 0, 1, 2, 0.85, 30000, 0.9), Request(520, 2, 4, 4, 0.86, 34000, 0.9, "C")]
        ids = set()
        for policy in POLICIES:
            row = Simulation(c, policy, 17, requests=reqs).run()
            self.assertEqual(row["requests"], 2)
            self.assertLessEqual(row["qualified"], row["raw"])
            self.assertEqual(row["rejected"] + row["admitted"], 2)
            ids.add(row["trace_id"])
        self.assertEqual(len(ids), 1)

    def test_network_campaign(self):
        c = dict(config(), warmup_ms=1, duration_ms=50, calibration_samples=32, seeds=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                run(out, c, ["overall"], [380], 1, "local")
            from etp.check import audit

            self.assertEqual(check_records(out, True), 5)
            self.assertEqual(audit(out)["network_trials"], 5)
            with self.assertRaisesRegex(ValueError, "requires network and controller"):
                audit(out, full=True)
            self.assertEqual(compare(out, out), 5)
            self.assertGreater(paired(out, out, out / "differences.csv"), 0)
            with self.assertRaises(FileExistsError):
                run(out, c, ["overall"], [380], 1, "local")

    def test_serial_replay(self):
        from etp import scale
        from etp.validate import check_serial

        c = dict(config(), seeds=2, controller_epochs=2)
        seeds = [c["base_seed"], c["base_seed"] + 1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "serial"
            with contextlib.redirect_stdout(io.StringIO()):
                scale.run(out, len(seeds), 2, seeds[0], c)
            count, total = check_serial(out, seeds, 2)
            self.assertEqual(count, len(scale.SIZES) * len(seeds))
            self.assertGreater(total, 0)
            with self.assertRaisesRegex(ValueError, "Incomplete serial controller trials"):
                check_serial(out, seeds + [seeds[-1] + 1], 2)

    def test_unsupported_backend(self):
        with self.assertRaises(KeyError):
            Simulation(config(), "ETP", 11, backend="unknown")

    def test_no_silent_clock_fallback(self):
        c = dict(config(), topology="grid9", warmup_ms=0, duration_ms=50, calibration_samples=32)
        reqs = [Request(0, 1, 2, 1, 0.85, 45000, 0.90)]
        sim = Simulation(c, "ETP", 9, "netsquid-clock", reqs)
        with patch.dict("sys.modules", {"netsquid": None}):
            with self.assertRaisesRegex(RuntimeError, "NetSquid"):
                sim.run()
