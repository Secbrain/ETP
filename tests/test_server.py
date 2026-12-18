"""Controller equivalence, CPU selection and resumable campaigns."""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import tempfile
import unittest
from unittest.mock import patch

from etp import campaign, hardware, parallel, scale, validate
from etp.model import config


class Controller(unittest.TestCase):
    def test_transport_processes(self):
        result = hardware.probe_pool([None] * 2, "local")
        self.assertEqual(result["checked_workers"], 2)
        self.assertTrue(result["seeded_replay"])

    def test_topology(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for cpu in range(32):
                p = root / f"cpu{cpu}" / "topology"
                p.mkdir(parents=True)
                (p / "physical_package_id").write_text(str(cpu // 16))
                (p / "core_id").write_text(str(cpu // 2 % 8))
            cpus = hardware.physical(range(32), root)
            self.assertEqual(cpus, list(range(0, 32, 2)))
            self.assertEqual(hardware.select_cores(range(32), cpus, 16), cpus)
            with self.assertRaises(RuntimeError):
                hardware.select_cores(range(32), cpus, 15.99)
            with self.assertRaises(RuntimeError):
                hardware.select_cores(range(32), cpus[:8], None)
            with self.assertRaises(RuntimeError):
                hardware.select_cores(range(32), cpus, None, [2] * 16)

    def test_hierarchical_quotas(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "cpu.max").write_text("max 100000")
            self.assertEqual(hardware.quota_at(root), [])
            (root / "cpu.max").write_text("800000 100000")
            (root / "cpu.cfs_period_us").write_text("100000")
            (root / "cpu.cfs_quota_us").write_text("400000")
            self.assertEqual(hardware.quota_at(root), [8, 4])

    def test_parallel_decisions_and_telemetry(self):
        c = config()
        with parallel.Team([None] * 3, c) as team:
            for n in (25, 50):
                row, samples = parallel.benchmark(team, n, 11001, 4)
                expected = scale.benchmark(n, 11001, 4, c)
                for key in ("actions", "wire_bytes", "epochs", "flows", "action_sha256"):
                    self.assertEqual(row[key], expected[key])
                self.assertEqual(row["actions"], sum(x["actions"] for x in samples))
                self.assertEqual(row["wire_bytes"], scale.TELEMETRY.size * row["actions"])
                self.assertEqual(row["p99_ms"], max(x["elapsed_ns"] for x in samples) / 1e6)
                self.assertAlmostEqual(row["seconds"], sum(x["elapsed_ns"] for x in samples) / 1e9)

    def test_recompute_epoch_tables(self):
        with tempfile.TemporaryDirectory() as d, parallel.Team([None] * 2, config()) as team:
            out = Path(d)
            row, samples = parallel.benchmark(team, 25, 11001, 4)
            meta = dict(settings=config(), seeds=[11001], sizes=[25], epochs=4)
            (out / "scale_host.json").write_text(json.dumps(meta))
            campaign.write_csv(out / "scale_epochs.csv", samples)
            campaign.write_csv(out / "scale_runs.csv", [row])
            campaign.write_csv(
                out / "scale_summary.csv",
                [
                    dict(nodes=25, metric=k, n=1, mean=row[k], half_ci95=None)
                    for k in parallel.METRICS
                ],
            )
            self.assertEqual(parallel.check_output(out)["checked_epochs"], 4)
            from etp.check import audit

            audit_result = audit(out, actions=True)
            self.assertTrue(audit_result["action_digests_verified"])
            bad = dict(row, action_sha256="0" * 64)
            campaign.write_csv(out / "scale_runs.csv", [bad])
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit(out, actions=True)
            campaign.write_csv(out / "scale_runs.csv", [row])
            self.assertEqual(audit(out)["checked_epochs"], 4)
            samples[-1]["wire_bytes"] += 1
            campaign.write_csv(out / "scale_epochs.csv", samples)
            with self.assertRaises(ValueError):
                parallel.check_output(out)

    def test_same_wire_and_debt(self):
        data = parallel.functional([None] * 4, config(), sizes=(25, 100), epochs=3)
        self.assertEqual(data["checked_epochs"], 6)
        self.assertFalse(data["timing"])

    def test_incomplete_run(self):
        c = dict(config(), warmup_ms=0, duration_ms=25, calibration_samples=8)
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            out = Path(d) / "out"
            args = (out, c, ["overall"], [11001], 1, "local")
            original = campaign.run_job

            def interrupted(job):
                if job[0]["policy"] != "SP-Rate":
                    raise InterruptedError
                return original(job)

            with patch.object(campaign, "run_job", side_effect=interrupted):
                with self.assertRaises(InterruptedError):
                    campaign.run(*args)
            with (out / "checkpoint.jsonl").open("ab") as fp:
                fp.write(b'{"unfinished":')
            with self.assertRaises(ValueError):
                campaign.run(out, c, ["overall"], [11002], 1, "local", resume=True)
            with patch.object(campaign, "run_job", wraps=original) as worker:
                campaign.run(*args, resume=True)
                self.assertEqual(worker.call_count, 4)
            campaign.run(*args, resume=True)
            self.assertEqual(validate.check_records(out, True), 5)
