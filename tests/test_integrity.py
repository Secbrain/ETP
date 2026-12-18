"""Regression checks for the experiment interface, recovery and saved records."""
import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from etp import campaign, check, crosscheck, replay, scale, tracecheck, validate
from etp.model import Request, config, write_workload
from etp.simulation import Simulation
from run import check_options


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.c = dict(
            config(),
            warmup_ms=0,
            duration_ms=35,
            seeds=1,
            calibration_samples=8,
            controller_epochs=1,
        )
        self.args = self.out, self.c, ["overall"], [11001], 1, "local"

    def run_network(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            campaign.run(*self.args, **kwargs)

    def test_declared_graph(self):
        self.run_network()
        (self.out / "graphs.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "graph archive"):
            crosscheck.paired(self.out, self.out, self.root / "diff.csv")

    def test_record_domains(self):
        self.run_network()
        info = json.loads((self.out / "design.json").read_text())
        data = validate.index(validate.read_results(self.out / "runs.csv"))
        row = next(iter(data.values()))
        for field, value in (
            ("admission", float("nan")),
            ("attempts", -1),
            ("raw", 0.5),
            ("jain", 2),
            ("capacity", -1),
            ("affected", 2),
        ):
            with self.subTest(field=field), patch.dict(row, {field: value}):
                with self.assertRaises(ValueError):
                    validate.check_rows(info, data)
        for bad in (
            dict(info, seeds=info["seeds"] * 2),
            dict(info, points=info["points"][:-1]),
            dict(info, backend="other"),
        ):
            with self.assertRaises(ValueError):
                validate.check_rows(bad, data)

    def test_changed_summary(self):
        self.run_network()
        self.assertEqual(check.audit(self.out)["network_trials"], 5)
        path = self.out / "summary.csv"
        with path.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        entry = next(row for row in rows if row["metric"] == "goodput")
        entry["mean"] = str(float(entry["mean"]) + 1)
        campaign.write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "Aggregation mismatch"):
            check.audit(self.out)

    def test_incomplete_network_output(self):
        self.run_network()
        (self.out / "checkpoint.jsonl").write_text("{}\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Incomplete network checkpoint"):
            check.audit(self.out)

    def test_unexpected_scale_metadata(self):
        self.run_network()
        (self.out / "scale_design.json").write_text(json.dumps({"controller": "serial"}), encoding="utf8")
        (self.out / "scale_host.json").write_text(json.dumps({"controller": "serial"}), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Ambiguous controller metadata"):
            check.audit(self.out)

    def test_worker_cpu_loss(self):
        from etp import hardware

        with patch.object(hardware, "_worker_cpu", 3), patch.object(
            hardware.os, "sched_getaffinity", create=True, return_value={9}
        ):
            with self.assertRaisesRegex(RuntimeError, "lost affinity"):
                hardware.check_worker_cpu()

    def test_missing_aggregate_column(self):
        self.run_network()
        path = self.out / "paired.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            del row["etp_minus_baseline"]
        campaign.write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "Column mismatch"):
            check.audit(self.out)

    def test_controller_selection_survives_resume(self):
        self.run_network(requested_controller="serial")
        with self.assertRaisesRegex(ValueError, "Incomplete or unexpected controller"):
            check.audit(self.out)
        with self.assertRaisesRegex(ValueError, "same source"):
            self.run_network(resume=True)
        with redirect_stdout(io.StringIO()):
            scale.run(self.out, 1, 1, 11001, self.c, existing=True)
        self.assertEqual(check.audit(self.out)["serial_controller_trials"], 5)

    def test_validate_checkpoint_before_dispatch(self):
        original = campaign.run_job

        def interrupt(job):
            if job[0]["policy"] != "SP-Rate":
                raise InterruptedError
            return original(job)

        with patch.object(campaign, "run_job", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                self.run_network()
        path = self.out / "checkpoint.jsonl"
        row = json.loads(path.read_text())
        row["trace_id"] = "0" * 64
        path.write_text(json.dumps(row) + "\n")
        with patch.object(campaign, "run_job") as worker:
            with self.assertRaisesRegex(ValueError, "Workload changed"):
                self.run_network(resume=True)
            worker.assert_not_called()
        self.assertTrue(path.exists())

    def test_standalone_serial_run(self):
        with redirect_stdout(io.StringIO()):
            scale.run(self.out, 1, 1, 11001, self.c)
        self.assertEqual(check.audit(self.out), {"serial_controller_trials": 5})
        with self.assertRaisesRegex(ValueError, "parallel controller"):
            check.audit(self.out, actions=True)
        with self.assertRaisesRegex(ValueError, "network and controller"):
            check.audit(self.out, full=True)

    def test_configuration_domains(self):
        check_options(self.c, ["overall"], 1)
        for field, value in (
            ("calibration_samples", 0),
            ("link_p", float("nan")),
            ("slots", False),
            ("seeds", 1.5),
            ("feedback", 1.1),
            ("debt_gain", -1),
            ("lease_us", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_options(dict(self.c, **{field: value}), ["overall"], 1)
        with self.assertRaisesRegex(ValueError, "recovery bin"):
            check_options(self.c, ["failures"], 1)

    def test_no_generation_beyond_lease(self):
        c = dict(self.c, topology="chain9", link_p=1.0, f_mean=1.0, f_sd=0.0)
        q = Request(0, 0, 1, 1, 0.8, 1250, 0.9)
        for lease, good in ((499, 0), (500, 1)):
            result = Simulation(dict(c, lease_us=lease), "SP-Rate", 9, requests=[q]).run()
            self.assertEqual(result["qualified"], good)
            self.assertEqual(result["link_trials"], good)

    def test_disruption_uses_a_common_cut(self):
        selected = set()
        for policy in ("ETP", "MP-Routing", "FA-Routing"):
            sim = Simulation(dict(self.c, fault="link"), policy, 5, requests=[])
            sim.busy_links[sim.g.edges[len(policy)]] = 500
            sim.disrupt()
            selected.add(tuple(sorted(sim.failed)))
            reached = {0}
            for _ in range(sim.g.n):
                for u, v in sim.g.edges:
                    if (u, v) not in sim.failed and (u in reached or v in reached):
                        reached.update((u, v))
            self.assertLess(len(reached), sim.g.n)
            sim.restore()
            self.assertFalse(sim.failed)
        self.assertEqual(selected, {((3, 26), (9, 41))})

    def test_fault_cannot_expand_memory(self):
        sim = Simulation(dict(self.c, slots=2, fault="memory"), "ETP", 1, requests=[])
        sim.disrupt()
        self.assertEqual(max(sim.limit), 2)

    def test_trace_lineage_and_qualification(self):
        reqs = self.root / "in.jsonl"
        write_workload(reqs, [Request(0, 0, 2, 2, 0.7, 34000, 0.9, mode="atomic")])
        c = dict(self.c, link_p=1, swap_p=1, f_mean=1, f_sd=0)
        args = [
            "etp.replay",
            "--input",
            str(reqs),
            "--topology",
            "chain9",
            "--policy",
            "SP-Rate",
            "--out",
            str(self.out),
        ]
        with patch("sys.argv", args), patch.object(
            replay, "config", return_value=c
        ), redirect_stdout(io.StringIO()):
            replay.main()
        self.assertEqual(tracecheck.audit(self.out)["qualified"], 2)
        stream = self.out / "events.jsonl"
        events = list(tracecheck.records(stream))
        for kind, key, bad in (
            ("PAIR-READY", "qualified", False),
            ("OP-RESULT", "inputs", [1, 1]),
            ("RELEASE", "reason", "cancel"),
            ("PLAN", "expires", 0),
        ):
            row = next(x for x in events if x["event"] == kind)
            with self.subTest(kind=kind), patch.dict(row, {key: bad}):
                stream.write_text("".join(json.dumps(x) + "\n" for x in events))
                with self.assertRaises(ValueError):
                    tracecheck.audit(self.out)
