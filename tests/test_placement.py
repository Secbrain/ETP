"""Regression checks for CPU placement and Figure 10 controller replay."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from etp import campaign, hardware, parallel, scale
from etp.model import config


def allocation():
    cpus = list(range(0, 32, 2))
    return dict(
        platform="Linux",
        processes=16,
        allowed=list(range(32)),
        cpus=cpus,
        distinct_cores=16,
        cpu_quota=16,
        cpu_topology=[dict(cpu=i, package=i // 16, core=i // 2 % 8) for i in range(32)],
    )


class Placement(unittest.TestCase):
    def test_sibling_threads_and_resource_changes(self):
        machine = allocation()
        hardware.validate_placement(machine)
        siblings = [0, 1] + machine["cpus"][2:]
        with self.assertRaisesRegex(ValueError, "physical core"):
            hardware.validate_placement(dict(machine, cpus=siblings))
        for quota in (15.99, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "quota"):
                hardware.validate_placement(dict(machine, cpu_quota=quota))
        with patch.object(parallel, "host", return_value=dict(machine, cpu_quota=24)):
            with self.assertRaisesRegex(RuntimeError, "allocation changed"):
                parallel.verify_host(machine)

    def test_parent_cpu_quota_and_mount_root(self):
        mount = Path("/sys/fs/cgroup")
        for group, fs in (
            ("0::/tenant/jobs/etp", "cgroup2 cgroup rw"),
            ("1:cpu,cpuacct:/tenant/jobs/etp", "cgroup cgroup rw,cpu,cpuacct"),
        ):
            info = "1 0 0:1 /tenant /sys/fs/cgroup rw - " + fs
            limits = {mount: [], mount / "jobs": [8], mount / "jobs" / "etp": [32]}
            with patch.object(Path, "read_text", side_effect=[group, info]):
                with patch.object(hardware, "quota_at", side_effect=limits.__getitem__):
                    self.assertEqual(hardware.quota(), 8)

    def test_affinity_drift(self):
        team = parallel.Team([2, 4], config())
        team.pids = [10, 11]
        with patch.object(parallel.os, "sched_getaffinity", side_effect=[{2}, {4, 5}], create=True):
            with self.assertRaisesRegex(RuntimeError, "lost affinity"):
                team.check_affinity()


class Epochs(unittest.TestCase):
    def test_seed_count_and_uneven_partitions(self):
        result = parallel.functional([None] * 3, config(), sizes=(25,), epochs=2, seeds=2)
        self.assertEqual(result["checked_epochs"], 4)
        self.assertTrue(result["candidates_equal"])
        self.assertFalse(result["timing"])
        for seeds in ([], [11, 11]):
            with self.assertRaises(ValueError):
                parallel.check_matrix(scale.SIZES, seeds, 1)

    def test_unselected_candidate_corruption(self):
        with parallel.Team([None], config()) as team:
            team.reset(25, 11001)
            result = team.dispatch(0)
            installed = {uid * scale.WIDTH + 2 * op + slot for uid, op, slot in team.state.pending}
            index = next(
                i for i in range(team.buffers[4][0]) if team.buffers[2][i] not in installed
            )
            team.buffers[1][index] += 1.0
            with self.assertRaisesRegex(RuntimeError, "candidate mismatch"):
                parallel.check_epoch(team, 0, [0.0] * len(team.state), result)

    def test_timed_boundaries_and_digest(self):
        settings = config()
        ticks = []
        for i in range(1, 101):
            start = i * 200000000
            ticks.extend((start, start + i * 1000000))
        with parallel.Team([None], settings) as team:
            with patch.object(parallel.time, "perf_counter_ns", side_effect=ticks) as clock:
                row, samples = parallel.benchmark(team, 25, 11001, 100)
        self.assertEqual(clock.call_count, 200)
        self.assertEqual(row["p99_ms"], 99)
        self.assertEqual(row["seconds"], 5.05)
        self.assertEqual(samples[0]["epoch"], 0)
        self.assertEqual(samples[-1]["epoch"], 99)
        self.assertEqual(row["wire_bytes"], scale.TELEMETRY.size * row["actions"])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            meta = dict(settings=settings, sizes=[25], seeds=[11001], epochs=100)
            (out / "scale_host.json").write_text(json.dumps(meta), encoding="utf8")
            campaign.write_csv(out / "scale_epochs.csv", samples)
            campaign.write_csv(out / "scale_runs.csv", [row])
            campaign.write_csv(
                out / "scale_summary.csv",
                [
                    dict(nodes=25, metric=k, n=1, mean=row[k], half_ci95=None)
                    for k in parallel.METRICS
                ],
            )
            self.assertEqual(
                parallel.check_output(out, write=False, replay=True)["checked_epochs"], 100
            )
            campaign.write_csv(out / "scale_runs.csv", [dict(row, action_sha256="")])
            with self.assertRaisesRegex(ValueError, "Invalid action digest"):
                parallel.check_output(out, write=False)
            campaign.write_csv(out / "scale_runs.csv", [row])
            samples[0].update(actions=0, wire_bytes=0)
            campaign.write_csv(out / "scale_epochs.csv", samples)
            with self.assertRaisesRegex(ValueError, "Invalid controller observation"):
                parallel.check_output(out, write=False)
