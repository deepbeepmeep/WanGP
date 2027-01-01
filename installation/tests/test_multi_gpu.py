# Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Run from the WanGP folder: python -m unittest installation.tests.test_multi_gpu"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Stands for wgp.py: notes the tasks it takes, the options it was started with and the folders it writes to
FAKE_WGP = f"""
import json, os, sys, time, types
sys.path.insert(0, {str(ROOT)!r})
sys.modules["shared.ffmpeg_setup"] = types.SimpleNamespace(download_ffmpeg=lambda: print("FFmpeg is there"))
from installation import multi_gpu
multi_gpu.run()
print("step 1/2\\rstep 2/2")
tasks, failed = [], "all_fail" in sys.argv or ("gpu1_fails" in sys.argv and "cuda:1" in sys.argv)
for task_no in range(1, 7):
    if multi_gpu.take(task_no):
        time.sleep(0.05 if failed else 0.3)
        tasks.append(task_no)
        if failed and multi_gpu.leave_queue():
            break
with open(f"report{{os.getpid()}}.json", "w") as report:
    json.dump(dict(argv=sys.argv[1:], tasks=tasks, media=os.environ.get("GRADIO_TEMP_DIR"), kernels=os.environ.get("TRITON_CACHE_DIR")), report)
sys.exit(failed)
"""


class MultiGpuTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "wgp.py").write_text(FAKE_WGP, encoding="utf-8")
        (self.folder / "wgp_config.json").write_text(json.dumps({"save_path": "my_outputs", "perc_reserved_mem_max": 40}), encoding="utf-8")

    def launch(self, *options):
        """The finished process and one report per WanGP that went through the queue."""
        done = subprocess.run([sys.executable, "wgp.py", *options], cwd=self.folder, capture_output=True, text=True, timeout=60)
        return done, [json.loads(path.read_text()) for path in sorted(self.folder.glob("report*.json"))]

    def test_each_task_runs_once_and_every_gpu_works(self):
        done, reports = self.launch("--process", "queue.zip", "--gpus", "0,1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sorted(task for report in reports for task in report["tasks"]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(report["tasks"] for report in reports))

    def test_two_wangps_never_write_the_same_file(self):
        done, reports = self.launch("--process", "queue.zip", "--gpus", "0,1")
        self.assertEqual(len({report["media"] for report in reports}), 2)
        kernels = {report["argv"][report["argv"].index("--gpu") + 1]: report["kernels"] for report in reports}
        self.assertEqual(kernels["cuda:0"], os.environ.get("TRITON_CACHE_DIR"), "the usual folder, with the kernels already compiled")
        self.assertEqual(Path(kernels["cuda:1"]).name, "gpu1")
        self.assertFalse(any(Path(report["media"]).exists() for report in reports), "the copies are removed at the end")
        self.assertEqual(done.stdout.count("FFmpeg is there"), 1, "downloaded before the WanGPs start")

    def test_the_gpus_share_the_ram_and_not_the_output_folder(self):
        _, reports = self.launch("--process", "queue.zip", "--gpus", "0,1", "--max-ram=40", "--verbose", "2")
        values = {report["argv"][report["argv"].index("--gpu") + 1]: dict(zip(report["argv"][::2], report["argv"][1::2])) for report in reports}
        self.assertEqual(set(values), {"cuda:0", "cuda:1"})
        for gpu, options in values.items():
            self.assertEqual(float(options["--max-ram"]), 20)
            self.assertAlmostEqual(float(options["--perc-reserved-mem-max"]), 0.2)
            self.assertEqual(Path(options["--output-dir"]), Path("my_outputs") / f"gpu{gpu[-1]}")
            self.assertEqual((options["--process"], options["--verbose"]), ("queue.zip", "2"))

    def test_lines_show_their_gpu_and_progress_bars_their_end(self):
        done, _ = self.launch("--process", "queue.zip", "--gpus", "0,1")
        self.assertIn("[GPU 0] step 2/2", done.stdout)
        self.assertIn("[GPU 1] step 2/2", done.stdout)
        self.assertNotIn("step 1/2", done.stdout)

    def test_a_gpu_that_fails_leaves_the_other_tasks_to_the_others(self):
        done, reports = self.launch("--process", "queue.zip", "--gpus", "0,1", "gpu1_fails")
        self.assertEqual(done.returncode, 1)
        self.assertIn("GPU 1 did not", done.stdout)
        self.assertEqual(sorted(len(report["tasks"]) for report in reports), [1, 5])

    def test_the_last_gpu_goes_through_the_whole_queue(self):
        _, reports = self.launch("--process", "queue.zip", "--gpus", "0,1", "all_fail")
        self.assertEqual(sorted(task for report in reports for task in report["tasks"]), [1, 2, 3, 4, 5, 6])

    def test_one_gpu_never_leaves_the_queue(self):
        _, reports = self.launch("--process", "queue.zip", "all_fail")
        self.assertEqual(reports[0]["tasks"], [1, 2, 3, 4, 5, 6])

    @unittest.skipIf(os.name == "nt", "Windows ends a process without telling it")
    def test_a_request_to_stop_reaches_every_gpu(self):
        with subprocess.Popen([sys.executable, "wgp.py", "--process", "queue.zip", "--gpus", "0,1"], cwd=self.folder, stdout=subprocess.PIPE, text=True) as launcher:
            for line in launcher.stdout:
                if line.startswith("[GPU"):
                    break
            launcher.terminate()
            launcher.communicate(timeout=30)
        self.assertEqual(launcher.returncode, 1)  # it waited for the WanGPs, and they were stopped

    def test_without_gpus_nothing_changes(self):
        done, reports = self.launch("--process", "queue.zip")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(reports, [dict(argv=["--process", "queue.zip"], tasks=[1, 2, 3, 4, 5, 6],
                                        media=os.environ.get("GRADIO_TEMP_DIR"), kernels=os.environ.get("TRITON_CACHE_DIR"))])

    def test_a_dry_run_needs_one_wangp(self):
        _, reports = self.launch("--process", "queue.zip", "--gpus", "0,1", "--dry-run")
        self.assertEqual(len(reports), 1)

    def test_wrong_uses_are_refused(self):
        for options in (["--gpus", "0,1"], ["--process", "queue.zip", "--gpus", "first"], ["--process", "queue.zip", "--gpus", "1,01"]):
            with self.subTest(options):
                done, reports = self.launch(*options)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn("--gpus", done.stderr)
                self.assertEqual(reports, [])


if __name__ == "__main__":
    unittest.main()
