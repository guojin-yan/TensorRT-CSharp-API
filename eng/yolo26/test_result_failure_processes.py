"""Negative controls for post-exit memory qualification and owned cleanup."""

from pathlib import Path
import tempfile
import unittest

from result_failure_processes import finish_root, owned_remove, post_exit_within_policy


class ResultFailureProcessControls(unittest.TestCase):
    def test_requires_three_samples_inside_growth_limit(self):
        values = [{"usedMiB": value} for value in (700, 710, 764)]
        self.assertTrue(post_exit_within_policy(values, 700, 64, 1, 30))
        values[-1]["usedMiB"] = 765
        self.assertFalse(post_exit_within_policy(values, 700, 64, 1, 30))
        self.assertFalse(post_exit_within_policy(values[:2], 700, 64, 1, 30))

    def test_rejects_convergence_after_deadline(self):
        values = [{"usedMiB": 700}] * 3
        self.assertTrue(post_exit_within_policy(values, 700, 64, 30, 30))
        self.assertFalse(post_exit_within_policy(values, 700, 64, 30.001, 30))

    def test_zero_deadline_keeps_immediate_sampling_mode(self):
        values = [{"usedMiB": 700}] * 3
        self.assertTrue(post_exit_within_policy(values, 700, 64, 1, 0))

    def test_foreign_owner_prevents_deletion(self):
        with tempfile.TemporaryDirectory(prefix="result-failure-owner-") as temporary:
            parent = Path(temporary).resolve()
            work = parent / "worker"
            work.mkdir()
            (work / "owner.txt").write_text("foreign-owner", encoding="utf-8")
            (work / "keep.bin").write_bytes(b"retained")
            with self.assertRaisesRegex(RuntimeError, "owner changed"):
                owned_remove(work, parent, "expected-owner")
            self.assertEqual((work / "keep.bin").read_bytes(), b"retained")

    def test_outside_parent_prevents_deletion(self):
        with tempfile.TemporaryDirectory(prefix="result-failure-parent-") as temporary:
            parent = Path(temporary).resolve()
            expected_parent = parent / "expected"
            expected_parent.mkdir()
            foreign = parent / "foreign"
            foreign.mkdir()
            (foreign / "owner.txt").write_text("owner", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "escaped its parent"):
                owned_remove(foreign, expected_parent, "owner")
            self.assertTrue(foreign.exists())

    def test_parent_cleanup_preserves_unverified_worker(self):
        with tempfile.TemporaryDirectory(prefix="result-failure-nested-") as temporary:
            parent = Path(temporary).resolve()
            root = parent / "matrix"
            root.mkdir()
            (root / "owner.txt").write_text("matrix-owner", encoding="utf-8")
            worker = root / "worker"
            worker.mkdir()
            (worker / "owner.txt").write_text("foreign-owner", encoding="utf-8")
            result = finish_root(root, "matrix-owner")
            self.assertFalse(result["removed"])
            self.assertEqual((worker / "owner.txt").read_text(encoding="utf-8"), "foreign-owner")


if __name__ == "__main__":
    unittest.main()
