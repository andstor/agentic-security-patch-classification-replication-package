"""Offline tests: no model, datasets, GitHub, or Joern required."""

import ast
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from repo_prefetch import RepoPrefetch, group_by_repository, repository_candidates


class CandidateDataset(list):
    """Minimal Dataset-compatible indexing/select for offline ordering tests."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)

    def select(self, indices):
        return CandidateDataset(self[index] for index in indices)

    def filter(self, predicate, **kwargs):
        return CandidateDataset(row for row in self if predicate(row))


class RepoPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_disabled_has_no_executor_or_cache(self):
        with RepoPrefetch([], self.root) as prefetch:
            prefetch.advance(0)
            prefetch.install("https://github.com/o/r.git", self.root / "repos/r")
            self.assertIsNone(prefetch.executor)
        self.assertFalse((self.root / "repo-prefetch").exists())

    def test_lookahead_deduplicates_and_limits_workers(self):
        with RepoPrefetch(["a/r", "a/r", "b/r", "c/r"], self.root, 2, 2) as prefetch:
            with patch.object(prefetch, "_clone", return_value=None):
                prefetch.advance(0)
                self.assertEqual(set(prefetch.futures), {"a/r", "b/r"})
                self.assertEqual(prefetch.executor._max_workers, 2)
            self.assertNotEqual(prefetch.cache_path("a/r"), prefetch.cache_path("b/r"))

    def test_failed_clone_falls_back_and_cleans_temporary_directory(self):
        with RepoPrefetch(["a/r"], self.root, 1) as prefetch:
            with patch("repo_prefetch.subprocess.run", side_effect=OSError("offline")):
                prefetch.advance(0)
                with self.assertLogs(level="WARNING"):
                    prefetch.install("https://github.com/a/r.git", self.root / "repos/r")
            self.assertIn("a/r", prefetch.failed)
            self.assertFalse((self.root / "repos/r").exists())
            self.assertEqual(list((self.root / "repo-prefetch").iterdir()), [])

    def test_real_clone_promoted_and_checked_out_by_existing_download(self):
        origin = self.root / "origin"
        origin.mkdir()
        run = subprocess.run

        def git(*args):
            return run(["git", *args], cwd=origin, check=True, capture_output=True, text=True)

        git("init")
        (origin / "sample.txt").write_text("original\n")
        git("add", "sample.txt")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "-m", "initial")
        sha = git("rev-parse", "HEAD").stdout.strip()

        def local_clone(command, **kwargs):
            self.assertIn("--no-checkout", command)
            command = [str(origin) if item == "https://github.com/a/r.git" else item
                       for item in command]
            return run(command, **kwargs)

        # Load just the real integration function without importing heavy dependencies.
        source = Path(__file__).with_name("vul_fix_check.py").read_text()
        node = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "repo_download")
        namespace = {"os": os, "subprocess": subprocess,
                     "judge_folder_if_smaller_than_1gb": lambda path: 1}
        exec(compile(ast.Module(body=[node], type_ignores=[]), source, "exec"), namespace)

        with RepoPrefetch(["a/r"], self.root, 1) as prefetch:
            with patch("repo_prefetch.subprocess.run", side_effect=local_clone):
                prefetch.advance(0)
                cached = prefetch.futures["a/r"].result()
            self.assertFalse((cached / "sample.txt").exists())
            args = SimpleNamespace(local_dir=str(self.root), repo_prefetch=prefetch)
            result = namespace["repo_download"]("https://github.com/a/r.git", "r", sha, args)
            self.assertEqual(result, 1)
            self.assertEqual((self.root / "repos/r/sample.txt").read_text(), "original\n")
            self.assertFalse(cached.exists())
            # Low-space deletion is safe: a later candidate can prefetch again.
            import shutil
            shutil.rmtree(self.root / "repos/r")
            with patch("repo_prefetch.subprocess.run", side_effect=local_clone):
                prefetch.advance(0)
                prefetch.futures["a/r"].result()

    def test_invalid_configuration(self):
        for lookahead, workers in [(-1, 2), (1, 0)]:
            with self.assertRaises(ValueError):
                RepoPrefetch([], self.root, lookahead, workers)

    def test_existing_checkout_is_not_modified_or_cloned(self):
        target = self.root / "repos/r"
        target.mkdir(parents=True)
        (target / "keep").write_text("local work")
        with RepoPrefetch(["a/r"], self.root, 1) as prefetch:
            with patch.object(prefetch, "_clone") as clone:
                prefetch.advance(0)
                prefetch.install("https://github.com/a/r.git", target)
                clone.assert_not_called()
        self.assertEqual((target / "keep").read_text(), "local work")

    def test_obsolete_queued_clones_are_cancelled(self):
        started, release = Event(), Event()

        def clone(repo):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test worker was not released")

        with RepoPrefetch(["a/r", "b/r", "c/r", "d/r"], self.root, 2, 1) as prefetch:
            with patch.object(prefetch, "_clone", side_effect=clone):
                try:
                    prefetch.advance(0)
                    self.assertTrue(started.wait(timeout=5))
                    queued = prefetch.futures["b/r"]
                    prefetch.advance(2)
                    self.assertTrue(queued.cancelled())
                    self.assertEqual(set(prefetch.futures), {"a/r", "c/r", "d/r"})
                finally:
                    release.set()

    def test_grouping_is_stable_and_preserves_every_candidate(self):
        dataset = CandidateDataset([
            {"repo": "b/r", "id": 1}, {"repo": "a/r", "id": 2},
            {"repo": "b/r", "id": 3}, {"repo": "c/r", "id": 4},
            {"repo": "a/r", "id": 5},
        ])
        grouped = group_by_repository(dataset)
        self.assertEqual(grouped["id"], [1, 3, 2, 5, 4])
        self.assertEqual(len(grouped), len(dataset))
        self.assertEqual(group_by_repository(CandidateDataset()), [])

    def test_cleanup_happens_after_last_candidate_without_prefetch(self):
        dataset = CandidateDataset([
            {"repo": "a/first"}, {"repo": "a/first"}, {"repo": "b/second"},
        ])
        first = self.root / "repos/first"
        second = self.root / "repos/second"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        with RepoPrefetch([], self.root) as prefetch:
            examples = repository_candidates(dataset, prefetch)
            next(examples)
            self.assertTrue(first.exists())
            next(examples)
            self.assertTrue(first.exists())
            next(examples)
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertEqual(list(examples), [])
            self.assertFalse(second.exists())

    def test_interruption_preserves_current_group(self):
        target = self.root / "repos/r"
        target.mkdir(parents=True)
        with RepoPrefetch([], self.root) as prefetch:
            examples = repository_candidates([{"repo": "a/r"}], prefetch)
            next(examples)
            examples.close()
        self.assertTrue(target.exists())

    def test_cleanup_waits_for_running_clone_then_removes_cache(self):
        prefetch = RepoPrefetch([], self.root)
        cached = prefetch.cache_path("a/r")
        future = Mock()
        future.cancel.return_value = False
        future.result.side_effect = lambda: cached.mkdir(parents=True)
        prefetch.futures["a/r"] = future
        prefetch.finish("a/r")
        future.result.assert_called_once()
        self.assertFalse(cached.exists())
        self.assertNotIn("a/r", prefetch.futures)

    def test_unused_prefetch_removed_even_without_active_checkout(self):
        with RepoPrefetch(["a/r"], self.root, 1) as prefetch:
            cached = prefetch.cache_path("a/r")
            cached.mkdir()
            (cached / ".git").mkdir()
            self.assertEqual(list(repository_candidates([{"repo": "a/r"}], prefetch)),
                             [{"repo": "a/r"}])
            self.assertFalse(cached.exists())

    def test_evaluator_groups_after_resume_and_cleans_errors_and_missing_cves(self):
        source = Path(__file__).with_name("vul_fix_check.py").read_text()
        nodes = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in {"main", "evaluate_candidates", "evaluate_example", "append_record"}]
        candidates = CandidateDataset([
            {"repo": repo, "commit_id": str(index), "cve": cve,
             "commit_message": "message", "diff": "diff", "label": 0}
            for index, (repo, cve) in enumerate([
                ("a/first", "CVE"), ("b/second", "CVE"),
                ("a/first", "CVE"), ("a/first", "missing"),
            ])
        ])
        output = self.root / "out"
        output.mkdir()
        output_file = output / "test_model.jsonl"
        output_file.write_text(json.dumps({"input": candidates[0]}) + "\n")
        processed = []

        def analyze(url, usage, args):
            repo = url.split("/commit/")[0].rsplit("/", 1)[-1]
            (Path(args.local_dir) / "repos" / repo).mkdir(exist_ok=True)
            processed.append(url)
            raise RuntimeError("synthetic analysis failure")

        namespace = {
            "os": os, "json": json, "RepoPrefetch": RepoPrefetch,
            "group_by_repository": group_by_repository,
            "repository_candidates": repository_candidates,
            "tqdm": lambda iterable, **kwargs: iterable,
            "all_process": analyze,
            "load_dataset": lambda name, *args, **kwargs: (
                {"test": CandidateDataset([{"cve": "CVE", "desc": "description"}])}
                if name.endswith("cvevc_cve") else candidates),
            "concatenate_datasets": lambda values: CandidateDataset(
                row for dataset in values for row in dataset),
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "evaluator", "exec"), namespace)
        args = SimpleNamespace(model="owner/model", subset="test", output_dir=str(output),
                               local_dir=str(self.root), prefetch_repos=0,
                               prefetch_workers=2, low_space=False)
        namespace["main"](args)
        records = [json.loads(line) for line in output_file.read_text().splitlines()]
        self.assertEqual([row["input"]["commit_id"] for row in records], ["0", "1", "2"])
        self.assertEqual(len(processed), 2)
        self.assertTrue(all(row["output"]["error"] for row in records[1:]))
        self.assertEqual(list((self.root / "repos").iterdir()), [])


if __name__ == "__main__":
    unittest.main()