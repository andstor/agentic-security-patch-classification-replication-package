"""Offline fidelity and real spawn-process tests, without inference dependencies."""

import ast
import contextlib
import json
import multiprocessing
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from repo_prefetch import RepoPrefetch, group_by_repository, repository_candidates
from repo_workers import _stop_process_tree, parallel_records


SOURCE = Path(__file__).with_name("vul_fix_check.py")


def load_functions(names, source=None, **namespace):
    tree = ast.parse(SOURCE.read_text() if source is None else source)
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def fake_analysis(url, usage, args):
    """Record inputs and exercise checkout/query/snippet name collisions."""
    commit = url.rsplit("/", 1)[-1]
    repo = url.split("github.com/", 1)[1].split("/commit/", 1)[0]
    checkout = Path(args.local_dir) / "repos" / repo.split("/")[-1]
    checkout.mkdir(exist_ok=True)
    query = Path("calls_query.sc")
    query.write_text(repo)
    snippet = Path(args.local_dir) / "result" / "same.c"
    snippet.write_text(repo)
    calls = Path(args.local_dir) / "calls" / "same_func.json"
    calls.write_text(repo)
    if getattr(args, "barrier", None) is not None and commit.endswith("1"):
        args.barrier.wait(timeout=15)
    assert query.read_text() == snippet.read_text() == calls.read_text() == repo
    # A separate trace per process verifies within-repository request order.
    with open(Path(args.trace) / f"{os.getpid()}.jsonl", "a") as trace:
        trace.write(json.dumps({"url": url, "model": args.model,
                                "endpoint": args.openai_api_endpoint,
                                "cwd": str(Path.cwd())}) + "\n")
    usage["input_tokens"] += 7
    if commit == "error":
        raise ValueError("synthetic failure")
    usage["output_tokens"] += 3
    if commit == "partial":
        return {"analyze": "partial analysis"}
    return {"analyze": f"analysis {commit}", "answer": commit.endswith("1")}


def mock_evaluate(example, desc, args):
    namespace = load_functions({"evaluate_example"}, all_process=fake_analysis)
    return namespace["evaluate_example"](example, desc, args)


def prefetch_evaluate(example, desc, args):
    checkout = Path(args.local_dir) / "repos" / example["repo"].split("/")[-1]
    args.repo_prefetch.install(f"https://github.com/{example['repo']}.git", checkout)
    assert (checkout / ".git").is_dir()
    return mock_evaluate(example, desc, args)


def crashing_evaluate(example, desc, args):
    os._exit(9)


def raising_evaluate(example, desc, args):
    raise RuntimeError("outside per-candidate analysis")


def interruptible_evaluate(example, desc, args):
    if example["commit_id"] == "blocked":
        args.block_started.set()
        if not args.release.wait(timeout=15):
            raise RuntimeError("parent failed to interrupt the worker")
    return mock_evaluate(example, desc, args)


def legacy_evaluate_candidates(candidates, cves, index, output, args):
    """Frozen serial loop from 3acc0fb; independent of the refactored builder."""
    for example in repository_candidates(candidates, args.repo_prefetch):
        analysis = vulnerability_fix = error = None
        url = f"https://github.com/{example['repo']}/commit/{example['commit_id']}"
        try:
            desc = cves[index[example["cve"]]]["desc"]
        except KeyError:
            continue
        try:
            usage = {"input_tokens": 0, "output_tokens": 0}
            result = fake_analysis(url, usage, args)
            analysis = result["analyze"]
            vulnerability_fix = result["answer"]
        except Exception as exc:
            error = str(exc)
        with open(output, "a") as stream:
            stream.write(json.dumps({
                "input": {
                    "cve": example["cve"], "desc": desc, "repo": example["repo"],
                    "commit_id": example["commit_id"],
                    "commit_message": example["commit_message"],
                    "diff": example["diff"], "label": example["label"],
                },
                "output": {"analysis": analysis, "vulnerability_fix": vulnerability_fix,
                           "error": error},
                "metadata": {"description": args.subset, "model": args.model, "usage": usage},
            }) + "\n")
            stream.flush()


class Dataset(list):
    def __getitem__(self, key):
        return [row[key] for row in self] if isinstance(key, str) else super().__getitem__(key)

    def select(self, indices):
        return Dataset(self[index] for index in indices)

    def filter(self, predicate, **kwargs):
        return Dataset(row for row in self if predicate(row))


class RepositoryWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        trace = self.root / "trace"
        trace.mkdir()
        self.args = SimpleNamespace(
            local_dir=str(self.root / "local"), repo_workers=2,
            prefetch_repos=0, prefetch_workers=1, subset="test", model="owner/model",
            openai_api_endpoint="http://same-server/v1", trace=str(trace),
        )

    def example(self, repo, commit, cve="CVE"):
        return {"repo": repo, "commit_id": commit, "cve": cve,
                "commit_message": "original message", "diff": "original diff", "label": 1}

    def test_spawn_fidelity_isolation_order_cleanup_and_parent_writer(self):
        groups = [
            [self.example("alice/same", "a1"), self.example("alice/same", "partial"),
             self.example("alice/same", "error"), self.example("alice/same", "skip", "MISSING")],
            [self.example("bob/same", "b1"), self.example("bob/same", "b2")],
            [self.example("carol/third", "c2")],
        ]
        self.args.barrier = multiprocessing.get_context("spawn").Barrier(2)
        namespace = load_functions({"append_record"}, json=json)
        output = self.root / "output.jsonl"
        actual = []
        records = parallel_records(groups, {"CVE": "original description"},
                                   self.args, mock_evaluate)
        try:
            for record in records:
                if record is not None:
                    actual.append(record)
                    namespace["append_record"](output, record)
                    self.assertEqual(len(output.read_text().splitlines()), len(actual))
        finally:
            records.close()
        self.assertEqual(len(actual), 6)
        self.assertEqual([json.loads(line) for line in output.read_text().splitlines()], actual)
        parallel_traces = [json.loads(line) for path in Path(self.args.trace).glob("*.jsonl")
                           for line in path.read_text().splitlines()]
        self.assertEqual(len({row["cwd"] for row in parallel_traces}), 2)
        for group in groups:
            repo = group[0]["repo"]
            self.assertEqual(
                [row["input"]["commit_id"] for row in actual if row["input"]["repo"] == repo],
                [row["commit_id"] for row in group if row["cve"] == "CVE"],
            )
        # Compare with the pre-refactor serial loop (frozen from the prior commit).
        self.args.barrier = None
        serial = self.root / "serial"
        serial.mkdir()
        self.args.local_dir = str(serial / "tmp")
        for name in ("repos", "calls", "result"):
            (Path(self.args.local_dir) / name).mkdir(parents=True, exist_ok=True)
        serial_output = serial / "output.jsonl"
        with contextlib.chdir(serial), RepoPrefetch([], self.args.local_dir) as prefetch:
            self.args.repo_prefetch = prefetch
            legacy_evaluate_candidates(
                Dataset(row for group in groups for row in group),
                [{"desc": "original description"}], {"CVE": 0}, serial_output, self.args,
            )
        expected = [json.loads(line) for line in serial_output.read_text().splitlines()]
        key = lambda row: (row["input"]["repo"], row["input"]["commit_id"])
        self.assertEqual(sorted(actual, key=key), sorted(expected, key=key))
        self.assertTrue(all(not list(path.iterdir()) for path in
                            (self.root / "local" / "workers").glob("*/tmp/repos")))
        self.assertFalse((self.root / "local" / "calls_query.sc").exists())

    def test_worker_crashes_and_callback_errors_are_not_classifications(self):
        group = [[self.example("alice/same", "a1")]]
        for evaluate in (crashing_evaluate, raising_evaluate):
            with self.subTest(evaluate=evaluate.__name__), self.assertRaises(RuntimeError):
                list(parallel_records(group, {"CVE": "desc"}, self.args, evaluate))
        self.assertEqual(multiprocessing.active_children(), [])

    def test_parallel_main_resumes_before_grouping_and_skips_errors_on_rerun(self):
        candidates = Dataset([
            self.example("alice/same", "done"),
            self.example("bob/same", "b1"),
            self.example("alice/same", "a1"),
            self.example("alice/same", "error"),
            self.example("bob/same", "missing", "MISSING"),
        ])
        output = self.root / "out"
        output.mkdir()
        self.args.output_dir = str(output)
        path = output / "test_model.jsonl"
        path.write_text(json.dumps({"input": candidates[0]}) + "\n")
        observed_groups = []

        def run_parallel(groups, descriptions, args, evaluate):
            observed_groups.append([[row["commit_id"] for row in group] for group in groups])
            return parallel_records(groups, descriptions, args, mock_evaluate)

        namespace = load_functions(
            {"main", "append_record", "evaluate_example"}, os=os, json=json,
            tqdm=lambda iterable, **kwargs: iterable,
            group_by_repository=group_by_repository, parallel_records=run_parallel,
            load_dataset=lambda name, *args, **kwargs: (
                {"test": Dataset([{"cve": "CVE", "desc": "description"}])}
                if name.endswith("cvevc_cve") else candidates),
            concatenate_datasets=lambda datasets: Dataset(row for ds in datasets for row in ds),
        )
        namespace["main"](self.args)
        saved = path.read_text()
        records = [json.loads(line) for line in saved.splitlines()]
        self.assertEqual(observed_groups[0], [["b1", "missing"], ["a1", "error"]])
        self.assertEqual({row["input"]["commit_id"] for row in records},
                         {"done", "a1", "b1", "error"})
        self.assertTrue(next(row for row in records if row["input"]["commit_id"] == "error")
                        ["output"]["error"])
        namespace["main"](self.args)
        self.assertEqual(path.read_text(), saved)
        self.assertEqual(observed_groups[1], [["missing"]])

    def test_interruption_preserves_active_checkout_and_written_record(self):
        context = multiprocessing.get_context("spawn")
        self.args.block_started = context.Event()
        self.args.release = context.Event()
        groups = [[self.example("alice/same", "a1"),
                   self.example("alice/same", "blocked")]]
        records = parallel_records(groups, {"CVE": "desc"}, self.args, interruptible_evaluate)
        namespace = load_functions({"append_record"}, json=json)
        output = self.root / "interrupted.jsonl"
        try:
            namespace["append_record"](output, next(records))
            self.assertTrue(self.args.block_started.wait(timeout=15))
        finally:
            records.close()
        self.assertEqual(multiprocessing.active_children(), [])
        self.assertEqual(json.loads(output.read_text())["input"]["commit_id"], "a1")
        self.assertEqual(len(list((self.root / "local" / "workers")
                                  .glob("*/tmp/repos/same"))), 1)

    def test_prefetch_is_promoted_and_cleaned_in_each_lane(self):
        origin = self.root / "origin"
        origin.mkdir()
        subprocess.run(["git", "init", "-q", str(origin)], check=True)
        (origin / "source.c").write_text("int original;\n")
        subprocess.run(["git", "-C", str(origin), "add", "source.c"], check=True)
        subprocess.run(["git", "-C", str(origin), "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"],
                       check=True)
        self.args.prefetch_repos = 2
        groups = [[self.example(repo, commit)] for repo, commit in
                  (("alice/same", "a1"), ("bob/same", "b1"), ("carol/third", "c2"))]
        # Git configuration is deliberately inherited through the worker's HOME
        # and environment. Redirect the GitHub origin prefix to a local fixture.
        count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
        env = {"GIT_CONFIG_COUNT": str(count + 3)}
        for offset, group in enumerate(groups):
            env[f"GIT_CONFIG_KEY_{count + offset}"] = f"url.{origin.as_uri()}.insteadOf"
            env[f"GIT_CONFIG_VALUE_{count + offset}"] = (
                f"https://github.com/{group[0]['repo']}.git")
        with mock.patch.dict(os.environ, env):
            result = list(parallel_records(groups, {"CVE": "desc"},
                                           self.args, prefetch_evaluate))
        self.assertEqual(len(result), 3)
        for name in ("repos", "repo-prefetch"):
            paths = list((self.root / "local" / "workers").glob(f"*/tmp/{name}"))
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(not list(path.iterdir()) for path in paths))

    def test_empty_work_creates_no_processes(self):
        self.assertEqual(list(parallel_records([], {}, self.args, mock_evaluate)), [])
        self.assertFalse(Path(self.args.local_dir).exists())

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_dead_worker_group_is_still_terminated(self):
        process = mock.Mock(pid=12345678)
        process.is_alive.return_value = False
        with mock.patch("repo_workers.os.killpg") as kill:
            _stop_process_tree(process)
            _stop_process_tree(process, force=True)
        self.assertEqual([call.args[0] for call in kill.call_args_list], [process.pid] * 2)
        process.terminate.assert_not_called()
        process.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()