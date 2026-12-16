"""Offline analysis fidelity: real control flow/prompts, fake external primitives.

Run with unittest discovery from this directory. No inference/parser imports,
network, Git history, subprocess tools, or persistent analysis files are needed.
Only workspace-dependent paths are normalized when comparing process traces.
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from unittest.mock import patch

from repo_prefetch import RepoPrefetch, repository_candidates
from repo_workers import parallel_records


SOURCE = Path(__file__).with_name("vul_fix_check.py")
FUNCTIONS = {
    "all_process", "evaluate_example", "get_commit_link", "description_update",
    "patch_classify", "get_download_url", "get_line", "url_change", "get_repo",
    "call_analyze", "patch_context", "LLM_describe", "LLM_relevant", "LLM_impact",
    "LLM_analyze", "LLM_analyze_without_joern",
}
PATCH = "@@ -1,2 +1,2 @@\n-old();\n+fixed();"
FUNCTION = "int target(void) {\n  old();\n  return 0;\n}"
DESCRIPTION = "Summary of the original commit."
SCENARIOS = {
    "impact-true": {"impact": 1},
    "small-joern": {},
    "large-fallback": {"size": 0},
    "oversized-function": {"impact": 1, "length": 340000},
    "combined-local-overflow": {"impact": 1, "files": 2, "length": 180000},
    "combined-large-overflow": {"size": 0, "files": 2, "length": 180000},
    "joern-failure": {"joern": 0},
    "null-function": {"null": True},
    "no-impact-small": {"files": 2, "relevant": 0},
    "no-impact-large": {"files": 2, "relevant": 0, "size": 0},
    "no-source": {"raw": False},
    "one-relevant": {"files": 2, "ignore_last": True, "impact": 1},
}
SYSTEM_HASHES = {
    "LLM_describe": "79f3f1d37232970381abc9c7af988fb70c4c35e4c9121cbb7971e6763523d881",
    "LLM_relevant": "5159b11736d185a532d383b5bdb42edad152557197c1dc629af6a957db176766",
    "LLM_impact": "0ad6d0b02d7f12719ecfdaa41450a3d721449e74023a55b369a458c21fe47877",
    "LLM_analyze": "0996a703a5aec4d3c68c17f3a90ba888a3793f1ada5fe84ea8645e3fc528ca54",
    "LLM_analyze_without_joern": "0996a703a5aec4d3c68c17f3a90ba888a3793f1ada5fe84ea8645e3fc528ca54",
}
# Pin complete user templates and their format arguments, not just keywords.
# AST fingerprints ignore source indentation but retain exact prompt whitespace.
USER_EXPRESSION_HASHES = {
    "LLM_describe": "1c0368223b3bdd2bd2a95c4c0789bbcbe6d66fbab0dc89c94e9dbbd19a6afea2",
    "LLM_relevant": "5c9a33a6ebf6048022b69cd194eb6583b0ed2c6e5e8621a4bcf361fb5d4782c3",
    "LLM_impact": "6310c9a0f6dc308883694cf3859d7213f2fc3d7c4e9fd0ba7370ef0406b73e26",
    "LLM_analyze": "369b26246e5e729459095597a856521955ddb09fc24d6d71362986af5fbff01d",
    "LLM_analyze_without_joern": "05840b8309c7e40a1cb8a4551170ffe98e3cfe4b82af2bae945d3f93f54eb9ef",
}


def load_analysis(**namespace):
    """Compile unchanged function ASTs, never execute the module's imports/main."""
    tree = ast.parse(SOURCE.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    assert {node.name for node in nodes} == FUNCTIONS
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def analysis_evaluator(example, desc, args):
    """Top-level spawn-picklable callback; use identical mocks in both modes."""
    scenario = SCENARIOS[example["commit_id"]]
    calls = []

    def record(name, **values):
        calls.append({"name": name, **values})

    def commit_information(url, rep, options):
        record("github", url=url, owner=rep.OWNER, repo=rep.REPO,
               sha=rep.commit_id, token=options.token)
        # Both lanes must really run concurrently, not merely emulate spawning.
        if rep.commit_id == "impact-true" and getattr(options, "barrier", None):
            options.barrier.wait(timeout=20)
        files = [{"filename": f"src/{name}.c", "patch": PATCH,
                  "raw_url": (f"https://github.com/{rep.OWNER}/{rep.REPO}/raw/"
                              f"{rep.commit_id}/src/{name}.c")
                  if scenario.get("raw", True) else None}
                 for name in ("same", "ignored")[:scenario.get("files", 1)]]
        return {"files": files, "parents_sha": "parent-sha",
                "message": "Original commit message #7", "comments_url": "offline-comments"}

    def download(url, destination, options):
        record("file_download", url=url, destination=destination, token=options.token)
        Path(destination).write_text(FUNCTION)

    def get_func(path, line):
        # Exercise the actual file-existence gate and the real patch_context.
        assert Path(path).read_text() == FUNCTION
        code = "NULL" if scenario.get("null") else FUNCTION
        code = code.ljust(scenario.get("length", len(code)), " ")
        result = (code, "NULL" if scenario.get("null") else "target")
        record("get_func", path=path, line=line, result=result)
        return result

    def repo_download(url, repo, sha, options):
        destination = Path(options.local_dir) / "repos" / repo
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "caller.c").write_text(FUNCTION)
        record("repo_download", url=url, repo=repo, sha=sha,
               destination=str(destination), result=scenario.get("size", 1))
        return scenario.get("size", 1)

    def joern(cli, cpg, script):
        text = Path(script).read_text()
        record("joern", cli=cli, cpg=cpg, script=script, payload=text,
               result=scenario.get("joern", 1))
        # Real call_analyze writes the query; emulate only the external CLI.
        for destination in re.findall(r'val outputPath(?:file|func) = "([^"]+)"', text):
            value = ([{"name": "caller.c"}] if "_file_" in destination
                     else [{"lineNumber": 4}])
            Path(destination).write_text(json.dumps(value))
        return scenario.get("joern", 1)

    def openai(**settings):
        def create(**request):
            kind = sys._getframe(1).f_code.co_name
            if kind == "LLM_describe":
                content = DESCRIPTION
            elif kind == "LLM_relevant":
                relevant = scenario.get("relevant", 1)
                if scenario.get("ignore_last") and "ignored.c" in request["messages"][1]["content"]:
                    relevant = 0
                content = json.dumps({"answer": relevant, "analyze": "relevance"})
            elif kind == "LLM_impact":
                content = json.dumps({"answer": scenario.get("impact", 0)})
            else:
                content = json.dumps({"answer": 1, "analyze": f"{kind}: deterministic analysis"})
            record(kind, client=settings, request=request, response=content,
                   usage={"prompt_tokens": 11, "completion_tokens": 5})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5))
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    namespace = load_analysis(
        os=os, re=re, json=json, urlparse=urlparse, EXT_TO_LANG={"c": "c"},
        OpenAI=openai, get_commit_information=commit_information,
        file_download=download, get_func=get_func, repo_download=repo_download,
        joern_analyze_code=joern)
    # Fail closed if a future analysis change tries a real external operation.
    with patch("socket.socket", side_effect=AssertionError("network forbidden")), \
            patch("subprocess.Popen", side_effect=AssertionError("subprocess forbidden")), \
            contextlib.redirect_stdout(io.StringIO()):
        result = namespace["evaluate_example"](example, desc, args)

    def normalize(value):
        if isinstance(value, str):
            return value.replace(str(Path(args.local_dir).resolve()) + "/", "<local>/").replace(
                args.local_dir + "/", "<local>/")
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value

    return {"record": result, "calls": normalize(calls), "pid": os.getpid(),
            "cwd": str(Path.cwd()), "local_dir": args.local_dir}


class AnalysisFidelityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import multiprocessing

        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(cls.temporary.name)
        cls.args = SimpleNamespace(
            local_dir=str(root / "serial" / "local"), repo_workers=2,
            prefetch_repos=0, prefetch_workers=1, subset="offline-subset",
            model="owner/original-model", openai_api_endpoint="http://offline.invalid/v1",
            openai_api_key="fake-key", token="fake-github-token")
        # Same checkout/snippet/function names across owners stress isolation.
        cls.groups = [[{
            "repo": f"{owner}/same", "commit_id": scenario, "cve": "CVE-offline",
            "commit_message": "Dataset message (not GitHub description)",
            "diff": "Dataset diff (not downloaded patch)", "label": 0,
        } for scenario in SCENARIOS] for owner in ("alice", "bob")]
        cls.descriptions = {"CVE-offline": "Original CVE description"}
        serial = root / "serial"
        for name in ("repos", "calls", "result"):
            (Path(cls.args.local_dir) / name).mkdir(parents=True, exist_ok=True)
        cls.serial = []
        with contextlib.chdir(serial), RepoPrefetch([], cls.args.local_dir) as prefetch:
            cls.args.repo_prefetch = prefetch
            for example in repository_candidates(
                    [row for group in cls.groups for row in group], prefetch):
                cls.serial.append(analysis_evaluator(example, cls.descriptions[example["cve"]], cls.args))
            del cls.args.repo_prefetch
        cls.args.local_dir = str(root / "parallel-local")
        cls.args.barrier = multiprocessing.get_context("spawn").Barrier(2)
        # Workers start from a clean temporary parent, never the source tree.
        with contextlib.chdir(root):
            records = parallel_records(cls.groups, cls.descriptions, cls.args, analysis_evaluator)
            try:
                cls.parallel = list(records)
            finally:
                records.close()

    def test_serial_and_spawned_analysis_records_and_call_payloads_match(self):
        key = lambda row: (row["record"]["input"]["repo"], row["record"]["input"]["commit_id"])
        self.assertEqual(len(self.parallel), 2 * len(SCENARIOS))
        expected = sorted(self.serial, key=key)
        actual = sorted(self.parallel, key=key)
        for serial, parallel in zip(expected, actual):
            with self.subTest(candidate=key(serial)):
                self.assertEqual(parallel["record"], serial["record"])
                self.assertEqual(parallel["calls"], serial["calls"])
                self.assertIsNone(parallel["record"]["output"]["error"])
        self.assertEqual(len({row["pid"] for row in self.parallel}), 2)
        self.assertNotIn(os.getpid(), {row["pid"] for row in self.parallel})
        self.assertEqual(len({row["cwd"] for row in self.parallel}), 2)
        self.assertTrue(all(row["local_dir"] == "tmp" for row in self.parallel))
        for group in self.groups:
            self.assertEqual(
                [row["record"]["input"]["commit_id"] for row in self.parallel
                 if row["record"]["input"]["repo"] == group[0]["repo"]],
                [example["commit_id"] for example in group])
        for cwd in {row["cwd"] for row in self.parallel}:
            self.assertTrue((Path(cwd) / "calls_query.sc").is_file())
            self.assertEqual(list((Path(cwd) / "tmp" / "repos").iterdir()), [])
        self.assertFalse((Path(self.args.local_dir).parent / "calls_query.sc").exists())

    def test_original_branch_decisions_and_analysis_arguments(self):
        for row in self.parallel:
            name = row["record"]["input"]["commit_id"]
            config = SCENARIOS[name]
            calls = row["calls"]
            named = lambda kind: [call for call in calls if call["name"] == kind]
            with self.subTest(scenario=name, repo=row["record"]["input"]["repo"]):
                final = calls[-1]
                no_impact = name.startswith("no-impact") or name == "no-source"
                local = config.get("impact") == 1 or config.get("size") == 0
                expected_kind = "LLM_analyze_without_joern" if local else "LLM_analyze"
                self.assertEqual(final["name"], expected_kind)
                selected = 1 if config.get("ignore_last") else config.get("files", 1)
                impact_count = 0 if no_impact else selected
                self.assertEqual(len(named("LLM_impact")), impact_count)
                self.assertEqual(len(named("repo_download")),
                                 2 if no_impact else int(not config.get("impact", 0)))
                joern_count = (2 if name == "no-impact-small" else
                               int(not local and name not in {"null-function", "no-source"}))
                self.assertEqual(len(named("joern")), joern_count)
                self.assertEqual(len(named("LLM_relevant")),
                                 config.get("files", 1) if config.get("files", 1) > 1 else 0)
                user = final["request"]["messages"][1]["content"]
                # Only Joern branches append the patches a second time; with
                # no source there was no initial append in the extraction loop.
                copies = selected if local or name == "no-source" else 2 * selected
                self.assertIn(str([PATCH] * copies), user)
                if local:
                    functions = ("" if "overflow" in name else [] if name == "oversized-function"
                                 else [FUNCTION] * selected)
                    self.assertIn(f"3. Function where the patch is located: {functions}\n", user)
                else:
                    context = ({} if name == "no-source" else
                               {"NULL": "NULL"} if name == "null-function" else
                               {"target": "NULL"} if name == "joern-failure" else
                               {"target": [FUNCTION]})
                    self.assertIn(f"3. Function contexts that may be affected by patches: {context}\n", user)
                if name == "oversized-function":
                    self.assertIn("3. Function where patch is located: \n",
                                  named("LLM_impact")[0]["request"]["messages"][1]["content"])
                self.assertEqual(row["record"]["output"]["analysis"],
                                 f"{expected_kind}: deterministic analysis")
                self.assertEqual(row["record"]["output"]["vulnerability_fix"], 1)

    def test_prompts_model_settings_usage_and_dataset_fields_are_preserved(self):
        tree = ast.parse(SOURCE.read_text())
        for function in tree.body:
            if isinstance(function, ast.FunctionDef) and function.name in USER_EXPRESSION_HASHES:
                expression = next(node.value for node in ast.walk(function)
                                  if isinstance(node, ast.Assign) and any(
                                      isinstance(target, ast.Name) and target.id == "user_prompt"
                                      for target in node.targets))
                fingerprint = hashlib.sha256(ast.dump(expression, include_attributes=False).encode()).hexdigest()
                self.assertEqual(fingerprint, USER_EXPRESSION_HASHES[function.name], function.name)
        seen = set()
        for row in self.parallel:
            llm_calls = [call for call in row["calls"] if call["name"].startswith("LLM_")]
            for call in llm_calls:
                seen.add(call["name"])
                request = call["request"]
                self.assertEqual(call["client"], {"api_key": "fake-key", "base_url": self.args.openai_api_endpoint})
                self.assertEqual({key: value for key, value in request.items() if key != "messages"},
                                 {"model": self.args.model, "max_tokens": 1024,
                                  "temperature": 0.7, "stream": False})
                self.assertEqual([message["role"] for message in request["messages"]], ["system", "user"])
                self.assertEqual(hashlib.sha256(request["messages"][0]["content"].encode()).hexdigest(),
                                 SYSTEM_HASHES[call["name"]])
                user = request["messages"][1]["content"]
                self.assertIn("Original commit message #7" if call["name"] in {"LLM_describe", "LLM_relevant"}
                              else DESCRIPTION, user)
                self.assertNotIn("Original CVE description", user)
            record = row["record"]
            self.assertEqual(record["metadata"], {
                "description": self.args.subset, "model": self.args.model,
                "usage": {"input_tokens": 11 * len(llm_calls), "output_tokens": 5 * len(llm_calls)}})
            original = next(example for group in self.groups for example in group
                            if example["repo"] == record["input"]["repo"]
                            and example["commit_id"] == record["input"]["commit_id"])
            self.assertEqual(record["input"], {**original, "desc": self.descriptions[original["cve"]]})
            downloads = [call for call in row["calls"] if call["name"] == "file_download"]
            for download in downloads:
                self.assertIn("/raw/parent-sha/", download["url"])
                self.assertTrue(download["destination"].startswith("<local>/result/same/"))
            for call in row["calls"]:
                if call["name"] == "repo_download":
                    self.assertEqual(call["sha"], "parent-sha")
                    self.assertEqual(call["url"], f"https://github.com/{original['repo']}.git")
                elif call["name"] == "joern":
                    self.assertEqual((call["cli"], call["cpg"], call["script"]),
                                     ("joern", "<local>/repos/same/cpg.bin", "calls_query.sc"))
                    self.assertIn('importCode(inputPath="<local>/repos/same", projectName="same")', call["payload"])
        self.assertEqual(seen, set(SYSTEM_HASHES))


if __name__ == "__main__":
    unittest.main()