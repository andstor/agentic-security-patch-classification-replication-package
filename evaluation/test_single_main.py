"""Offline CLI regression tests; no dataset downloads, NVD, or model endpoint."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import pickle
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

SPEC = importlib.util.spec_from_file_location("single_main", Path(__file__).with_name("single-main.py"))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

PREDICTION = {"answer": True, "confidence": 4, "explanation": "The patch fixes the reported bounds check."}
EXAMPLE = {
    "cve": "CVE-2024-1234", "commit_id": "abc123", "repo": "owner/repo",
    "commit_message": "Fix bounds", "diff": "+ if (index >= size) return;\n",
    "label": 1,
}


def response(content=None, finish_reason="stop"):
    content = json.dumps(PREDICTION) if content is None else content
    dumped = {
        "id": "chatcmpl-test", "model": "test/model",
        "choices": [{"finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
    }
    result = Mock()
    result.choices = [SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))]
    result.model_dump.return_value = dumped
    return result


class SinglePassTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.args = runner.parse_args([
            "--output-dir", str(self.directory), "--model", "test/model",
            "--openai-api-key", "private-test-key",
        ])
        self.client = Mock()
        self.client.chat.completions.create.return_value = response()
        self.tool = Mock()
        self.tool.forward.return_value = "A full CVE report, with CWE and CVSS information."
        self.reports = runner.ReportCache(tool=self.tool)

    def run_rows(self, rows):
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            return runner.run(self.args, rows, self.client, self.reports)

    def test_prompts_and_parser_match_notebook(self):
        notebook = json.loads(Path(__file__).with_name("single-eval.ipynb").read_text())
        expected = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = cell["source"]
            source = "".join(lines) if any(line.endswith("\n") for line in lines) else "\n".join(lines)
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in {"SYSTEM_PROMPT", "USER_PROMPT"}:
                            expected[target.id] = ast.literal_eval(node.value)
                elif isinstance(node, ast.FunctionDef) and node.name == "parse_prediction":
                    expected["parser"] = ast.dump(node, include_attributes=False)
        self.assertEqual(runner.SYSTEM_PROMPT, expected["SYSTEM_PROMPT"])
        self.assertEqual(runner.USER_PROMPT, expected["USER_PROMPT"])
        module = ast.parse(Path(runner.__file__).read_text())
        actual = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "parse_prediction")
        self.assertEqual(ast.dump(actual, include_attributes=False), expected["parser"])

    def test_single_call_exact_evidence_no_labels_or_tools(self):
        output, raw = runner.evaluate(EXAMPLE, self.client, self.reports, self.args)
        self.assertEqual(output, {**PREDICTION, "error": None})
        self.client.chat.completions.create.assert_called_once_with(**raw["request"])
        self.assertEqual(set(raw["request"]), {"model", "messages", "temperature", "max_tokens"})
        self.assertEqual(raw["request"]["temperature"], 0.0)
        self.assertEqual(raw["request"]["max_tokens"], 4096)
        self.assertEqual(raw["messages"][1]["content"], runner.USER_PROMPT.format(
            cve_id=EXAMPLE["cve"], report=self.tool.forward.return_value, diff=EXAMPLE["diff"]))
        self.assertNotIn('"label"', json.dumps(raw["request"]))
        self.assertNotIn("private-test-key", json.dumps(raw))
        self.assertEqual(raw["response"]["usage"]["total_tokens"], 50)

    def test_parser_validation(self):
        self.assertEqual(runner.parse_prediction("```json\n" + json.dumps(PREDICTION) + "\n```"), {**PREDICTION, "error": None})
        for value in (
            {**PREDICTION, "answer": 1}, {**PREDICTION, "confidence": True},
            {**PREDICTION, "confidence": 0}, {**PREDICTION, "confidence": 6},
            {**PREDICTION, "explanation": " "}, {**PREDICTION, "extra": "field"}, [],
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.parse_prediction(json.dumps(value))

    def test_response_failures_preserve_raw_without_repair(self):
        for content, finish in (("not JSON", "stop"), (json.dumps(PREDICTION), "length")):
            with self.subTest(content=content, finish=finish):
                self.client.reset_mock()
                self.client.chat.completions.create.return_value = response(content, finish)
                output, raw = runner.evaluate(EXAMPLE, self.client, self.reports, self.args)
                self.client.chat.completions.create.assert_called_once()
                self.assertIsNotNone(output["error"])
                self.assertEqual(raw["response"]["choices"][0]["message"]["content"], content)
                self.assertEqual(raw["error"], output["error"])
                self.assertTrue(all(output[name] is None for name in PREDICTION))

    def test_request_failure_is_not_retried(self):
        self.client.chat.completions.create.side_effect = ConnectionError("offline endpoint")
        output, raw = runner.evaluate(EXAMPLE, self.client, self.reports, self.args)
        self.client.chat.completions.create.assert_called_once()
        self.assertEqual(output["error"], "ConnectionError: offline endpoint")
        self.assertIsNone(raw["response"])
        self.assertIsNotNone(raw["request"])

    def test_missing_diff_or_report_makes_no_model_call(self):
        output, _ = runner.evaluate({**EXAMPLE, "diff": ""}, self.client, self.reports, self.args)
        self.assertIn("no commit diff", output["error"])
        for report in ("", "Error fetching CVE details: offline", "CVE not yet in NVD - No details available", None):
            with self.subTest(report=report):
                reports = runner.ReportCache(tool=Mock())
                reports.tool.forward.return_value = report
                output, _ = runner.evaluate(EXAMPLE, self.client, reports, self.args)
                self.assertIn("CVE report unavailable", output["error"])
                self.assertEqual(reports.cache, {})
                reports.tool.forward.return_value = "Available report"
                self.assertEqual(reports.get(EXAMPLE["cve"]), "Available report")
                self.assertEqual(reports.tool.forward.call_count, 2)
        self.client.chat.completions.create.assert_not_called()

    def test_jsonl_report_used_verbatim_and_resume_requires_same_snapshot(self):
        path = self.directory / "reports.jsonl"
        path.write_text(json.dumps({"cve": EXAMPLE["cve"], "report": 'Line one,\n"quoted"'}) + "\n", encoding="utf-8")
        self.reports = runner.ReportCache.from_jsonl(path, [EXAMPLE["cve"]])
        self.run_rows([EXAMPLE])
        messages = self.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn('Line one,\n"quoted"', messages[1]["content"])
        self.assertIsNone(self.reports.tool)
        self.reports = runner.ReportCache(tool=self.tool)
        with self.assertRaisesRegex(ValueError, "report source differs"):
            self.run_rows([EXAMPLE])

    def test_jsonl_rejects_missing_duplicate_malformed_and_failed_reports(self):
        path = self.directory / "reports.jsonl"
        valid = json.dumps({"cve": EXAMPLE["cve"], "report": "Available"}) + "\n"
        for rows in ("", valid * 2, valid + "{", valid + "[]",
                     json.dumps({"cve": EXAMPLE["cve"], "report": "Error fetching CVE details: offline"})):
            path.write_text(rows, encoding="utf-8")
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                runner.ReportCache.from_jsonl(path, [EXAMPLE["cve"]])

    def test_successful_reports_cached_in_memory_without_file_access(self):
        with patch.object(Path, "open", side_effect=AssertionError("Cache must not access disk")):
            cache = runner.ReportCache(tool=self.tool)
            self.assertEqual(cache.get(EXAMPLE["cve"]), self.tool.forward.return_value)
            self.assertEqual(cache.get(EXAMPLE["cve"]), self.tool.forward.return_value)
        self.tool.forward.assert_called_once_with(cve_id=EXAMPLE["cve"])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_report_cache_is_isolated_between_runs(self):
        self.reports.get(EXAMPLE["cve"])
        replacement_tool = Mock()
        replacement_tool.forward.return_value = "A report fetched by another run"
        cache = runner.ReportCache(tool=replacement_tool)
        self.assertEqual(cache.get(EXAMPLE["cve"]), replacement_tool.forward.return_value)
        replacement_tool.forward.assert_called_once_with(cve_id=EXAMPLE["cve"])
        self.assertEqual(self.reports.get(EXAMPLE["cve"]), self.tool.forward.return_value)
        self.assertIsNot(cache.cache, self.reports.cache)

    def test_save_all_fields_and_resume_errors_and_successes(self):
        self.client.chat.completions.create.side_effect = [response(), ConnectionError("offline")]
        examples = [EXAMPLE, {**EXAMPLE, "commit_id": "def456", "label": 0}]
        output_path, archive_path = self.run_rows(examples)
        records = [json.loads(line) for line in output_path.read_text().splitlines()]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["input"], EXAMPLE)
        self.assertEqual(records[0]["metadata"]["usage"]["total_tokens"], 50)
        self.assertIsNone(records[1]["metadata"]["usage"])
        self.assertTrue({"temperature", "max_tokens", "prompt_sha256"}.isdisjoint(records[0]["metadata"]))
        with tarfile.open(archive_path) as archive:
            self.assertEqual(len(archive.getmembers()), 2)
            for example, record in zip(examples, records):
                raw = pickle.loads(archive.extractfile(f"{example['cve']}_{example['commit_id']}.pkl").read())
                self.assertEqual(raw["metadata"], record["metadata"])
                self.assertEqual(raw["error"], record["output"]["error"])
                self.assertIn(example["diff"], raw["messages"][1]["content"])
        before = (output_path.read_bytes(), archive_path.read_bytes())
        self.client.reset_mock()
        self.run_rows(examples)
        self.client.chat.completions.create.assert_not_called()
        self.assertEqual(before, (output_path.read_bytes(), archive_path.read_bytes()))

    def test_retry_only_report_failures_from_saved_inputs_without_original_tar(self):
        failed = {**EXAMPLE, "cve": "CVE-2024-5678"}
        self.tool.forward.side_effect = ["Available", "Error fetching CVE details: offline"]
        self.client.chat.completions.create.side_effect = [response(), response("invalid JSON"), response()]
        path, archive = self.run_rows([EXAMPLE, failed, {**EXAMPLE, "commit_id": "other"}])
        archive.unlink()
        before = path.read_bytes().splitlines(keepends=True)
        snapshot = self.directory / "reports.jsonl"
        snapshot.write_text(json.dumps({"cve": failed["cve"], "report": "Recovered"}))
        self.reports = runner.ReportCache.from_jsonl(snapshot, [failed["cve"]])
        self.args.retry_errors = True
        self.run_rows(None)
        after = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(len(after), 3)
        self.assertEqual(after[::2], before[::2])
        record = json.loads(after[1])
        self.assertEqual(record["input"], failed)
        self.assertEqual(record["output"], {**PREDICTION, "error": None})
        self.assertEqual(record["metadata"]["cve_reports_sha256"], self.reports.digest)
        with tarfile.open(archive) as raw:
            self.assertEqual(raw.getnames(), ["CVE-2024-5678_abc123.pkl"])
        self.run_rows(None)
        self.assertEqual(self.client.chat.completions.create.call_count, 3)

    def test_resume_mixed_legacy_run_only_fills_missing_ranks(self):
        rows = [{**EXAMPLE, "rank": 1}, {**EXAMPLE, "rank": 2, "commit_id": "other"},
                {**EXAMPLE, "rank": 3}]
        path = self.directory / f"{self.args.run_name}.jsonl"
        snapshot = self.directory / "reports.jsonl"
        snapshot.write_text(json.dumps({"cve": EXAMPLE["cve"], "report": "Recovered"}))
        self.reports = runner.ReportCache.from_jsonl(snapshot, [EXAMPLE["cve"]])
        metadata = runner.run_metadata(self.args)
        with path.open("w") as handle:
            for row, source in zip(rows[:2], [{}, {"cve_reports_sha256": self.reports.digest}]):
                handle.write(json.dumps({"input": row, "metadata": {**metadata, **source},
                                         "output": {**PREDICTION, "error": None}}) + "\n")
        original = path.read_bytes()
        archive = path.with_suffix(".tar")
        with tarfile.open(archive, "w") as raw:
            for row in rows[:2]:
                raw.addfile(tarfile.TarInfo(f"{row['cve']}_{row['commit_id']}.pkl"))
        self.run_rows(rows)
        self.run_rows(rows)
        self.client.chat.completions.create.assert_called_once()
        self.assertTrue(path.read_bytes().startswith(original))
        self.assertEqual([json.loads(line)["input"] for line in path.read_text().splitlines()], rows)
        self.reports.digest = "different"
        with self.assertRaisesRegex(ValueError, "report source differs"):
            self.run_rows(rows)
        self.reports = runner.ReportCache.from_jsonl(snapshot, [EXAMPLE["cve"]])
        archive.unlink()
        with self.assertRaisesRegex(ValueError, "TAR is missing"):
            self.run_rows(rows)

    def test_retry_archive_failure_preserves_original_jsonl(self):
        self.tool.forward.return_value = "Error fetching CVE details: offline"
        path, _ = self.run_rows([EXAMPLE])
        before = path.read_bytes()
        self.args.retry_errors = True
        self.tool.forward.return_value = "Recovered"
        with patch.object(runner.tarfile, "open", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.run_rows(None)
        self.assertEqual(path.read_bytes(), before)

    def test_each_rank_and_exact_repeat_evaluated_once_across_resume(self):
        rows = [{**EXAMPLE, "rank": 1}, {**EXAMPLE, "rank": 2}, EXAMPLE, EXAMPLE]
        self.run_rows(rows[:1])
        path, archive = self.run_rows(rows)
        self.run_rows(rows)
        self.assertEqual(self.client.chat.completions.create.call_count, len(rows))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["input"] for r in records], rows)
        with tarfile.open(archive) as raw:
            self.assertEqual(len(set(raw.getnames())), len(rows))
            self.assertEqual(raw.getnames(), [r["metadata"]["raw_member"] for r in records])

    def test_retry_replaces_only_failed_rank(self):
        rows = [{**EXAMPLE, "rank": rank} for rank in (1, 2)]
        self.tool.forward.side_effect = ["Error fetching CVE details: offline", "Available"]
        path, _ = self.run_rows(rows)
        success = path.read_bytes().splitlines()[1]
        self.args.retry_errors = True
        self.run_rows(None)
        lines = path.read_bytes().splitlines()
        self.assertEqual(lines[1], success)
        self.assertIsNone(json.loads(lines[0])["output"]["error"])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)

    def test_overwrite_replaces_both_artifacts_not_cache(self):
        output_path, archive_path = self.run_rows([EXAMPLE])
        cached = self.reports.cache.copy()
        self.args.overwrite = True
        self.run_rows([{**EXAMPLE, "commit_id": "replacement"}])
        self.assertEqual(len(output_path.read_text().splitlines()), 1)
        with tarfile.open(archive_path) as archive:
            self.assertEqual(archive.getnames(), [f"{EXAMPLE['cve']}_replacement.pkl"])
        self.assertEqual(self.reports.cache, cached)
        self.tool.forward.assert_called_once()

    def test_resume_rejects_settings_changes_and_missing_archive(self):
        _, archive_path = self.run_rows([EXAMPLE])
        self.args.split = "validation"
        with self.assertRaisesRegex(ValueError, "split.*differs"):
            self.run_rows([EXAMPLE])
        self.args.split = "test"
        archive_path.unlink()
        with self.assertRaisesRegex(ValueError, "TAR is missing"):
            self.run_rows([EXAMPLE])

    def test_malformed_resume_record_is_not_silently_discarded(self):
        path, _ = self.run_rows([EXAMPLE])
        with path.open("a") as handle:
            handle.write('{"input":')
        with self.assertRaisesRegex(ValueError, "Invalid resume record"):
            self.run_rows([EXAMPLE])

    def test_failed_raw_save_does_not_append_prediction(self):
        with patch.object(runner.tarfile, "open", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            self.run_rows([EXAMPLE])
        self.assertFalse((self.directory / f"{self.args.run_name}.jsonl").exists())

    def test_cli_client_disables_retries_and_uses_matching_flags(self):
        client_module = MagicMock()
        dataset_module = Mock()
        # A legacy shared cache must neither be read nor modified by new runs.
        legacy_cache = self.directory / "cve_reports.json"
        legacy_cache.write_text("invalid legacy cache", encoding="utf-8")
        with patch.dict(sys.modules, {"openai": client_module, "datasets": dataset_module}), patch.object(runner, "run") as run:
            runner.main(["--output-dir", str(self.directory), "--model", "test/model", "--openai-api-endpoint", "http://localhost:1234/v1", "--openai-api-key", "private-test-key"])
        client_module.OpenAI.assert_called_once_with(base_url="http://localhost:1234/v1", api_key="private-test-key", max_retries=0, timeout=120.0)
        dataset_module.load_dataset.assert_called_once_with("andstor/cvevc_candidates", "PatchFinder_top10", split="test")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[3].cache, {})
        self.assertEqual(legacy_cache.read_text(encoding="utf-8"), "invalid legacy cache")

    def test_argument_validation_and_environment(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-key", "OPENAI_BASE_URL": "http://example.test/v1"}):
            args = runner.parse_args([])
        self.assertEqual(args.openai_api_key, "environment-key")
        self.assertEqual(args.openai_api_endpoint, "http://example.test/v1")
        for flags in (["--max-examples", "3"], ["--max-tokens", "4096"], ["--temperature", "0"], ["--run-name", "custom"], ["--subset", "../bad"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(flags)

    def test_resume_rejects_incompatible_legacy_generation_settings(self):
        output, _ = self.run_rows([EXAMPLE])
        record = json.loads(output.read_text())
        record["metadata"]["temperature"] = 0.7
        output.write_text(json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "temperature.*differs"):
            self.run_rows([EXAMPLE])

    def make_tracer(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        provider = TracerProvider(shutdown_on_exit=False)
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)
        return provider.get_tracer("single-pass-test"), exporter

    def test_trace_has_one_llm_span_and_matching_saved_id(self):
        from opentelemetry.trace import StatusCode

        tracer, exporter = self.make_tracer()
        baseline, baseline_raw = runner.evaluate(EXAMPLE, self.client, self.reports, self.args)
        self.client.reset_mock()
        self.args.trace = True
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            output_path, archive_path = runner.run(self.args, [EXAMPLE], self.client, self.reports, tracer=tracer)
        self.client.chat.completions.create.assert_called_once_with(**baseline_raw["request"])
        record = json.loads(output_path.read_text())
        self.assertEqual(record["output"], baseline)
        spans = exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]
        self.assertIsNone(span.parent)
        self.assertEqual(span.status.status_code, StatusCode.OK)
        self.assertEqual(span.attributes["openinference.span.kind"], "LLM")
        self.assertEqual(span.attributes["llm.model_name"], self.args.model)
        self.assertEqual(span.attributes["llm.token_count.prompt"], 30)
        self.assertEqual(span.attributes["llm.token_count.completion"], 20)
        self.assertEqual(span.attributes["llm.token_count.total"], 50)
        self.assertEqual(json.loads(span.attributes["input.value"]), baseline_raw["messages"])
        self.assertEqual(json.loads(span.attributes["output.value"]), baseline_raw["response"])
        self.assertNotIn("private-test-key", json.dumps(dict(span.attributes)))
        trace_id = f"{span.context.trace_id:032x}"
        self.assertEqual(record["metadata"]["trace_id"], trace_id)
        self.assertEqual(len(trace_id), 32)
        with tarfile.open(archive_path) as archive:
            raw = pickle.loads(archive.extractfile(f"{EXAMPLE['cve']}_{EXAMPLE['commit_id']}.pkl").read())
        self.assertEqual(raw["trace_id"], trace_id)
        self.assertEqual(raw["metadata"]["trace_id"], trace_id)

    def test_trace_records_api_parse_and_truncation_errors_without_retries(self):
        from opentelemetry.trace import StatusCode

        tracer, exporter = self.make_tracer()
        self.client.chat.completions.create.side_effect = [
            ConnectionError("offline"), response("not JSON"), response(finish_reason="length"),
        ]
        ids = []
        for i in range(3):
            output, raw = runner.evaluate({**EXAMPLE, "commit_id": str(i)}, self.client, self.reports, self.args, tracer=tracer)
            self.assertIsNotNone(output["error"])
            ids.append(raw["trace_id"])
        spans = exporter.get_finished_spans()
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.assertEqual(len(spans), 3)
        self.assertEqual(len(set(ids)), 3)
        for span in spans:
            self.assertEqual(span.status.status_code, StatusCode.ERROR)
            self.assertTrue(any(event.name == "exception" for event in span.events))

    def test_trace_does_not_cover_report_retrieval_or_create_spans_on_resume(self):
        tracer, exporter = self.make_tracer()
        self.args.trace = True
        self.tool.forward.return_value = "CVE not yet in NVD - No details available"
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            output, _ = runner.run(self.args, [EXAMPLE], self.client, self.reports, tracer=tracer)
            runner.run(self.args, [EXAMPLE], self.client, self.reports, tracer=tracer)
        self.assertEqual(exporter.get_finished_spans(), ())
        self.client.chat.completions.create.assert_not_called()
        self.assertIsNone(json.loads(output.read_text())["metadata"]["trace_id"])

    def test_tracing_disabled_preserves_no_trace_metadata(self):
        with patch.object(runner, "generation_span", wraps=runner.generation_span) as span:
            output_path, _ = self.run_rows([EXAMPLE])
        self.assertIsNone(span.call_args.args[0])
        self.assertNotIn("trace_id", json.loads(output_path.read_text())["metadata"])
        with patch.dict(sys.modules, {"opentelemetry.sdk.trace": None}), runner.tracing(self.args) as tracer:
            self.assertIsNone(tracer)

    def test_collector_project_and_provider_lifecycle(self):
        self.args.trace = True
        self.args.collector_endpoint = "http://collector.test:4318/v1/traces"
        with (
            patch("opentelemetry.sdk.trace.TracerProvider") as provider_class,
            patch("opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter") as exporter_class,
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            runner.tracing(self.args) as tracer,
        ):
            self.assertIs(tracer, provider_class.return_value.get_tracer.return_value)
            raise RuntimeError("interrupted")
        exporter_class.assert_called_once_with(endpoint=self.args.collector_endpoint)
        resource = provider_class.call_args.kwargs["resource"]
        self.assertEqual(resource.attributes["openinference.project.name"], self.args.run_name)
        provider_class.return_value.force_flush.assert_called_once()
        provider_class.return_value.shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()