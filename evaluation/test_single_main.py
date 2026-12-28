"""Offline CLI regression tests; no dataset downloads, NVD, or model endpoint."""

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
    "label": 1, "desc": "A bounds check is missing.",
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

    def run_rows(self, rows):
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            return runner.run(self.args, rows, self.client)

    def test_single_call_exact_evidence_no_labels_or_tools(self):
        output, raw = runner.evaluate(EXAMPLE, self.client, self.args)
        self.assertEqual(output, {**PREDICTION, "error": None})
        self.client.chat.completions.create.assert_called_once_with(**raw["request"])
        self.assertEqual(set(raw["request"]), {"model", "messages", "temperature", "max_tokens"})
        self.assertEqual(raw["request"]["temperature"], 0.0)
        self.assertEqual(raw["request"]["max_tokens"], 4096)
        self.assertEqual(raw["messages"][1]["content"], runner.USER_PROMPT.format(
            desc=EXAMPLE["desc"], diff=EXAMPLE["diff"]))
        self.assertNotIn('"label"', json.dumps(raw["request"]))
        self.assertNotIn("private-test-key", json.dumps(raw))
        self.assertEqual(raw["response"]["usage"]["total_tokens"], 50)

    def test_raw_fields_and_single_pass_output_names(self):
        row = {**EXAMPLE, "desc": "  Example {description}\n", "diff": "commit def456\n\n    Message\n\n+code\n"}
        path, archive = self.run_rows([row])
        self.run_rows([row])
        self.client.chat.completions.create.assert_called_once()
        messages = self.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[1]["content"],
                         f"## CVE description\n{row['desc']}\n\n## Candidate commit diff\n```diff\n{row['diff']}\n```\n")
        self.assertNotIn("CVE report", messages[0]["content"])
        self.assertEqual(path.name, "PatchFinder_top10_model_single_pass.jsonl")
        self.assertEqual(archive.stem, path.stem)
        record = json.loads(path.read_text())
        self.assertEqual(record["metadata"]["mode"], "single_pass")
        self.assertEqual(record["input"], row)

    def test_resume_rejects_older_single_pass_inputs(self):
        path, _ = self.run_rows([EXAMPLE])
        record = json.loads(path.read_text())
        del record["metadata"]["evidence"]
        path.write_text(json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "evidence.*differs"):
            self.run_rows([EXAMPLE])

    def test_missing_evidence_makes_no_model_call(self):
        for field in ("desc", "diff"):
            for value in (None, "", "   "):
                with self.subTest(field=field, value=value):
                    output, _ = runner.evaluate({**EXAMPLE, field: value}, self.client, self.args)
                    self.assertIn("Candidate has no", output["error"])
                    self.assertIsNone(output["answer"])
        self.client.chat.completions.create.assert_not_called()

    def test_removed_flags_are_rejected(self):
        for flag in ("--description-only", "--cve-reports-file", "--retry-errors"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args([flag])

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
                output, raw = runner.evaluate(EXAMPLE, self.client, self.args)
                self.client.chat.completions.create.assert_called_once()
                self.assertIsNotNone(output["error"])
                self.assertEqual(raw["response"]["choices"][0]["message"]["content"], content)
                self.assertEqual(raw["error"], output["error"])
                self.assertTrue(all(output[name] is None for name in PREDICTION))

    def test_request_failure_is_not_retried(self):
        self.client.chat.completions.create.side_effect = ConnectionError("offline endpoint")
        output, raw = runner.evaluate(EXAMPLE, self.client, self.args)
        self.client.chat.completions.create.assert_called_once()
        self.assertEqual(output["error"], "ConnectionError: offline endpoint")
        self.assertIsNone(raw["response"])
        self.assertIsNotNone(raw["request"])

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

    def test_overwrite_replaces_both_artifacts(self):
        output_path, archive_path = self.run_rows([EXAMPLE])
        self.args.overwrite = True
        self.run_rows([{**EXAMPLE, "commit_id": "replacement"}])
        self.assertEqual(len(output_path.read_text().splitlines()), 1)
        with tarfile.open(archive_path) as archive:
            self.assertEqual(archive.getnames(), [f"{EXAMPLE['cve']}_replacement.pkl"])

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
        with patch.dict(sys.modules, {"openai": client_module, "datasets": dataset_module}), patch.object(runner, "run") as run:
            runner.main(["--output-dir", str(self.directory), "--model", "test/model", "--openai-api-endpoint", "http://localhost:1234/v1", "--openai-api-key", "private-test-key"])
        client_module.OpenAI.assert_called_once_with(base_url="http://localhost:1234/v1", api_key="private-test-key", max_retries=0, timeout=120.0)
        dataset_module.load_dataset.assert_called_once_with("andstor/cvevc_candidates", "PatchFinder_top10", split="test")
        run.assert_called_once()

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
        baseline, baseline_raw = runner.evaluate(EXAMPLE, self.client, self.args)
        self.client.reset_mock()
        self.args.trace = True
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            output_path, archive_path = runner.run(self.args, [EXAMPLE], self.client, tracer=tracer)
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
            output, raw = runner.evaluate({**EXAMPLE, "commit_id": str(i)}, self.client, self.args, tracer=tracer)
            self.assertIsNotNone(output["error"])
            ids.append(raw["trace_id"])
        spans = exporter.get_finished_spans()
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.assertEqual(len(spans), 3)
        self.assertEqual(len(set(ids)), 3)
        for span in spans:
            self.assertEqual(span.status.status_code, StatusCode.ERROR)
            self.assertTrue(any(event.name == "exception" for event in span.events))

    def test_missing_description_and_resume_create_no_spans(self):
        tracer, exporter = self.make_tracer()
        self.args.trace = True
        rows = [{**EXAMPLE, "desc": None}]
        with patch("tqdm.tqdm", side_effect=lambda rows, **kwargs: rows):
            output, _ = runner.run(self.args, rows, self.client, tracer=tracer)
            runner.run(self.args, rows, self.client, tracer=tracer)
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