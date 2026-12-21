# Evaluation

### Single-pass evaluation (no agent; optional tracing)

From the repository root, run:

```bash
python evaluation/single-main.py \
  --dataset andstor/cvevc_candidates \
  --subset VulFixMiner_top10 \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --openai-api-endpoint http://localhost:8000/v1 \
  --output-dir data/output
```

This evaluates the full test split. For a smoke test, use
`--split 'test[:3]'` and a separate output directory. Use `--openai-api-key` or
`OPENAI_API_KEY` if the server requires authentication; the default `EMPTY` key
works with unauthenticated local servers. `OPENAI_BASE_URL` can set the endpoint.
The repository-root `.env` is loaded without overriding existing environment
variables. `--log-file` is optional; console logging is enabled by default.

This is the CLI counterpart of [single-eval.ipynb](single-eval.ipynb), with the
same prompts and parsing. Like [main.py](main.py), its default dataset is
`andstor/cvevc_candidates`; the notebook currently defaults to
`fals3/cvevc_candidates`. Select the dataset explicitly when comparing runs.

**Inputs are the full CVE report plus the dataset diff**, not just the CVE
description. By default the report is retrieved before inference through the existing
`CVEReportTool`; it is not exposed as a model-callable tool. Successful reports
are cached only in memory for the lifetime of each CLI process.

To use the same frozen reports across models, run from the repository root:

```bash
python evaluation/single-main.py --subset PatchFinder_top10 \
  --cve-reports-file data/cve_reports.jsonl --output-dir data/output-frozen
```

To generate a new snapshot for `andstor/cvevc_candidates`, `PatchFinder_top10`,
`test`, run [data_cve_reports.ipynb](../notebooks/data_cve_reports.ipynb).
This replaces the JSONL file after fetching all distinct CVEs from NVD. Each
line contains one object with `cve` and `report` strings. With `--cve-reports-file`,
the runner validates coverage before inference and never falls back to NVD.
Use a fresh output directory when switching sources: resume checks the file's
SHA-256 digest against the saved metadata.

Inference uses one
OpenAI-compatible chat-completion attempt per candidate, with automatic retries
disabled. No agent, repository cloning, embeddings, or model-based output repair
is used. A trace collector is only needed if `--trace` is enabled. Report
retrieval requires NVD access only in live mode.

Each run saves:

- `<subset>_<model basename>_single_pass.jsonl`: complete dataset inputs, parsed
  answer/confidence/explanation or error, model/dataset metadata, and token
  usage when returned by the endpoint. Ground-truth labels are saved but never
  included in the model request.
- A matching `.tar`: one member per evaluated row, named in `metadata.raw_member`, containing
  the exact messages (including the report), generation request parameters, full
  response dictionary including usage/finish reason, error, and run metadata.
  These are dictionaries, **not agent `RunResult` objects**. Only unpickle trusted
  archives. API keys are not included in the saved request parameters.

The raw response is archived before the JSONL record is appended; files are
closed after each candidate. Each dataset row gets its own evaluation, even
when the CVE and commit repeat. Resume skips only saved occurrences (including
failures), matched by CVE, commit, rank and occurrence number within that group.
Keep the dataset order stable across restarts. Ranked TAR members use
`<CVE>_<commit>_rank<rank>.pkl`; exact repeats add an `_occurrence<N>` suffix.
The runner checks run settings and the presence of companion
raw records before resuming. Use a different `--output-dir` when changing prompts
or use `--overwrite` to replace both result files. Reports needed
after a restart are fetched again. A truncated JSONL record fails explicitly
rather than being ignored. Different model runs can share an output directory
when their derived run names differ; do not run concurrent writers against the
same JSONL or TAR files. The notebook retains its separate disk-cache behavior.

#### Complete a historical single-pass run

If a run already mixes live reports with retries from one snapshot, use the
original output directory and that same `--cve-reports-file` **without**
`--overwrite` or `--retry-errors`. Normal resume appends missing ranks only.
The complete companion TAR must be beside the JSONL, including the original
`<CVE>_<commit>.pkl` entries for older rows without `metadata.raw_member`.

#### Retry missing CVE reports only

```bash
python evaluation/single-main.py --retry-errors \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --cve-reports-file data/cve_reports.jsonl --output-dir data/output
```

Select the original model, dataset, subset, split and output directory. This
mode uses saved inputs, not a new dataset download. It replaces only rows with
`ValueError: CVE report unavailable` and no answer. All other lines, including
model and parsing errors, stay unchanged. A new report snapshot is allowed;
its digest is recorded only on the retried rows. Do not combine with `--overwrite`.

The JSONL is replaced atomically after the pass. New raw attempts are appended
to the TAR (the latest member for a row supersedes earlier ones). If the TAR
is missing, the new archive contains only retries. An interrupted pass leaves
the original JSONL intact, so restarting may repeat attempts.

Generation uses fixed settings matching the notebook: temperature `0.0` and
maximum output tokens `4096`. These are retained in the raw request and trace,
not exposed as extra CLI options. Confidence uses the same 1–5 patch-evidence
scale as the notebook. Candidates are evaluated sequentially, and filenames
are derived automatically from the subset and model name.

The evaluation image includes `single-main.py` after rebuilding; inside that
image invoke `python -u single-main.py` with the same flags. The agent's
local-clone options are not needed.

#### Optional single-call tracing

As with [main.py](main.py), add `--trace` and
`--collector-endpoint http://localhost:4318/v1/traces` to export traces to the
existing OTLP/HTTP collector. The project name is the single-pass run name.

Each attempted generation creates **one root OpenInference `LLM` span** with
the input messages, returned response, model, generation settings, token usage
when available, timing, and error status. It does not construct an agent or add
any model calls. CVE report retrieval is outside the span. API failures and
invalid model outputs are marked as span errors. A failure before generation
creates no LLM span and has a null trace ID.

`metadata.trace_id` is saved in both JSONL and the raw TAR record, using the same
32-character hexadecimal format as the agent evaluator. Without `--trace`, no
tracer is initialized and trace metadata is omitted. Trace data is sent to the
collector, not embedded in the TAR; the raw request/response is still archived
independently. Collector availability determines whether exported spans are
retained, so check the collector before a full run. Export errors do not retry
the model request. The provider is flushed and shut down on exit.

Traces include the full CVE report, diff, and model response. Only export to a
collector you trust. API keys are not added to span attributes. Tracing is not
an inference setting: enabling it on resume does not rerun or backfill traces
for existing records. Use a different output directory if every result needs
a trace.

### Agent evaluation setup

Prepare log file:

```bash
touch application.log
```

Prepare directories:
```bash
mkdir -p tmp
mkdir -p ../data/output
```


### Build
Build the image (/evaluation/Dockerfile) from the current directory:

```bash
docker build -t patch_classifier --build-context rootcontext=.. .
```

Start collector to save traces
```bash
docker compose -f docker-compose.collect.yml up
```

Run evaluation

Passing `--max-steps 5` appends `_5steps` before both `.jsonl` and `.tar`.
Resume uses the same suffix. Omitting the flag keeps the original filenames
and the 20-step default; explicitly passing `--max-steps 20` uses `_20steps`.

```bash
docker run \
  -it \
  --mount type=bind,source="$(pwd)"/tmp,target=/workspace/tmp \
  --mount type=bind,source="$(pwd)"/../data/output,target=/workspace/data/output \
  --mount type=bind,source="$(pwd)"/application.log,target=/workspace/application.log \
  patch_classifier python -u main.py \
    --dataset andstor/cvevc_candidates \
    --subset PatchFinder_top10 \
    --split test  \
    --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
    --trace \
    --collector-endpoint http://localhost:4318/v1/traces \
    --openai-api-endpoint http://localhost:8000/v1 \
    --openai-api-key sk-111111111111111111111111111111111111111111111111 \
    --output-dir data/output \
    --local-dir tmp \
    --log-file application.log
```

