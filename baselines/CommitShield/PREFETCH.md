# Repository grouping, cleanup, prefetch, and parallel evaluation

The evaluator **always groups remaining candidates by owner/repository after
resume filtering**. Repository groups follow first-seen order; candidate order
within a repository is preserved. After a group completes, its checkout and
unused prefetched clone are deleted **regardless of size**, even without
`--low-space`. That legacy option is still accepted but no longer changes cleanup.

Grouping and deletion require no new flag. Interrupting evaluation preserves the
current group's checkout; completed JSONL records are still available for resume.
Do not use the evaluator's temporary clone directories for repositories you want
to keep or for local work. Downloaded source snippets and Joern outputs are not
deleted by this clone cleanup.

Add `--prefetch-repos 4 --prefetch-workers 2` to the usual
`vul_fix_check.py` command to prepare the next four distinct repositories
(including the current candidate) using at most two concurrent clones.
The default `--prefetch-repos 0` disables prefetching.

- Prefetch runs after resume filtering. Candidate analysis, Git checkout,
  Joern, and model calls remain sequential unless `--repo-workers` is set
  above one. JSONL writing always remains sequential in the parent process.
- Full-history clones are prepared without checkout in
  `<local-dir>/repo-prefetch`, keyed by owner/repository. Only successful
  clones are published to the cache. Analysis waits for its clone only if
  repository context is actually needed, then moves it into the existing
  `<local-dir>/repos` directory and checks out the required parent commit.
- Failed prefetches fall back to the original on-demand clone path.
- Pending obsolete clones are cancelled; running clones have no elapsed-time
  limit. Shutdown waits for already-running clones to finish.
- This is a lookahead/concurrency limit, **not a disk quota**. A completed
  group's unused clone is cancelled or awaited before deletion, so a late
  worker cannot recreate it. Future groups' clones remain available. Caches
  left by earlier interrupted runs for repositories absent from this run are
  not automatically pruned.
- Use one evaluator per local directory. Existing basename-only active
  checkout naming is unchanged; do not share it between unrelated runs.

No prompts, model parameters, size-based analysis branches, or result formats
are changed. JSONL order now follows repository groups. Speedups depend on how
much time is spent cloning. Prefetch can download repositories that a candidate's
analysis ultimately does not need. The existing commit-ID-only resume matching
is unchanged.

## Optional parallel repository evaluation

Add `--repo-workers 2` to evaluate two independent repository lanes concurrently.
The default is **one**, retaining the existing serial execution path. Start with
two and increase cautiously: each active analysis can launch Joern and consume
substantial RAM, CPU, and disk, independently of the model server's GPU usage.
All workers use the same configured generation endpoint and model.

- Resume filtering still happens first, using **commit ID only**, including
  previously recorded analysis errors. Missing CVEs are still skipped without
  writing records. Neither behavior is changed by parallel execution.
- Entire repository groups are assigned, in first-seen order, to the lane with
  the fewest assigned candidates. Within each group, candidates are evaluated
  sequentially in their original order. Completed records from different lanes
  can be interleaved. This is not per-candidate concurrent checkout.
- Each spawned process gets a unique directory below `<local-dir>/workers`.
  Checkouts, snippets, call outputs, the fixed query script, Joern's cwd-relative
  workspace and JVM home, and temporary files are isolated. The parser library
  is built by the existing parent import before spawning and read by workers;
  parser/vendor assets are not concurrently rebuilt. Git retains the original
  HOME, configuration, and credential helpers. Ordinary relative `--local-dir`
  spelling is retained inside the isolated working directory; absolute paths,
  `.`, paths containing `..`, and paths under shared `build`/`vendor` assets use
  a worker-local `tmp` directory instead.
- Prefetch options apply **per lane**. For example, two repository workers with
  `--prefetch-repos 4 --prefetch-workers 2` can prepare up to eight distinct
  repositories with up to four concurrent background clones in total. Prefetch
  remains disabled unless explicitly enabled.
- Workers send individual completed records to the parent; only the parent
  appends and flushes JSONL. It does not wait for a whole repository to finish
  before saving candidates. A killed worker fails the run rather than retrying
  model calls or inventing a classification. Already written records can be
  resumed; an in-flight result not yet written may be evaluated again.
- Completed groups' clones are deleted as before. Interruptions stop active
  worker process groups (including Git/Joern descendants on POSIX) and preserve
  their current work. Unique worker directories are deliberately retained for
  inspection. Downloaded files, Joern artifacts, and interrupted/unused clone
  caches may consume disk and may be removed manually after stopping the run.
  A resumed parallel run starts fresh isolated directories, not old checkouts.

### Research fidelity and validation scope

Both modes call the same per-candidate evaluator. Existing prompts, generation
settings (including temperature 0.7), extraction/size thresholds, analysis
branches, candidate fields, token accounting, error recording, and result schema
are unchanged. Offline tests compare the previous serial record-building loop
against spawned workers, and compare real analysis branches and complete mocked
model request payloads between serial and parallel execution. They also cover
resume, error/partial results, missing CVEs, same-name repository isolation,
actual process overlap, and background-clone promotion and cleanup.

These tests do **not** establish bit-for-bit equivalence of live predictions.
Sampling, server scheduling, external GitHub responses, Python's existing
set-order nondeterminism, and tool/environment behavior can change results even
between repeated serial runs. Isolated paths can also appear in diagnostic
errors. No live model/Joern or cluster validation is claimed. Use the default
serial mode when concurrency is not acceptable for the replication protocol.