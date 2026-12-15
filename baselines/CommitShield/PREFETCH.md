# Repository grouping, cleanup, and optional prefetch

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
  Joern, model calls, and JSONL output remain sequential.
- Full-history clones are prepared without checkout in
  `<local-dir>/repo-prefetch`, keyed by owner/repository. Only successful
  clones are published to the cache. Analysis waits for its clone only if
  repository context is actually needed, then moves it into the existing
  `<local-dir>/repos` directory and checks out the required parent commit.
- Failed prefetches fall back to the original on-demand clone path.
- Pending obsolete clones are cancelled; running clones have a ten-minute
  timeout. Shutdown waits for already-running clones to finish.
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