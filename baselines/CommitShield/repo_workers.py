"""Spawn-isolated repository lanes; only the parent writes prediction JSONL."""

import copy
import multiprocessing
import os
import queue
import signal
import tempfile
from pathlib import Path

from repo_prefetch import RepoPrefetch, repository_candidates


def _run_lane(lane, groups, descriptions, args, evaluate, messages, directory, source):
    try:
        # Isolate Joern's cwd-relative workspace/scripts and its JVM home.
        if os.name == "posix":
            os.setsid()
        os.chdir(directory)
        for name in ("build", "vendor"):
            origin = Path(source) / name
            if origin.exists():
                Path(name).symlink_to(origin, target_is_directory=True)
        home = Path(directory) / "home"
        home.mkdir()
        # Do not change HOME: Git must retain the user's configuration and
        # credential helpers, exactly as in serial execution.
        os.environ["JAVA_TOOL_OPTIONS"] = (
            os.environ.get("JAVA_TOOL_OPTIONS", "") + f" -Duser.home={home}"
        ).strip()
        temporary = Path(directory) / "system-tmp"
        temporary.mkdir()
        os.environ["TMPDIR"] = str(temporary)
        tempfile.tempdir = str(temporary)
        args = copy.copy(args)
        # Preserve ordinary relative path spelling, including the default ./tmp.
        local = Path(args.local_dir)
        if (local.is_absolute() or ".." in local.parts or local == Path(".")
            or local.parts[0] in {"build", "vendor"}):
            args.local_dir = "tmp"
        for name in ("repos", "calls", "result"):
            (Path(args.local_dir) / name).mkdir(parents=True, exist_ok=True)
        candidates = [example for group in groups for example in group]
        repos = [example["repo"] for example in candidates]
        with RepoPrefetch(repos, args.local_dir, args.prefetch_repos,
                          args.prefetch_workers) as prefetch:
            args.repo_prefetch = prefetch
            for example in repository_candidates(candidates, prefetch):
                try:
                    desc = descriptions[example["cve"]]
                except KeyError:
                    record = None  # Preserve the serial missing-CVE skip.
                else:
                    record = evaluate(example, desc, args)
                messages.put(("record", lane, record))
        messages.put(("done", lane, None))
    except BaseException as exc:
        messages.put(("error", lane, f"{type(exc).__name__}: {exc}"))
        raise


def _stop_process_tree(process, force=False):
    # A crashed worker may already be gone while Git/Joern descendants still
    # occupy its session. Address its group even when process.is_alive() is false.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            return
        except ProcessLookupError:
            pass
    if process.is_alive():
        process.kill() if force else process.terminate()


def parallel_records(groups, descriptions, args, evaluate):
    """Yield individual records as they finish; never retry model generations.

    Whole groups are assigned, in first-seen order, to the lane with the fewest
    assigned candidates. A repository never runs in two lanes. This also lets
    each lane prefetch its upcoming repositories without sharing mutable state.
    """
    if not groups:
        return
    count = min(args.repo_workers, len(groups))
    lanes = [[] for _ in range(count)]
    loads = [0] * count
    for group in groups:
        lane = min(range(count), key=loads.__getitem__)
        lanes[lane].append(group)
        loads[lane] += len(group)
    source = str(Path.cwd().resolve())
    root = Path(args.local_dir).resolve() / "workers"
    root.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    messages = context.Queue(maxsize=max(2, 2 * count))
    processes = []
    try:
        for lane, assigned in enumerate(lanes):
            # Unique directories preserve interrupted work and isolate other runs.
            directory = tempfile.mkdtemp(prefix=f"lane-{lane}-", dir=root)
            process = context.Process(
                target=_run_lane,
                args=(lane, assigned, descriptions, args, evaluate, messages,
                      directory, source),
            )
            process.start()
            processes.append(process)
        finished = set()
        while len(finished) < count:
            try:
                kind, lane, payload = messages.get(timeout=0.5)
            except queue.Empty:
                for lane, process in enumerate(processes):
                    if lane not in finished and process.exitcode is not None:
                        raise RuntimeError(
                            f"Repository worker {lane} exited without completing "
                            f"(exit code {process.exitcode}); saved records can be resumed"
                        )
                continue
            if kind == "record":
                yield payload
            elif kind == "done":
                finished.add(lane)
            else:
                raise RuntimeError(f"Repository worker {lane} failed: {payload}")
        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"Repository worker exited with code {process.exitcode}")
    finally:
        # Also stop Git/Joern descendants on interruption or parent writer errors.
        for process in processes:
            _stop_process_tree(process)
        for process in processes:
            process.join(timeout=5)
            _stop_process_tree(process, force=True)
            if process.is_alive():
                process.join()
        messages.close()
        messages.join_thread()