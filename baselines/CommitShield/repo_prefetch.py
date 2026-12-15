"""Bounded clone lookahead; only the evaluator touches active checkouts."""

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import groupby


def group_by_repository(dataset):
    """Stable first-seen repository order and original order within each repo."""
    groups = {}
    for index, repo in enumerate(dataset["repo"]):
        groups.setdefault(repo, []).append(index)
    return dataset.select([index for indices in groups.values() for index in indices])


def repository_candidates(dataset, prefetch):
    """Delete clones only after a complete group, never between its candidates."""
    index = 0
    for repo, candidates in groupby(dataset, key=lambda example: example["repo"]):
        for example in candidates:
            prefetch.advance(index)
            yield example
            index += 1
        # Not in finally: preserve the current checkout if evaluation is interrupted.
        prefetch.finish(repo)


class RepoPrefetch:
    def __init__(self, repos, local_dir, lookahead=0, workers=2):
        if lookahead < 0 or workers < 1:
            raise ValueError("lookahead must be nonnegative and workers must be positive")
        self.repos = repos
        self.local_dir = Path(local_dir)
        self.lookahead = lookahead
        self.workers = workers
        self.futures = {}
        self.failed = set()
        self.executor = None

    def __enter__(self):
        if self.lookahead:
            (self.local_dir / "repo-prefetch").mkdir(parents=True, exist_ok=True)
            self.executor = ThreadPoolExecutor(max_workers=self.workers)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def cache_path(self, repo):
        key = hashlib.sha256(repo.encode()).hexdigest()
        return self.local_dir / "repo-prefetch" / key

    def _clone(self, repo):
        destination = self.cache_path(repo)
        if (destination / ".git").is_dir():
            return destination
        temporary = Path(tempfile.mkdtemp(prefix="clone-", dir=destination.parent))
        try:
            # No checkout, filters or shallow history: preserve available commits.
            subprocess.run(
                ["git", "clone", "--no-checkout", f"https://github.com/{repo}.git", str(temporary)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=600,
            )
            os.replace(temporary, destination)
            return destination
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def advance(self, index):
        """Prepare the next X distinct repos, including the current candidate."""
        if self.executor is None:
            return
        wanted = {}
        for position in range(index, len(self.repos)):
            wanted[self.repos[position]] = None
            if len(wanted) >= self.lookahead:
                break
        # A quick evaluator must not enqueue clones for the entire dataset.
        for repo, future in list(self.futures.items()):
            if repo not in wanted and (future.done() or future.cancel()):
                del self.futures[repo]
        # Dictionaries preserve first-seen candidate order.
        for repo in wanted:
            target = self.local_dir / "repos" / repo.rsplit("/", 1)[-1]
            if repo not in self.futures and repo not in self.failed and not target.exists():
                self.futures[repo] = self.executor.submit(self._clone, repo)

    def install(self, url, target):
        """Wait only when analysis needs this repo, then promote its full clone."""
        if self.executor is None or Path(target).exists():
            return
        repo = url.removeprefix("https://github.com/").removesuffix(".git")
        future = self.futures.pop(repo, None)
        try:
            if future is not None:
                future.result()
            cached = self.cache_path(repo)
            if (cached / ".git").is_dir():
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                os.replace(cached, target)
        except Exception as exc:
            self.failed.add(repo)
            logging.warning("Prefetch failed for %s (%s); falling back to normal cloning",
                            repo, type(exc).__name__)

    def finish(self, repo):
        """Join any in-flight clone before removing this finished group's clones."""
        future = self.futures.pop(repo, None)
        if future is not None and not future.cancel():
            try:
                future.result()
            except Exception as exc:
                logging.warning("Prefetch failed for completed group %s (%s)",
                                repo, type(exc).__name__)
        for path in (self.local_dir / "repos" / repo.rsplit("/", 1)[-1],
                     self.cache_path(repo)):
            if path.exists():
                shutil.rmtree(path)