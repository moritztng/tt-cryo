"""Stable-file directory watcher for incoming cryo-EM movies from EPU / SerialEM."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from tt_microscopy.live.config import SUPPORTED_MOVIE_EXTENSIONS


@dataclass
class _CandidateState:
    size: int
    mtime_ns: int
    stable_since: float


class StableFileWatcher:
    """Detect newly arrived cryo-EM movies only after their size stops changing.

    Microscope acquisition software (EPU, SerialEM, Leginon) streams multi-gigabyte
    ``.eer`` / ``.tif`` / ``.mrc`` files over NFS/SMB. Reading a partial file crashes
    MotionCorr or corrupts frame sums. This watcher requires a file's ``(size, mtime_ns)``
    to remain constant and non-empty for ``stable_seconds`` before emitting it.
    """

    def __init__(
        self,
        watch_dir: str | Path,
        *,
        extensions: Iterable[str] = SUPPORTED_MOVIE_EXTENSIONS,
        stable_seconds: float = 2.0,
        recursive: bool = True,
        known_ids: Callable[[], set[str]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.extensions = tuple(ext.lower() for ext in extensions)
        self.stable_seconds = max(0.0, float(stable_seconds))
        self.recursive = bool(recursive)
        self._known_ids = known_ids
        self._clock = clock
        self._candidates: dict[str, _CandidateState] = {}
        self._emitted: set[str] = set()

    def movie_id_for(self, path: Path) -> str:
        """Stable relative identifier for a movie inside ``watch_dir``."""
        try:
            return path.resolve().relative_to(self.watch_dir.resolve()).as_posix()
        except ValueError:
            return path.name

    def _is_movie_file(self, path: Path) -> bool:
        name = path.name
        if not name or name.startswith("."):
            return False
        low = name.lower()
        if low.endswith((".tmp", ".part", ".partial", ".swp")):
            return False
        return low.endswith(self.extensions)

    def _iter_files(self) -> Iterable[Path]:
        if not self.watch_dir.is_dir():
            return ()
        if self.recursive:
            found: list[Path] = []
            for root, dirs, files in os.walk(self.watch_dir):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for fname in sorted(files):
                    p = Path(root) / fname
                    if self._is_movie_file(p):
                        found.append(p)
            return found
        return sorted(p for p in self.watch_dir.iterdir() if p.is_file() and self._is_movie_file(p))

    def poll(self) -> list[tuple[str, Path, int, float]]:
        """Poll ``watch_dir`` and return newly stable ``(movie_id, path, size, mtime)`` tuples."""
        now = self._clock()
        already_known = set(self._emitted)
        if self._known_ids is not None:
            already_known.update(self._known_ids())

        seen_now: set[str] = set()
        ready: list[tuple[str, Path, int, float]] = []

        for path in self._iter_files():
            mid = self.movie_id_for(path)
            if mid in already_known:
                self._candidates.pop(mid, None)
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue

            seen_now.add(mid)
            prev = self._candidates.get(mid)
            if prev is None or prev.size != st.st_size or prev.mtime_ns != st.st_mtime_ns:
                self._candidates[mid] = _CandidateState(
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    stable_since=now,
                )
                if self.stable_seconds <= 0.0:
                    self._candidates.pop(mid, None)
                    self._emitted.add(mid)
                    ready.append((mid, path, st.st_size, st.st_mtime))
                continue

            if (now - prev.stable_since) >= self.stable_seconds:
                self._candidates.pop(mid, None)
                self._emitted.add(mid)
                ready.append((mid, path, st.st_size, st.st_mtime))

        # Drop candidates that disappeared before stabilizing
        for stale in list(self._candidates.keys()):
            if stale not in seen_now:
                self._candidates.pop(stale, None)

        return ready

    @property
    def pending_stability_count(self) -> int:
        return len(self._candidates)
