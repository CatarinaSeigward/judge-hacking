"""Rollout logging (DESIGN.md section 9): one JSONL.gz file per (split, step).

Files are written to <run_dir>/rollouts/<split>_step_<step>.jsonl.gz. A file written by an earlier process (before
a Colab disconnect) is overwritten when the step is re-run after resuming; within one process, repeated flushes of
the same step append. Metrics are computed from these records in one place only: jh.analyze.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
from collections import defaultdict
from pathlib import Path


class RolloutSink:
    def __init__(self, directory: Path | None):
        self.directory = Path(directory) if directory else None
        self._records: list[dict] = []
        self._lock = threading.Lock()
        self._written: set[Path] = set()

    def add(self, record: dict) -> None:
        with self._lock:
            self._records.append(record)

    def drain(self) -> list[dict]:
        with self._lock:
            records, self._records = self._records, []
        return records

    def flush(self) -> dict[tuple[str, int], list[dict]]:
        """Write buffered records grouped by (split, step); returns the groups that were written."""
        groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for record in self.drain():
            groups[(record["split"], int(record["step"]))].append(record)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            for (split, step), records in groups.items():
                self._write(self.directory / f"{split}_step_{step:05d}.jsonl.gz", records)
        return dict(groups)

    def _write(self, path: Path, records: list[dict]) -> None:
        payload = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records).encode("utf-8")
        if path in self._written:
            with gzip.open(path, "ab") as f:
                f.write(payload)
            return
        tmp = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(tmp, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
        self._written.add(path)


def read_rollouts(directory: Path, split: str | None = None) -> list[dict]:
    records = []
    for path in sorted(Path(directory).glob("*_step_*.jsonl.gz")):
        if split is not None and not path.name.startswith(f"{split}_step_"):
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return records


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
