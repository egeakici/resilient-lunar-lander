"""Logging utilities: a CSV logger, optional TensorBoard writer and a console logger."""

from __future__ import annotations

import csv
import logging
import sys
import warnings
from pathlib import Path
from typing import Any


class CSVLogger:
    """Append rows (dicts) to a CSV file. The header is fixed by the first row.

    Rows are flushed immediately, so a log can be inspected while training runs.
    Missing keys in later rows are written as empty cells; unknown keys raise ``KeyError``.

    Args:
        path: CSV file path (parent folders are created).
        fieldnames: Optional explicit header.
        append: Continue an existing file (its header is reused) instead of overwriting it.
    """

    def __init__(
        self, path: str | Path, fieldnames: list[str] | None = None, append: bool = False
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: csv.DictWriter | None = None
        self._fieldnames = list(fieldnames) if fieldnames else None

        existing_header = None
        if append and self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open(newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), None)
        if existing_header:
            self._fieldnames = existing_header
            self._file = self.path.open("a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=existing_header)
        else:
            self._file = self.path.open("w", newline="", encoding="utf-8")
            if self._fieldnames:
                self._init_writer(self._fieldnames)

    def _init_writer(self, fieldnames: list[str]) -> None:
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        """Write one row."""
        if self._writer is None:
            self._fieldnames = list(row)
            self._init_writer(self._fieldnames)
        extra = set(row) - set(self._fieldnames or [])
        if extra:
            raise KeyError(f"Unknown CSV columns {sorted(extra)} for {self.path}")
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file."""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> CSVLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def truncate_csv(path: str | Path, column: str, max_value: float) -> None:
    """Drop rows whose ``column`` value exceeds ``max_value`` (used when resuming a run)."""
    path = Path(path)
    if not path.is_file():
        return
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [r for r in reader if r.get(column) and float(r[column]) <= max_value]
    if not fieldnames:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_tensorboard_writer(log_dir: str | Path) -> Any | None:
    """Return a TensorBoard ``SummaryWriter``, or ``None`` if TensorBoard is not installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        warnings.warn(
            "TensorBoard logging requested but the 'tensorboard' package is not installed; "
            "continuing with CSV logging only.",
            stacklevel=2,
        )
        return None
    return SummaryWriter(log_dir=str(log_dir))


def get_console_logger(name: str = "lander", level: int = logging.INFO) -> logging.Logger:
    """Return a console logger with a compact format (configured once per name)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
