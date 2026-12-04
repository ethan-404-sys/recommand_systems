"""Publish complete artifacts using same-directory temporary files."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkstemp


@contextmanager
def atomic_output_path(path: str | Path, *, exclusive: bool = False):
    """Yield a staging path; leave the destination unchanged if writing fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and os.path.lexists(path):
        raise FileExistsError(f"Refusing to overwrite {path}")
    fd, filename = mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    staged = Path(filename)
    try:
        yield staged
        if exclusive:
            # A pre-check followed by replace can clobber a concurrent writer.
            os.link(staged, path)
        else:
            os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def atomic_write_text(path, text, *, exclusive: bool = False):
    with atomic_output_path(path, exclusive=exclusive) as staged:
        staged.write_text(text, encoding="utf-8")


def atomic_write_json(path, obj, *, exclusive: bool = False, trailing_newline: bool = True, **kwargs):
    text = json.dumps(obj, indent=2, **kwargs)
    atomic_write_text(path, text + ("\n" if trailing_newline else ""), exclusive=exclusive)


def atomic_write_parquet(path, frame, *, exclusive: bool = False, index: bool = False, **kwargs):
    with atomic_output_path(path, exclusive=exclusive) as staged:
        frame.to_parquet(staged, index=index, **kwargs)


def atomic_write_csv(path, frame, *, exclusive: bool = False, index: bool = False, **kwargs):
    with atomic_output_path(path, exclusive=exclusive) as staged:
        frame.to_csv(staged, index=index, **kwargs)
