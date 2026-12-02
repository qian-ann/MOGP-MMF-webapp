"""Read and verify deployment assets and write local resource settings atomically."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

AA = "ACDEFGHIKLMNPQRSTVWYX"
Q8 = "GHIBESTC"
SOURCES = ("HMM", "PSSM", "T5", "Sa")


class Blocked(RuntimeError):
    """A required deployment resource is unavailable."""


def atomic_text(path, render):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            render(handle)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, value):
    def render(handle):
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    atomic_text(path, render)


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()
