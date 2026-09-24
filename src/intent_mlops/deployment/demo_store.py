"""Serialized demo transactions with SQLite backups on persistent storage.

The caller must hold an external, non-expiring writer lock for the whole request.
SQLite is opened only on local disk, never on a Modal Volume. A killed writer
leaves the lock in place, requiring explicit recovery rather than risking loss.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4


class DemoStore:
    def __init__(self, root: Path, commit, reload):
        self.root = root
        self.commit_volume = commit
        self.reload_volume = reload

    def restore(self, destination: Path, seed: Path) -> str | None:
        self.reload_volume()
        pointer = self.root / "current.json"
        if not pointer.exists():
            shutil.copytree(seed, destination, dirs_exist_ok=True)
            return None
        state = json.loads(pointer.read_text())
        generation = state["generation"]
        if len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
            raise ValueError("Invalid checkpoint generation")
        source = self.root / "checkpoints" / generation
        for name, digest in state["files"].items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid checkpoint path")
            path = source / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Checkpoint checksum mismatch")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        return generation

    def save(self, source: Path, previous: str | None) -> str:
        generation = uuid4().hex
        target = self.root / "checkpoints" / generation
        target.mkdir(parents=True)
        files = {}
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.name.endswith(("-wal", "-shm", "-journal")):
                continue
            relative = path.relative_to(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix in {".db", ".sqlite"}:
                old = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                new = sqlite3.connect(destination)
                try:
                    old.backup(new)
                    if new.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise ValueError("Database integrity check failed")
                    new.execute("PRAGMA journal_mode=DELETE")
                finally:
                    new.close()
                    old.close()
            else:
                shutil.copyfile(path, destination)
            files[str(relative)] = hashlib.sha256(destination.read_bytes()).hexdigest()
        # Commit immutable files first; never publish a pointer to incomplete data.
        self.commit_volume()
        pointer = self.root / "current.json"
        temporary = self.root / "current.tmp"
        temporary.write_text(json.dumps({"generation": generation, "previous": previous,
                                         "files": files}, sort_keys=True))
        temporary.replace(pointer)
        self.commit_volume()
        return generation
