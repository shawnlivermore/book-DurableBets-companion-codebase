"""Agent memory as a directory of plain files with three rules the platform enforces.

  1. Every path stays inside the memory root. A path that escapes it is refused.
  2. Every write names the agent and the run it came from, and is appended to an audit log.
     That gives each note a provenance: the runs it was derived from.
  3. One writer per page. The first agent to create a page owns it; others read it.

Rule 2 is what makes erasure possible. If a person asks for their data to be removed, forget()
lists every page derived from their runs, and forget(..., erase=True) removes those pages and
logs that it did, so the notes go along with the transcripts.

The agent name on a write is whatever the caller says it is. The platform that calls this code
has to establish that identity; this file only enforces the rules once it is known. Reads are
not scoped by agent here either.

The file commands (view, create, str_replace, delete) follow the shape of Anthropic's memory
tool, in which the model requests a file operation and your application carries it out against
storage you control.
"""
from __future__ import annotations

import json
import os
import time


class MemoryError_(Exception):
    pass


class FileMemory:
    INDEX = "MEMORY.md"   # the only file loaded into every session

    def __init__(self, root: str):
        self.root = os.path.realpath(root)
        os.makedirs(self.root, exist_ok=True)
        self._audit = os.path.join(self.root, ".audit.jsonl")

    def _resolve(self, path: str) -> str:
        full = os.path.realpath(os.path.join(self.root, path.lstrip("/")))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise MemoryError_(f"path escapes the memory root: {path}")
        if os.path.basename(full).startswith(".audit"):
            raise MemoryError_("the audit log is not a memory page")
        return full

    def _log(self, op: str, path: str, agent: str, run_id: str) -> None:
        with open(self._audit, "a", encoding="utf-8") as f:
            f.write(json.dumps({"op": op, "path": path, "agent": agent, "run_id": run_id,
                                "at": time.time()}) + "\n")

    def _history(self) -> list:
        if not os.path.exists(self._audit):
            return []
        with open(self._audit, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def owner(self, path: str):
        live = None
        for row in self._history():
            if row["path"] == path:
                live = None if row["op"] in ("delete", "erase") else (live or row["agent"])
        return live

    def _check_writer(self, path: str, agent: str) -> None:
        owner = self.owner(path)
        if owner is not None and owner != agent:
            raise MemoryError_(f"{path} is owned by {owner}; {agent} may read it but not write it")

    def view(self, path: str) -> str:
        with open(self._resolve(path), encoding="utf-8") as f:
            return f.read()

    def create(self, path: str, text: str, agent: str, run_id: str) -> None:
        full = self._resolve(path)
        self._check_writer(path, agent)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(text)
        self._log("create", path, agent, run_id)

    def str_replace(self, path: str, old: str, new: str, agent: str, run_id: str) -> None:
        full = self._resolve(path)
        self._check_writer(path, agent)
        text = self.view(path)
        if text.count(old) != 1:
            raise MemoryError_("old text must appear exactly once")
        with open(full, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new))
        self._log("str_replace", path, agent, run_id)

    def delete(self, path: str, agent: str, run_id: str) -> None:
        full = self._resolve(path)
        self._check_writer(path, agent)
        os.remove(full)
        self._log("delete", path, agent, run_id)

    def injected(self, max_lines: int = 200, max_bytes: int = 25_000) -> str:
        """The part of memory loaded into every session: the head of the index, kept small."""
        try:
            text = self.view(self.INDEX)
        except FileNotFoundError:
            return ""
        head = "\n".join(text.split("\n")[:max_lines])
        return head.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")

    def provenance(self, path: str) -> list:
        """Run ids that wrote the current version of this page."""
        runs = []
        for row in self._history():
            if row["path"] == path:
                runs = [] if row["op"] in ("delete", "erase") else runs + [row["run_id"]]
        return runs

    def forget(self, run_ids, erase: bool = False, requested_by: str = "retention") -> list:
        """Pages that still exist and were derived from any of these runs. With erase=True the
        pages are removed as well, whoever owns them, and each removal is logged."""
        wanted = set(run_ids)
        paths = {row["path"] for row in self._history()}
        found = sorted(p for p in paths
                       if os.path.exists(self._resolve(p)) and wanted & set(self.provenance(p)))
        if erase:
            for p in found:
                os.remove(self._resolve(p))
                self._log("erase", p, requested_by, ",".join(sorted(wanted)))
        return found
