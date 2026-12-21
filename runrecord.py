"""The run record: one agent run captured as structured, replayable data.

Three kinds of row, all append-only and joined by run_id:

  RunHeader  written once when a run starts. Says who ran what, under which versions.
  Event      written for every step, in order: model call, tool call, tool result, and so on.
  Outcome    written later, often by a different system, when the world reports what happened
             (the reviewer hid it, the ticket reopened, the change was reverted).

Rows are only ever appended. The one exception is erase(), the retention and erasure rule: it
removes every row of the named runs and leaves a line saying that it did. Pass a redact function
to the store and every payload goes through it before it is written, because a secret written
to an append-only file stays there.

Nothing here depends on a model vendor, an agent framework or a database. The store is three
JSON Lines files so the format can be read without this code.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Optional

try:
    import fcntl
except ImportError:        # not on Windows; appends are then safe for one writer only
    fcntl = None

SCHEMA_VERSION = "0.2"
EVENT_TYPES = ("model_call", "tool_call", "tool_result", "human_input", "error", "final")


@dataclass(frozen=True)
class Versions:
    """Everything that can change an agent's behaviour, pinned for one run."""
    model: str
    prompt: str
    tools: str
    harness: str


@dataclass
class RunHeader:
    run_id: str
    agent: str            # the registry name of the agent
    owner: str            # the team that answers for it
    acting_as: str        # the identity the run used: a user, a service account, the agent's own
    versions: Versions
    input: Any            # the task as given, or a reference to where it is stored
    started_at: float
    parent_run_id: Optional[str] = None   # set when another agent started this run
    schema_version: str = SCHEMA_VERSION


@dataclass
class Event:
    run_id: str
    seq: int              # 0, 1, 2 ... with no gaps
    type: str             # one of EVENT_TYPES
    name: str             # the model or tool name; empty for human_input and final
    payload: Any          # arguments, result, message or error text
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    at: float = 0.0
    call_id: str = ""     # pairs a tool_result with its tool_call when calls run in parallel


@dataclass
class Outcome:
    run_id: str
    signal: str           # for example "reviewer_hidden", "ticket_reopened", "reverted"
    value: Any            # True/False, a number or a label
    source: str           # the system or person that reported it
    observed_at: float


@dataclass
class Trajectory:
    header: RunHeader
    events: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)

    def cost_usd(self) -> float:
        return round(sum(e.cost_usd for e in self.events), 6)

    def tool_calls(self) -> list:
        return [e for e in self.events if e.type == "tool_call"]

    def final_output(self) -> Any:
        for e in reversed(self.events):
            if e.type == "final":
                return e.payload
        return None


class RunStore:
    """Append-only store. Safe for several writers on one machine: each append takes a file lock."""

    def __init__(self, directory: str, redact: Optional[Callable[[Any], Any]] = None):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.redact = redact or (lambda payload: payload)
        self.damaged_lines = 0     # lines that could not be read, usually a write cut short

    def _append(self, name: str, row: dict, number_within_run: bool = False) -> dict:
        """Append one row under a lock. Events get the next sequence number for their run here,
        inside the lock, so two writers can never hand out the same number."""
        with open(os.path.join(self.dir, name), "a+", encoding="utf-8") as f:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            existing = f.read()
            if number_within_run:
                row["seq"] = sum(1 for r in self._parse(existing) if r["run_id"] == row["run_id"])
            torn = "\n" if existing and not existing.endswith("\n") else ""
            f.write(torn + json.dumps(row, sort_keys=True) + "\n")
        return row

    def _parse(self, text: str, count_damage: bool = False) -> Iterator[dict]:
        for line in text.split("\n"):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if count_damage:
                    self.damaged_lines += 1

    def _rows(self, name: str) -> Iterator[dict]:
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            yield from self._parse(f.read(), count_damage=True)

    def start_run(self, agent: str, owner: str, acting_as: str, versions: Versions,
                  input: Any, parent_run_id: Optional[str] = None) -> RunHeader:
        header = RunHeader(run_id=uuid.uuid4().hex, agent=agent, owner=owner, acting_as=acting_as,
                           versions=versions, input=self.redact(input), started_at=time.time(),
                           parent_run_id=parent_run_id)
        self._append("runs.jsonl", asdict(header))
        return header

    def append(self, run_id: str, type: str, name: str = "", payload: Any = None, **metrics) -> Event:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {type}")
        event = Event(run_id=run_id, seq=-1, type=type, name=name,
                      payload=self.redact(payload), at=time.time(), **metrics)
        event.seq = self._append("events.jsonl", asdict(event), number_within_run=True)["seq"]
        return event

    def erase(self, run_ids, reason: str, requested_by: str) -> int:
        """The retention and erasure rule: remove every row of these runs, and record that it was
        done. Returns the number of rows removed. Erase the memory pages derived from the same
        runs with FileMemory.forget(run_ids, erase=True)."""
        gone, removed = set(run_ids), 0
        for name in ("runs.jsonl", "events.jsonl", "outcomes.jsonl"):
            path = os.path.join(self.dir, name)
            if not os.path.exists(path):
                continue
            with open(path, "r+", encoding="utf-8") as f:
                if fcntl:
                    fcntl.flock(f, fcntl.LOCK_EX)
                rows = list(self._parse(f.read()))
                kept = [r for r in rows if r["run_id"] not in gone]
                removed += len(rows) - len(kept)
                f.seek(0)
                f.truncate()
                f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in kept)
        self._append("erasures.jsonl", {"run_ids": sorted(gone), "reason": reason,
                                        "requested_by": requested_by, "rows_removed": removed,
                                        "at": time.time()})
        return removed

    def record_outcome(self, run_id: str, signal: str, value: Any, source: str) -> Outcome:
        outcome = Outcome(run_id=run_id, signal=signal, value=value, source=source,
                          observed_at=time.time())
        self._append("outcomes.jsonl", asdict(outcome))
        return outcome

    def load(self, run_id: str) -> Trajectory:
        header = None
        for r in self._rows("runs.jsonl"):
            if r["run_id"] == run_id:
                r = dict(r)
                r["versions"] = Versions(**r["versions"])
                header = RunHeader(**r)
        if header is None:
            raise KeyError(run_id)
        events = sorted((Event(**r) for r in self._rows("events.jsonl") if r["run_id"] == run_id),
                        key=lambda e: e.seq)
        if [e.seq for e in events] != list(range(len(events))):
            raise ValueError(f"run {run_id} has a gap in its event sequence")
        outcomes = [Outcome(**r) for r in self._rows("outcomes.jsonl") if r["run_id"] == run_id]
        return Trajectory(header, events, outcomes)

    def run_ids(self) -> list:
        return [r["run_id"] for r in self._rows("runs.jsonl")]

    def failures(self, signal: str, bad_value: Any = True) -> list:
        """Runs whose outcome says they went wrong. These are the next test cases."""
        return sorted({r["run_id"] for r in self._rows("outcomes.jsonl")
                       if r["signal"] == signal and r["value"] == bad_value})
