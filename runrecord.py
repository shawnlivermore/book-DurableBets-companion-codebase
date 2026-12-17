"""The run record: one agent run captured as structured, replayable data.

Three kinds of row, all append-only and joined by run_id:

  RunHeader  written once when a run starts. Says who ran what, under which versions.
  Event      written for every step, in order: model call, tool call, tool result, and so on.
  Outcome    written later, often by a different system, when the world reports what happened
             (the reviewer hid it, the ticket reopened, the change was reverted).

Nothing here depends on a model vendor, an agent framework or a database. The store is three
JSON Lines files so the format can be read without this code.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Optional

SCHEMA_VERSION = "0.1"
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
    """Append-only store. There is no update and no delete."""

    def __init__(self, directory: str):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self._next_seq: dict = {}

    def _append(self, name: str, row: dict) -> None:
        with open(os.path.join(self.dir, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def _rows(self, name: str) -> Iterator[dict]:
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def start_run(self, agent: str, owner: str, acting_as: str, versions: Versions,
                  input: Any, parent_run_id: Optional[str] = None) -> RunHeader:
        header = RunHeader(run_id=uuid.uuid4().hex, agent=agent, owner=owner, acting_as=acting_as,
                           versions=versions, input=input, started_at=time.time(),
                           parent_run_id=parent_run_id)
        self._append("runs.jsonl", asdict(header))
        self._next_seq[header.run_id] = 0
        return header

    def append(self, run_id: str, type: str, name: str = "", payload: Any = None, **metrics) -> Event:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {type}")
        if run_id not in self._next_seq:
            self._next_seq[run_id] = sum(1 for r in self._rows("events.jsonl") if r["run_id"] == run_id)
        event = Event(run_id=run_id, seq=self._next_seq[run_id], type=type, name=name,
                      payload=payload, at=time.time(), **metrics)
        self._append("events.jsonl", asdict(event))
        self._next_seq[run_id] += 1
        return event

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
