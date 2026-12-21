"""Replay a recorded run against a changed agent, without touching the real tools.

A policy is any callable that takes the transcript so far and returns the next action:

    {"type": "tool_call", "name": "...", "args": {...}}    or    {"type": "final", "output": ...}

Replay feeds the policy the recorded input, and answers each tool call from the record for as
long as the candidate asks for the same call the original run made. The first time it asks for
something different, the record has no answer for it, so replay stops and reports where.

A model can ask for several tools in one turn, so calls and results do not always alternate.
Each result is paired with its own call: by call_id when the record carries one, and otherwise
in order, the first unanswered call taking the next result.

That limit is the point. Offline replay tells you exactly where a change first alters behaviour,
at no cost and with no side effects. Everything after that step needs a sandbox or shadow traffic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from runrecord import Trajectory


@dataclass
class ReplayResult:
    matched_steps: int                 # tool calls answered from the record
    diverged_at: Optional[int]         # index of the first tool call that differed; None if none did
    recorded: Any                      # what the original run did at that step
    candidate: Any                     # what the changed agent did at that step
    final_output: Any                  # the candidate's final answer, if it reached one
    same_final: Optional[bool]         # whether that answer equals the recorded one

    @property
    def identical(self) -> bool:
        return self.diverged_at is None and bool(self.same_final)


def replay(trajectory: Trajectory, policy: Callable[[list], dict], max_steps: int = 50) -> ReplayResult:
    recorded_calls = []
    events = trajectory.events
    claimed = set()
    for i, e in enumerate(events):
        if e.type == "tool_call":
            later = [j for j in range(i + 1, len(events))
                     if events[j].type == "tool_result" and j not in claimed]
            if e.call_id:
                later = [j for j in later if events[j].call_id == e.call_id]
            else:
                later = [j for j in later if not events[j].call_id]
            result = None
            if later:
                claimed.add(later[0])
                result = events[later[0]].payload
            recorded_calls.append(({"name": e.name, "args": e.payload}, result))

    transcript = [{"role": "input", "content": trajectory.header.input}]
    step = 0
    for _ in range(max_steps):
        action = policy(transcript)
        if action["type"] == "final":
            same = action["output"] == trajectory.final_output()
            diverged = step if step < len(recorded_calls) else None
            return ReplayResult(step, diverged, recorded_calls[step][0] if diverged is not None else None,
                                action if diverged is not None else None, action["output"],
                                same if diverged is None else False)
        call = {"name": action["name"], "args": action["args"]}
        if step >= len(recorded_calls) or call != recorded_calls[step][0]:
            was = recorded_calls[step][0] if step < len(recorded_calls) else {"type": "final"}
            return ReplayResult(step, step, was, call, None, None)
        transcript.append({"role": "tool_call", "content": call})
        transcript.append({"role": "tool_result", "content": recorded_calls[step][1]})
        step += 1
    raise RuntimeError("policy did not finish within max_steps")
