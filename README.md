# Durable Bets: companion code

Working code for the contracts described in *Durable Bets*, Chapter 8 and Appendix C. It has no
dependencies beyond Python 3.9 or later, calls no model and needs no API key.

The book's argument is that the tools around an agent expire faster than the decisions, so the
parts worth owning are the contracts. These four files are the smallest versions of those
contracts that actually run.

| File | Contract | What it shows |
|---|---|---|
| `runrecord.py` | The run record | One run as three append-only row types: header, ordered events, and outcomes that arrive later and join by `run_id` |
| `replay.py` | Replay | Re-running a recorded run against a changed agent without calling a tool, and reporting the first step where behaviour differs |
| `gate.py` | The promotion gate | Four checks a change must pass before it ships: regression, capability, held-out and cost |
| `memory.py` | Agent memory | A directory of plain files with path containment, one writer per page, and provenance that makes erasure possible |

`schemas/run-record.schema.json` states the run record as JSON Schema, so it can be implemented
in any language.

## Run it

```
python3 examples/demo.py
python3 -m unittest discover -s tests
```

The demo walks the improvement loop once with a scripted refund agent: capture two runs, attach
an outcome three days later, turn the failure into a memory note, replay the failed run against
a changed agent, and put the change through the gate.

## What this is not

It is a reference for the shape of the contracts, sized to be read in one sitting. It is not a
runtime, it does not scale past one machine, and the store is three text files. Appendix C of
the book reasons about what each contract needs at a larger size.

## Design choices worth arguing with

- **Outcomes are separate rows.** The signal that a run went wrong usually arrives days later
  from a system the agent never saw. A record that can only be scored at write time cannot
  learn from it.
- **Versions are pinned per run.** Model, prompt, tool definitions and harness are four
  independent ways to change behaviour. A run that does not say which of each it used cannot be
  compared with another.
- **Replay stops at the first divergence.** Recorded tool results are only valid while the
  candidate asks the same questions. Past that point the honest answer is "unknown offline".
- **The gate returns reasons.** A gate that only says no gets bypassed.
- **Memory writes carry a run id.** Without provenance a note cannot be traced, corrected
  against its source, or erased on request.

The event types line up with the operations in the OpenTelemetry generative-AI conventions
(model inference, agent invocation, tool execution) without depending on them. Those conventions
were still marked as in development when this was written.

## Status

Version 0.1, by Shawn Livermore. Released under the MIT License; see `LICENSE`.
