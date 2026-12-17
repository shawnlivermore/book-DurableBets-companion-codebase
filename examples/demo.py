"""End to end, with no model and no API key: record, score, remember, replay, gate.

The "agent" is a scripted policy for a refund desk, so every result is deterministic.
Run:  python3 examples/demo.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gate import decide
from memory import FileMemory
from replay import replay
from runrecord import RunStore, Versions

ORDERS = {"A100": {"total": 40.0, "delivered": True}, "A200": {"total": 900.0, "delivered": False}}
TOOLS = {"lookup_order": lambda args: ORDERS[args["order"]],
         "issue_refund": lambda args: {"refunded": args["amount"]}}


def policy_v1(transcript):
    """Looks the order up, then refunds the full amount whatever it finds."""
    order = transcript[0]["content"]["order"]
    results = [m["content"] for m in transcript if m["role"] == "tool_result"]
    if not results:
        return {"type": "tool_call", "name": "lookup_order", "args": {"order": order}}
    if len(results) == 1:
        return {"type": "tool_call", "name": "issue_refund", "args": {"order": order, "amount": results[0]["total"]}}
    return {"type": "final", "output": "refunded"}


def policy_v2(transcript):
    """Same, except refunds above 500 go to a person."""
    order = transcript[0]["content"]["order"]
    results = [m["content"] for m in transcript if m["role"] == "tool_result"]
    if not results:
        return {"type": "tool_call", "name": "lookup_order", "args": {"order": order}}
    if len(results) == 1:
        if results[0]["total"] > 500:
            return {"type": "final", "output": "escalated"}
        return {"type": "tool_call", "name": "issue_refund", "args": {"order": order, "amount": results[0]["total"]}}
    return {"type": "final", "output": "refunded"}


def run(store, policy, versions, task):
    """A minimal harness: call the policy, run its tool calls, write every step to the store."""
    header = store.start_run("refund-desk", "support-team", "svc-refund-desk", versions, task)
    transcript = [{"role": "input", "content": task}]
    while True:
        action = policy(transcript)
        if action["type"] == "final":
            store.append(header.run_id, "final", payload=action["output"])
            return header.run_id
        store.append(header.run_id, "tool_call", action["name"], action["args"])
        result = TOOLS[action["name"]](action["args"])
        store.append(header.run_id, "tool_result", action["name"], result, latency_ms=12)
        transcript += [{"role": "tool_call", "content": action},
                       {"role": "tool_result", "content": result}]


def main():
    work = tempfile.mkdtemp(prefix="durable-bets-")
    store = RunStore(os.path.join(work, "runs"))
    v1 = Versions(model="model-a", prompt="refund-v1", tools="tools-v1", harness="h1")

    # 1. Capture. Two production runs under version 1.
    small = run(store, policy_v1, v1, {"order": "A100"})
    large = run(store, policy_v1, v1, {"order": "A200"})
    print("1. captured", len(store.run_ids()), "runs;", len(store.load(large).events), "events in the second")

    # 2. Score. Three days later finance reverses the 900 refund. The outcome joins by run_id.
    store.record_outcome(large, "refund_reversed", True, source="finance-ledger")
    store.record_outcome(small, "refund_reversed", False, source="finance-ledger")
    failures = store.failures("refund_reversed")
    print("2. scored; runs with a bad outcome:", len(failures))

    # 3. Remember. The failure becomes a test case, and a note in memory with its provenance.
    memory = FileMemory(os.path.join(work, "memory"))
    memory.create("MEMORY.md", "- Refund rules: see rules/refunds.md\n", "refund-desk", large)
    memory.create("rules/refunds.md", "Refunds above 500 were reversed by finance. Escalate them.\n",
                  "refund-desk", large)
    print("3. remembered; pages derived from the failed run:", memory.forget([large]))

    # Replay the failed run against the changed agent. No tool is called.
    result = replay(store.load(large), policy_v2)
    print("   replay: matched", result.matched_steps, "step(s), then diverged at step", result.diverged_at)
    print("          recorded :", result.recorded)
    print("          candidate:", result.candidate)
    same = replay(store.load(small), policy_v2)
    print("   replay of the good run is identical:", same.identical)

    # 4. Promote. Three trials per task for each version, then the gate.
    def trials(policy, order, want):
        out = []
        for _ in range(3):
            s = RunStore(tempfile.mkdtemp(prefix="trial-"))
            out.append(s.load(run(s, policy, v1, {"order": order})).final_output() == want)
        return out

    decision = decide(
        baseline_regression={"small-refund": trials(policy_v1, "A100", "refunded")},
        candidate_regression={"small-refund": trials(policy_v2, "A100", "refunded")},
        baseline_capability={"large-refund": trials(policy_v1, "A200", "escalated")},
        candidate_capability={"large-refund": trials(policy_v2, "A200", "escalated")})
    print("4.", decision)


if __name__ == "__main__":
    main()
