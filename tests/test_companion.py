import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import demo
from gate import decide, pass_all, pass_rate
from memory import FileMemory, MemoryError_
from replay import replay
from runrecord import RunStore, Versions

V = Versions("m", "p", "t", "h")


class RunRecordTests(unittest.TestCase):
    def setUp(self):
        self.store = RunStore(tempfile.mkdtemp())

    def test_round_trip_and_sequence(self):
        rid = demo.run(self.store, demo.policy_v1, V, {"order": "A100"})
        t = self.store.load(rid)
        self.assertEqual([e.seq for e in t.events], [0, 1, 2, 3, 4])
        self.assertEqual([e.type for e in t.events],
                         ["tool_call", "tool_result", "tool_call", "tool_result", "final"])
        self.assertEqual(t.final_output(), "refunded")
        self.assertEqual(t.header.versions, V)

    def test_a_second_process_continues_the_sequence(self):
        rid = demo.run(self.store, demo.policy_v1, V, {"order": "A100"})
        again = RunStore(self.store.dir)
        self.assertEqual(again.append(rid, "error", payload="late").seq, 5)

    def test_unknown_event_type_is_refused(self):
        h = self.store.start_run("a", "o", "id", V, {})
        with self.assertRaises(ValueError):
            self.store.append(h.run_id, "thought")

    def test_outcomes_join_later_and_find_failures(self):
        good = demo.run(self.store, demo.policy_v1, V, {"order": "A100"})
        bad = demo.run(self.store, demo.policy_v1, V, {"order": "A200"})
        self.store.record_outcome(bad, "refund_reversed", True, "ledger")
        self.store.record_outcome(good, "refund_reversed", False, "ledger")
        self.assertEqual(self.store.failures("refund_reversed"), [bad])
        self.assertEqual(len(self.store.load(bad).outcomes), 1)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.store = RunStore(tempfile.mkdtemp())

    def test_unchanged_policy_replays_identically(self):
        rid = demo.run(self.store, demo.policy_v1, V, {"order": "A200"})
        r = replay(self.store.load(rid), demo.policy_v1)
        self.assertTrue(r.identical)
        self.assertEqual(r.matched_steps, 2)

    def test_changed_policy_reports_first_divergence(self):
        rid = demo.run(self.store, demo.policy_v1, V, {"order": "A200"})
        r = replay(self.store.load(rid), demo.policy_v2)
        self.assertEqual(r.diverged_at, 1)
        self.assertEqual(r.recorded["name"], "issue_refund")
        self.assertEqual(r.candidate, {"type": "final", "output": "escalated"})
        self.assertFalse(r.identical)

    def test_replay_never_calls_a_tool(self):
        rid = demo.run(self.store, demo.policy_v1, V, {"order": "A100"})
        saved, demo.TOOLS["issue_refund"] = demo.TOOLS["issue_refund"], None
        try:
            self.assertTrue(replay(self.store.load(rid), demo.policy_v1).identical)
        finally:
            demo.TOOLS["issue_refund"] = saved


class GateTests(unittest.TestCase):
    def test_rates(self):
        r = {"a": [True, True, True], "b": [True, False, True]}
        self.assertAlmostEqual(pass_rate(r), 5 / 6)
        self.assertAlmostEqual(pass_all(r), 0.5)

    def test_promotes_a_clean_improvement(self):
        d = decide({"a": [True] * 3}, {"a": [True] * 3}, {"b": [False] * 3}, {"b": [True] * 3})
        self.assertTrue(d.promote)

    def test_holds_on_any_regression(self):
        d = decide({"a": [True] * 3}, {"a": [True, False, True]}, {"b": [False] * 3}, {"b": [True] * 3})
        self.assertFalse(d.promote)
        self.assertIn("used to pass", d.reasons[0])

    def test_holds_when_regression_task_was_skipped(self):
        d = decide({"a": [True], "c": [True]}, {"a": [True]}, {"b": [True]}, {"b": [True]})
        self.assertFalse(d.promote)

    def test_holds_when_holdout_falls(self):
        d = decide({"a": [True]}, {"a": [True]}, {"b": [False]}, {"b": [True]},
                   baseline_holdout={"h": [True, True]}, candidate_holdout={"h": [True, False]})
        self.assertFalse(d.promote)

    def test_cost_rise_needs_a_gain(self):
        same = dict(baseline_regression={"a": [True]}, candidate_regression={"a": [True]},
                    baseline_cost_per_pass=1.0, candidate_cost_per_pass=1.5)
        self.assertFalse(decide(baseline_capability={"b": [True]}, candidate_capability={"b": [True]}, **same).promote)
        self.assertTrue(decide(baseline_capability={"b": [False]}, candidate_capability={"b": [True]}, **same).promote)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = FileMemory(tempfile.mkdtemp())

    def test_paths_cannot_escape(self):
        for bad in ("../x.md", "/../../etc/passwd", "a/../../x.md", ".audit.jsonl"):
            with self.assertRaises(MemoryError_):
                self.m.create(bad, "x", "agent", "run1")

    def test_one_writer_per_page(self):
        self.m.create("notes/a.md", "one", "agent-1", "run1")
        with self.assertRaises(MemoryError_):
            self.m.str_replace("notes/a.md", "one", "two", "agent-2", "run2")
        self.m.str_replace("notes/a.md", "one", "two", "agent-1", "run3")
        self.assertEqual(self.m.view("notes/a.md"), "two")

    def test_provenance_and_forget(self):
        self.m.create("a.md", "x", "agent-1", "run1")
        self.m.create("b.md", "y", "agent-1", "run2")
        self.m.str_replace("b.md", "y", "z", "agent-1", "run1")
        self.assertEqual(self.m.forget(["run1"]), ["a.md", "b.md"])
        self.m.delete("a.md", "agent-1", "run9")
        self.assertEqual(self.m.forget(["run1"]), ["b.md"])
        self.m.create("a.md", "fresh", "agent-2", "run10")
        self.assertEqual(self.m.provenance("a.md"), ["run10"])

    def test_injected_layer_is_capped(self):
        self.m.create("MEMORY.md", "\n".join(f"line {i}" for i in range(500)), "agent-1", "run1")
        self.assertEqual(len(self.m.injected().split("\n")), 200)
        self.assertLessEqual(len(self.m.injected(max_bytes=100).encode()), 100)


if __name__ == "__main__":
    unittest.main()
