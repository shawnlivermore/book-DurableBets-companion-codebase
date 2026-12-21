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


class ReviewFindingsTests(unittest.TestCase):
    """One test for each failure found in the December 2026 review."""

    def test_gate_holds_when_a_regression_task_has_no_trials(self):
        d = decide({"a": [True, True]}, {"a": []}, {"c": [True]}, {"c": [True]})
        self.assertFalse(d.promote)

    def test_gate_holds_when_hard_tasks_are_dropped(self):
        d = decide({"a": [True]}, {"a": [True]},
                   {"easy": [True] * 3, "hard": [False] * 3}, {"easy": [True] * 3},
                   {"h1": [True] * 3, "h2": [False] * 3}, {"h1": [True] * 3})
        self.assertFalse(d.promote)
        self.assertTrue(any("capability tasks not run" in r for r in d.reasons))
        self.assertTrue(any("held-out tasks not run" in r for r in d.reasons))

    def test_gate_holds_above_the_cost_ceiling_whatever_the_gain(self):
        d = decide({"a": [True]}, {"a": [True]}, {"c": [True] * 19 + [False]}, {"c": [True] * 20},
                   {"h": [True]}, {"h": [True]}, 0.04, 4.0)
        self.assertFalse(d.promote)

    def test_gate_says_which_checks_it_did_not_run(self):
        d = decide({"a": [True]}, {"a": [True]}, {"c": [True]}, {"c": [True]})
        self.assertTrue(d.promote)
        self.assertEqual(sum("not checked" in r for r in d.reasons), 2)

    def test_gate_holds_when_a_flaky_task_stops_passing(self):
        d = decide({"a": [True, True, False]}, {"a": [False] * 3}, {"c": [True]}, {"c": [True]})
        self.assertFalse(d.promote)

    def _parallel_run(self, store, ids):
        h = store.start_run("x", "t", "svc", V, {"q": 1})
        a, b = ids
        store.append(h.run_id, "tool_call", "A", {"k": 1}, call_id=a)
        store.append(h.run_id, "tool_call", "B", {"k": 2}, call_id=b)
        if a:   # with ids, results may come back in either order
            store.append(h.run_id, "tool_result", "B", "resultB", call_id=b)
            store.append(h.run_id, "tool_result", "A", "resultA", call_id=a)
        else:
            store.append(h.run_id, "tool_result", "A", "resultA")
            store.append(h.run_id, "tool_result", "B", "resultB")
        store.append(h.run_id, "final", payload="done")
        return store.load(h.run_id)

    def test_replay_pairs_parallel_results_with_their_calls(self):
        for ids in (("", ""), ("c1", "c2")):
            seen = []

            def policy(transcript):
                seen[:] = [m["content"] for m in transcript if m["role"] == "tool_result"]
                if len(seen) == 0:
                    return {"type": "tool_call", "name": "A", "args": {"k": 1}}
                if len(seen) == 1:
                    return {"type": "tool_call", "name": "B", "args": {"k": 2}}
                return {"type": "final", "output": "done"}

            r = replay(self._parallel_run(RunStore(tempfile.mkdtemp()), ids), policy)
            self.assertEqual(seen, ["resultA", "resultB"])
            self.assertTrue(r.identical)

    def test_two_writers_never_leave_a_gap(self):
        d = tempfile.mkdtemp()
        one, two = RunStore(d), RunStore(d)
        h = one.start_run("x", "t", "svc", V, {})
        one.append(h.run_id, "tool_call", "A", {})
        two.append(h.run_id, "tool_call", "A", {})
        one.append(h.run_id, "tool_result", "A", 1)
        self.assertEqual([e.seq for e in one.load(h.run_id).events], [0, 1, 2])

    def test_a_line_cut_short_is_skipped_and_counted(self):
        store = RunStore(tempfile.mkdtemp())
        h = store.start_run("x", "t", "svc", V, {})
        store.append(h.run_id, "tool_call", "A", {})
        with open(os.path.join(store.dir, "events.jsonl"), "a") as f:
            f.write('{"run_id": "zz", "se')
        store.append(h.run_id, "final", payload="done")
        t = store.load(h.run_id)
        self.assertEqual([e.seq for e in t.events], [0, 1])
        self.assertGreaterEqual(store.damaged_lines, 1)

    def test_redaction_runs_before_anything_is_written(self):
        store = RunStore(tempfile.mkdtemp(), redact=lambda p: "[redacted]" if "card" in str(p) else p)
        h = store.start_run("x", "t", "svc", V, {"card": "4111"})
        store.append(h.run_id, "tool_call", "pay", {"card": "4111"})
        for name in ("runs.jsonl", "events.jsonl"):
            with open(os.path.join(store.dir, name)) as f:
                self.assertNotIn("4111", f.read())

    def test_erase_removes_the_run_and_logs_it(self):
        store = RunStore(tempfile.mkdtemp())
        keep = demo.run(store, demo.policy_v1, V, {"order": "A100"})
        gone = demo.run(store, demo.policy_v1, V, {"order": "A200"})
        store.record_outcome(gone, "reviewer_hidden", True, "desk")
        self.assertGreater(store.erase([gone], "erasure request", "privacy desk"), 0)
        self.assertEqual(store.run_ids(), [keep])
        self.assertRaises(KeyError, store.load, gone)
        self.assertEqual(len(list(store._rows("erasures.jsonl"))), 1)

    def test_forget_can_erase_the_pages_it_finds(self):
        m = FileMemory(tempfile.mkdtemp())
        m.create("p.md", "about one person", "agent-1", "run1")
        m.create("q.md", "about nobody", "agent-1", "run2")
        self.assertEqual(m.forget(["run1"], erase=True), ["p.md"])
        self.assertRaises(FileNotFoundError, m.view, "p.md")
        self.assertEqual(m.view("q.md"), "about nobody")
        self.assertEqual(m.forget(["run1"]), [])


if __name__ == "__main__":
    unittest.main()
