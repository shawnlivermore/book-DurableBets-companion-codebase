"""The promotion gate: a change ships only if the test sets say it should.

Inputs are plain results, one list of pass/fail trials per task, for the version in production
(the baseline) and the version asking to replace it (the candidate). Four checks:

  1. Regression set   No task the baseline passed on every trial may fail on any candidate trial,
                      and no task the baseline sometimes passed may stop passing altogether.
  2. Capability set   The candidate's pass rate may not fall by more than the noise margin.
  3. Held-out set     Tasks nobody tuned against. The candidate may not do worse than the baseline.
  4. Cost             Cost per passed task may not rise by more than the allowed share, unless the
                      capability set improved by at least the stated gain. Above a hard ceiling
                      no gain excuses it.

In every set the candidate must run every task the baseline ran, with at least one trial. A
candidate that drops its hard tasks has not improved. A check whose inputs were not supplied is
reported as not checked, so a promotion never reads as cleaner than it was.

The noise margin is yours to measure: run the baseline against itself and use the gap you see.
The default is a placeholder. Pass rates here pool trials, which is the simplest measure; with
many trials per task, compare task by task instead.

The gate returns a decision and every reason for it. It never edits the test sets, and the code
that proposes a change should not be able to either.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

Results = dict  # task_id -> list of bool, one per trial


def pass_rate(results: Results) -> float:
    """Share of single trials that passed."""
    trials = [t for ts in results.values() for t in ts]
    return sum(trials) / len(trials) if trials else 0.0


def pass_all(results: Results) -> float:
    """Share of tasks that passed on every trial: the measure a customer-facing agent needs."""
    return sum(all(ts) for ts in results.values()) / len(results) if results else 0.0


@dataclass
class Decision:
    promote: bool
    reasons: list = field(default_factory=list)
    numbers: dict = field(default_factory=dict)

    def __str__(self) -> str:
        head = "PROMOTE" if self.promote else "HOLD"
        return head + "".join(f"\n  - {r}" for r in self.reasons)


def _not_run(baseline: Results, candidate: Results) -> list:
    """Tasks the baseline ran that the candidate skipped or ran zero times."""
    return sorted(t for t in baseline if not candidate.get(t))


def decide(baseline_regression: Results, candidate_regression: Results,
           baseline_capability: Results, candidate_capability: Results,
           baseline_holdout: Optional[Results] = None, candidate_holdout: Optional[Results] = None,
           baseline_cost_per_pass: Optional[float] = None, candidate_cost_per_pass: Optional[float] = None,
           noise_margin: float = 0.03, max_cost_increase: float = 0.10,
           gain_that_justifies_cost: float = 0.05, cost_ceiling: float = 1.0) -> Decision:
    blocks, notes, unchecked = [], [], []

    missing = _not_run(baseline_regression, candidate_regression)
    if missing:
        blocks.append(f"regression tasks not run on the candidate: {missing}")
    regressed = sorted(t for t, trials in baseline_regression.items()
                       if trials and all(trials) and candidate_regression.get(t)
                       and not all(candidate_regression[t]))
    collapsed = sorted(t for t, trials in baseline_regression.items()
                       if any(trials) and not all(trials) and candidate_regression.get(t)
                       and not any(candidate_regression[t]))
    if regressed:
        blocks.append(f"regression set: {len(regressed)} task(s) that used to pass now fail: {regressed}")
    if collapsed:
        blocks.append(f"regression set: {len(collapsed)} task(s) that sometimes passed now never pass: {collapsed}")
    if not regressed and not collapsed:
        notes.append("regression set: nothing that used to pass now fails")

    missing = _not_run(baseline_capability, candidate_capability)
    if missing:
        blocks.append(f"capability tasks not run on the candidate: {missing}")
    b_cap, c_cap = pass_rate(baseline_capability), pass_rate(candidate_capability)
    if c_cap < b_cap - noise_margin:
        blocks.append(f"capability set fell from {b_cap:.1%} to {c_cap:.1%}")
    else:
        notes.append(f"capability set: {b_cap:.1%} to {c_cap:.1%}")

    numbers = {"capability_baseline": b_cap, "capability_candidate": c_cap,
               "regression_all_trials_candidate": pass_all(candidate_regression)}

    if baseline_holdout is not None and candidate_holdout is not None:
        missing = _not_run(baseline_holdout, candidate_holdout)
        if missing:
            blocks.append(f"held-out tasks not run on the candidate: {missing}")
        b_h, c_h = pass_rate(baseline_holdout), pass_rate(candidate_holdout)
        numbers.update(holdout_baseline=b_h, holdout_candidate=c_h)
        if c_h < b_h:
            blocks.append(f"held-out set fell from {b_h:.1%} to {c_h:.1%}: the gain did not generalize")
        else:
            notes.append(f"held-out set: {b_h:.1%} to {c_h:.1%}")
    else:
        unchecked.append("held-out set: not supplied, so not checked")

    if baseline_cost_per_pass is not None and candidate_cost_per_pass is not None and baseline_cost_per_pass > 0:
        rise = candidate_cost_per_pass / baseline_cost_per_pass - 1
        numbers["cost_change"] = rise
        if rise > cost_ceiling:
            blocks.append(f"cost per passed task rose {rise:.0%}, above the ceiling no gain excuses")
        elif rise > max_cost_increase and c_cap - b_cap < gain_that_justifies_cost:
            blocks.append(f"cost per passed task rose {rise:.0%} without a matching gain")
        else:
            notes.append(f"cost per passed task changed by {rise:+.0%}")
    else:
        unchecked.append("cost: not supplied, so not checked")

    return Decision(promote=not blocks, reasons=(blocks or notes) + unchecked, numbers=numbers)
