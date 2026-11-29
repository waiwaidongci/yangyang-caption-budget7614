"""End-to-end walkthrough of the two-team shared-budget workflow.

Run from the repository root::

    python3 -m two_team_budget.demo.run_demo
"""
from __future__ import annotations

import json

from two_team_budget.demo.sample import FIELDS, sample_rows
from two_team_budget.lifecycle import ReviewVerdict, TwoTeamCoordinator


def show(title, payload):
    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def main() -> None:
    coordinator = TwoTeamCoordinator(
        sample_rows("a"), sample_rows("b"), FIELDS, shared_budget=4,
    )

    show("initial joint maximin plan", {
        "union": coordinator.plan["union"],
        "budget_used": coordinator.plan["budget_used"],
        "min_information": coordinator.plan["min_information"],
        "teams": [
            {"team": f"team-{i}", **summary}
            for i, summary in enumerate(coordinator.plan["teams"])
        ],
    })

    # Team a is reviewed first, approved, and claims its list.
    coordinator.review("a", ReviewVerdict.APPROVE, note="MI and redundancy checks pass")
    claim_a = coordinator.claim("a", idempotency_key="shift-a-001")
    show("team a claim", {"accepted": claim_a.accepted, "granted": list(claim_a.granted)})

    # Retrying with the same key must not reserve anything twice.
    retry = coordinator.claim("a", idempotency_key="shift-a-001")
    show("idempotent retry", {"same_request": retry.request_id == claim_a.request_id,
                              "budget_used": coordinator.snapshot()["budget_used"]})

    # Team b has one field sent back by its reviewer; it re-plans with the
    # rejected field removed while a's claim stays on the books and in budget.
    planned_b = coordinator.snapshot()["teams"]["b"]["planned"]
    sent_back = planned_b[0]
    coordinator.review(
        "b", ReviewVerdict.REJECT, note="renderer probe unreliable for this field",
        rejected_fields=[sent_back],
    )
    coordinator.review("b", ReviewVerdict.APPROVE, note="revised list accepted")
    claim_b = coordinator.claim("b", idempotency_key="shift-b-001")
    show("team b claim after rejection and re-plan", {
        "rejected": sent_back,
        "accepted": claim_b.accepted,
        "granted": list(claim_b.granted),
        "reason": claim_b.reason,
    })

    show("handoff manifest (actual claims only)", coordinator.handoff())
    show("live snapshot", coordinator.snapshot())


if __name__ == "__main__":
    main()
