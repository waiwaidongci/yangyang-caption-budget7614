"""Concurrent two-team claim/review lifecycle around the shared field budget.

The coordinator is the single authority over budget consumption. Every
state-changing call takes one lock and runs inside a short critical section,
which makes the shared-budget invariant safe under concurrent claim attempts:

* the union of *actually claimed* fields never exceeds the shared budget;
* an overlapping field is paid for only once;
* a retried request carrying the same idempotency key returns the original
  outcome and never reserves quota twice;
* when a reviewer sends fields back, the affected team re-plans without the
  rejected fields while every already-claimed list (its own and the other
  team's) is honoured and remains inside the budget;
* a team that can no longer build a usable list is suspended;
* the handoff manifest is built from actual claims only.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from .planning import candidates_for_team, plan_joint, replan_after_rejection


class TeamState(str, Enum):
    PLANNING = "planning"          # candidate list awaiting review
    APPROVED = "approved"          # review passed, ready to claim
    CLAIMED = "claimed"            # fields reserved against the shared budget
    RESUBMITTING = "resubmitting"  # some fields rejected, re-selection in review
    SUSPENDED = "suspended"        # no usable list remains
    REJECTED = "rejected"          # whole-list rejection with no replacement path


class ReviewVerdict(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"


@dataclass
class ClaimRequest:
    request_id: str
    team: str
    idempotency_key: str
    requested: tuple[str, ...]
    granted: tuple[str, ...] = ()
    accepted: bool = False
    reason: str = ""


@dataclass
class TeamRecord:
    name: str
    state: TeamState
    candidate: dict
    selected: list[str] = field(default_factory=list)          # current planned list
    claimed: list[str] = field(default_factory=list)           # actually reserved
    history: list[dict] = field(default_factory=list)          # audit trail


class BudgetExceeded(RuntimeError):
    """Raised when a claim cannot fit the remaining shared budget."""


class UnknownTeam(KeyError):
    pass


class TwoTeamCoordinator:
    """In-memory coordinator; one instance guards one shift's shared budget."""

    def __init__(
        self,
        rows_a: Sequence[dict],
        rows_b: Sequence[dict],
        fields: Sequence[str],
        shared_budget: int,
        *,
        label_field: str = "needs_recut",
        bin_count: int = 10,
        redundancy_cutoff: float = 0.86,
    ):
        if shared_budget < 1:
            raise ValueError("shared_budget must be at least one field")
        self.fields = tuple(fields)
        self.shared_budget = shared_budget
        self._lock = threading.RLock()
        self._idempotency: dict[tuple[str, str], ClaimRequest] = {}
        self._requests: dict[str, ClaimRequest] = {}

        candidate_a = candidates_for_team(
            rows_a, fields, label_field=label_field,
            bin_count=bin_count, redundancy_cutoff=redundancy_cutoff,
        )
        candidate_b = candidates_for_team(
            rows_b, fields, label_field=label_field,
            bin_count=bin_count, redundancy_cutoff=redundancy_cutoff,
        )
        plan = plan_joint(candidate_a, candidate_b, shared_budget)

        self.teams: dict[str, TeamRecord] = {}
        for name, candidate, summary in (
            ("a", candidate_a, plan["teams"][0]),
            ("b", candidate_b, plan["teams"][1]),
        ):
            selected = summary["selected"]
            state = TeamState.PLANNING if selected else TeamState.SUSPENDED
            self.teams[name] = TeamRecord(
                name=name, state=state, candidate=candidate, selected=list(selected),
            )
        self.plan = plan
        self._review_log: list[dict] = []

    # ------------------------------------------------------------------ views
    def _team(self, team: str) -> TeamRecord:
        try:
            return self.teams[team]
        except KeyError:
            raise UnknownTeam(team) from None

    def snapshot(self) -> dict:
        """Thread-safe read model used by reviewers and the handoff manifest."""
        with self._lock:
            claimed_union = self._claimed_union_locked()
            return {
                "shared_budget": self.shared_budget,
                "budget_used": len(claimed_union),
                "budget_remaining": self.shared_budget - len(claimed_union),
                "claimed_union": sorted(claimed_union),
                "teams": {
                    name: {
                        "state": record.state.value,
                        "planned": list(record.selected),
                        "claimed": list(record.claimed),
                        "mi_total": round(
                            sum(record.candidate["information"][f] for f in record.claimed), 12
                        ),
                        "candidate_order": record.candidate["accepted"],
                        "blocked": record.candidate["blocked"],
                        "history": list(record.history),
                    }
                    for name, record in self.teams.items()
                },
                "reviews": list(self._review_log),
            }

    def _claimed_union_locked(self) -> set[str]:
        union: set[str] = set()
        for record in self.teams.values():
            union.update(record.claimed)
        return union

    # ---------------------------------------------------------------- review
    def review(self, team: str, verdict: ReviewVerdict, note: str = "",
               rejected_fields: Sequence[str] | None = None) -> dict:
        """Reviewer decision. Rejections trigger a constrained re-plan."""
        with self._lock:
            record = self._team(team)
            rejected_fields = tuple(rejected_fields or ())
            unknown = [f for f in rejected_fields if f not in self.fields]
            if unknown:
                raise ValueError(f"unknown fields: {unknown}")
            not_available = [f for f in rejected_fields if f not in record.candidate["accepted"]]
            if not_available:
                raise ValueError(f"fields not in the team's candidate pool: {not_available}")
            if verdict == ReviewVerdict.APPROVE and rejected_fields:
                raise ValueError("rejected_fields can only accompany a rejection")

            event = {
                "team": team, "verdict": verdict.value, "note": note,
                "rejected_fields": list(rejected_fields),
                "planned_before": list(record.selected),
            }

            if verdict == ReviewVerdict.APPROVE:
                if record.state not in (TeamState.PLANNING, TeamState.RESUBMITTING):
                    raise RuntimeError(f"team {team} is not awaiting review (state={record.state.value})")
                record.state = TeamState.APPROVED
                event["planned_after"] = list(record.selected)
            else:
                if record.state not in (TeamState.PLANNING, TeamState.RESUBMITTING):
                    raise RuntimeError(f"team {team} is not awaiting review (state={record.state.value})")
                record.state = TeamState.RESUBMITTING if rejected_fields else TeamState.REJECTED
                if rejected_fields:
                    self._replan_locked(record, rejected_fields)
                event["planned_after"] = list(record.selected)
                event["state_after"] = record.state.value

            record.history.append(event)
            self._review_log.append(event)
            return event

    def _replan_locked(self, record: TeamRecord, rejected_fields: Sequence[str]) -> None:
        other = next(r for name, r in self.teams.items() if name != record.name)
        result = replan_after_rejection(
            record.candidate,
            rejected_fields,
            other_selected=other.claimed,
            claimed_union=self._claimed_union_locked(),
            shared_budget=self.shared_budget,
        )
        if not result["feasible"]:
            record.selected = []
            record.state = TeamState.SUSPENDED
            return
        record.selected = list(result["selected"])
        record.state = TeamState.RESUBMITTING

    # ----------------------------------------------------------------- claims
    def claim(self, team: str, idempotency_key: str) -> ClaimRequest:
        """Reserve the team's approved list against the shared budget.

        A repeated ``(team, idempotency_key)`` pair is a retry: the original
        request record is returned without touching the budget a second time.
        """
        with self._lock:
            key = (team, idempotency_key)
            repeated = self._idempotency.get(key)
            if repeated is not None:
                return repeated

            record = self._team(team)
            request = ClaimRequest(
                request_id=str(uuid.uuid4()),
                team=team,
                idempotency_key=idempotency_key,
                requested=tuple(record.selected),
            )

            if record.state == TeamState.SUSPENDED:
                request.reason = "team_suspended"
            elif record.state == TeamState.CLAIMED:
                request.reason = "already_claimed"
                request.granted = tuple(record.claimed)
                request.accepted = True
            elif record.state != TeamState.APPROVED:
                request.reason = f"not_approved:{record.state.value}"
            else:
                occupied = self._claimed_union_locked()
                wanted = set(record.selected)
                # Overlaps with existing claims cost nothing; only new fields
                # consume remaining budget.
                new_fields = wanted - occupied
                if len(occupied) + len(new_fields) > self.shared_budget:
                    request.reason = "budget_exceeded"
                else:
                    grant = sorted(wanted)
                    record.claimed = grant
                    record.selected = grant
                    record.state = TeamState.CLAIMED
                    request.granted = tuple(grant)
                    request.accepted = True
                    record.history.append({
                        "team": team, "verdict": "claim",
                        "granted": grant, "budget_used": len(occupied | wanted),
                    })

            self._idempotency[key] = request
            self._requests[request.request_id] = request
            return request

    def handoff(self) -> dict:
        """Manifest for the next shift: actual claims only, budget-checked."""
        with self._lock:
            union = self._claimed_union_locked()
            if len(union) > self.shared_budget:  # defensive invariant check
                raise BudgetExceeded("claimed union exceeds the shared budget")
            teams = []
            for name, record in self.teams.items():
                teams.append({
                    "team": name,
                    "state": record.state.value,
                    "fields": list(record.claimed),
                    "total_information": round(
                        sum(record.candidate["information"][f] for f in record.claimed), 12
                    ),
                })
            totals = [item["total_information"] for item in teams if item["fields"]]
            return {
                "shared_budget": self.shared_budget,
                "budget_used": len(union),
                "fields": sorted(union),
                "teams": teams,
                "min_team_information": min(totals) if totals else 0.0,
                "suspended_teams": [
                    name for name, record in self.teams.items()
                    if record.state == TeamState.SUSPENDED
                ],
            }
