"""Two-team field planning under a shared field budget.

Each team ranks fields on its own 退修 (recut) sample by mutual information and
drops within-team redundant fields. A joint planner then picks one candidate
list per team so that:

* union size never exceeds the shared budget (an overlapping field is paid for
  once);
* the smaller of the two teams' total mutual information is as large as
  possible (maximin);
* ties are broken by the larger combined MI, then by lexicographic lists so
  every rerun is deterministic.

A team that cannot form any usable list is suspended instead of being handed an
empty selection.
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

from .statistics import field_profile


def candidates_for_team(
    rows: Sequence[dict],
    fields: Sequence[str],
    *,
    label_field: str = "needs_recut",
    bin_count: int = 10,
    redundancy_cutoff: float = 0.86,
) -> dict:
    """Build the ordered, redundancy-free candidate fields for one team."""
    profile = field_profile(
        rows, fields, label_field, bin_count=bin_count, redundancy_cutoff=redundancy_cutoff,
    )
    information = profile["information"]
    redundant = profile["redundant"]

    # Greedy MI walk, mirroring the single-team algorithm: walk the MI ranking
    # and keep a field only when no already-kept field is too correlated.
    accepted: list[str] = []
    blocked: dict[str, str] = {}
    for field in profile["order"]:
        if information[field] <= 0.0:
            blocked[field] = ""
            continue
        blocker = next((kept for kept in accepted if kept in redundant[field]), "")
        if blocker:
            blocked[field] = blocker
        else:
            accepted.append(field)

    return {
        "fields": list(fields),
        "order": profile["order"],
        "information": information,
        "redundant": redundant,
        "accepted": accepted,
        "blocked": blocked,
        "cutoff": redundancy_cutoff,
    }


def _subsets(fields: Sequence[str]) -> Iterable[tuple[str, ...]]:
    for size in range(1, len(fields) + 1):
        for combo in combinations(fields, size):
            yield combo


def plan_joint(team_a: dict, team_b: dict, shared_budget: int) -> dict:
    """Exhaustively choose candidate lists maximising min(team MI totals).

    Only redundancy-free, strictly positive-MI fields returned by
    :func:`candidates_for_team` may be used, which also enforces the
    within-team de-duplication rule.
    """
    if shared_budget < 1:
        raise ValueError("shared_budget must be at least one field")

    options_a = list(_subsets(team_a["accepted"]))
    options_b = list(_subsets(team_b["accepted"]))

    best: dict | None = None
    for list_a in options_a:
        info_a = sum(team_a["information"][f] for f in list_a)
        set_a = set(list_a)
        for list_b in options_b:
            union = set_a | set(list_b)
            if len(union) > shared_budget:
                continue
            info_b = sum(team_b["information"][f] for f in list_b)
            weaker = min(info_a, info_b)
            combined = info_a + info_b
            # Deterministic maximin ordering: weaker team first, then combined
            # MI, then prefer lists that spend less of the shared budget, then
            # lexicographic field lists for stable reruns.
            score = (round(weaker, 12), round(combined, 12), -len(union))
            chosen = (list(list_a), list(list_b))
            if best is None or score > best["score"] or (
                score == best["score"] and chosen < best["lists"]
            ):
                best = {
                    "score": score,
                    "lists": chosen,
                    "union": sorted(union),
                    "team_information": [info_a, info_b],
                }

    if best is None:
        return {
            "feasible": False,
            "shared_budget": shared_budget,
            "teams": [_team_summary(team_a, []), _team_summary(team_b, [])],
            "union": [],
            "min_information": 0.0,
            "combined_information": 0.0,
            "suspended": [
                name for name, team in (("a", team_a), ("b", team_b)) if not team["accepted"]
            ],
        }

    list_a, list_b = best["lists"]
    info_a, info_b = best["team_information"]
    return {
        "feasible": True,
        "shared_budget": shared_budget,
        "teams": [_team_summary(team_a, list_a), _team_summary(team_b, list_b)],
        "union": best["union"],
        "budget_used": len(best["union"]),
        "min_information": round(min(info_a, info_b), 12),
        "combined_information": round(info_a + info_b, 12),
        "suspended": [
            name for name, team in (("a", team_a), ("b", team_b)) if not team["accepted"]
        ],
    }


def _team_summary(team: dict, selected: Sequence[str]) -> dict:
    return {
        "selected": list(selected),
        "total_information": round(sum(team["information"][f] for f in selected), 12),
        "candidate_order": team["accepted"],
        "mi_ranking": team["order"],
        "blocked": team["blocked"],
    }


def replan_after_rejection(
    team: dict,
    rejected_fields: Sequence[str],
    other_selected: Sequence[str],
    claimed_union: Sequence[str],
    shared_budget: int,
) -> dict:
    """Re-select for one team after some of its fields were sent back.

    Rejected fields are removed from the candidate pool. Fields already claimed
    by either team stay in the union and keep counting against the budget;
    retrying never reserves a field twice.
    """
    rejected = set(rejected_fields)
    pruned = {
        **team,
        "accepted": [f for f in team["accepted"] if f not in rejected],
        "blocked": {f: reason for f, reason in team["blocked"].items() if f not in rejected},
    }
    occupied = set(claimed_union)
    other = set(other_selected)

    best: dict | None = None
    for candidate in _subsets(pruned["accepted"]):
        candidate_set = set(candidate)
        # Already-claimed fields are retained; only genuinely new fields spend
        # additional budget.
        new_fields = candidate_set - occupied
        if len(occupied | candidate_set) > shared_budget:
            continue
        total = sum(team["information"][f] for f in candidate)
        score = (round(total, 12), -len(new_fields))
        chosen = list(candidate)
        if best is None or score > best["score"] or (score == best["score"] and chosen < best["list"]):
            best = {"score": score, "list": chosen, "new_fields": sorted(new_fields)}

    if best is None:
        return {
            "feasible": False,
            "selected": [],
            "total_information": 0.0,
            "new_fields": [],
            "rejected": sorted(rejected),
            "budget_used": len(occupied),
            "suspended": True,
        }

    return {
        "feasible": True,
        "selected": best["list"],
        "total_information": round(sum(team["information"][f] for f in best["list"]), 12),
        "new_fields": best["new_fields"],
        "rejected": sorted(rejected),
        "budget_used": len(occupied | set(best["list"])),
        "suspended": False,
        "other_overlap": sorted(other & set(best["list"])),
    }
