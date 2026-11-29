import math
import random
import threading
import unittest
from itertools import combinations

from two_team_budget.demo.sample import FIELDS, sample_rows
from two_team_budget.lifecycle import (
    ReviewVerdict,
    TeamState,
    TwoTeamCoordinator,
    UnknownTeam,
)
from two_team_budget.planning import (
    candidates_for_team,
    plan_joint,
    replan_after_rejection,
)
from two_team_budget.statistics import (
    discrete_mutual_information,
    pearson,
    quantile_bins,
)


def signal_rows(n, signal_field, *, strength=1.0, seed=0, extra_fields=()):
    """Rows whose label is a (possibly noisy) threshold of one field."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = {"id": f"x{i:03d}"}
        value = rng.random()
        for field in (signal_field, *extra_fields):
            row[field] = value if field == signal_field else rng.random()
        if rng.random() < strength:
            label = int(value > 0.5)
        else:
            label = rng.randint(0, 1)
        row["needs_recut"] = label
        rows.append(row)
    return rows


class StatisticsTests(unittest.TestCase):
    def test_quantile_bins_partition_and_ties(self):
        values = [float(i) for i in range(100)]
        bins = quantile_bins(values, 10)
        self.assertEqual(len(set(bins)), 10)
        self.assertEqual(min(bins), 0)
        self.assertEqual(max(bins), 9)
        # Monotone mapping.
        self.assertTrue(all(bins[i] <= bins[i + 1] for i in range(99)))
        # Ties never split across bins.
        ties = [1.0, 1.0, 1.0, 5.0, 5.0]
        out = quantile_bins(ties, 4)
        self.assertEqual(len({out[0], out[1], out[2]}), 1)
        self.assertEqual(len({out[3], out[4]}), 1)

    def test_mutual_information_bounds_and_determinism(self):
        labels = [i % 2 for i in range(200)]
        # X determines Y exactly: I(X; Y) = H(Y) = ln 2.
        xs = labels[:]
        self.assertAlmostEqual(discrete_mutual_information(xs, labels), math.log(2), places=10)
        # Constant column carries zero information.
        self.assertEqual(discrete_mutual_information([7] * 200, labels), 0.0)

    def test_pearson_known_values(self):
        xs = [float(i) for i in range(50)]
        self.assertAlmostEqual(pearson(xs, xs), 1.0, places=12)
        self.assertAlmostEqual(pearson(xs, [-v for v in xs]), -1.0, places=12)
        self.assertEqual(pearson([3.0] * 10, xs[:10]), 0.0)

    def test_demo_profile_flags_density_as_redundant(self):
        profile = candidates_for_team(sample_rows("a"), FIELDS)
        # glyph_density is an affine twin of speech_rate: it must be blocked.
        self.assertIn("glyph_density", profile["blocked"])
        self.assertEqual(profile["blocked"]["glyph_density"], "speech_rate")
        # Every accepted field has strictly positive MI and follows MI order.
        accepted = profile["accepted"]
        info = profile["information"]
        self.assertTrue(all(info[f] > 0 for f in accepted))
        ranks = [profile["order"].index(f) for f in accepted]
        self.assertEqual(ranks, sorted(ranks))


class PlanningTests(unittest.TestCase):
    def _coordinator_inputs(self, seed_a=1, seed_b=2):
        fields = ["f1", "f2", "f3"]
        rows_a = signal_rows(240, "f1", strength=0.95, seed=seed_a, extra_fields=("f2", "f3"))
        rows_b = signal_rows(240, "f2", strength=0.95, seed=seed_b, extra_fields=("f1", "f3"))
        ca = candidates_for_team(rows_a, fields)
        cb = candidates_for_team(rows_b, fields)
        return fields, ca, cb

    def test_plan_respects_budget_and_overlap_counts_once(self):
        fields, ca, cb = self._coordinator_inputs()
        plan = plan_joint(ca, cb, 2)
        self.assertTrue(plan["feasible"])
        self.assertLessEqual(plan["budget_used"], 2)
        # Overlapping selection is feasible even when budget is one field.
        narrow = plan_joint(ca, cb, 1)
        self.assertTrue(narrow["feasible"])
        self.assertLessEqual(narrow["budget_used"], 1)
        self.assertEqual(
            set(narrow["teams"][0]["selected"]), set(narrow["teams"][1]["selected"])
        )

    def test_plan_is_maximin_optimal(self):
        fields, ca, cb = self._coordinator_inputs()
        budget = 2
        plan = plan_joint(ca, cb, budget)

        def total(team, combo):
            return sum(team["information"][f] for f in combo)

        oracle_best = -1.0
        for a in [c for r in range(1, len(ca["accepted"]) + 1)
                  for c in combinations(ca["accepted"], r)]:
            for b in [c for r in range(1, len(cb["accepted"]) + 1)
                      for c in combinations(cb["accepted"], r)]:
                if len(set(a) | set(b)) <= budget:
                    oracle_best = max(oracle_best, min(total(ca, a), total(cb, b)))
        self.assertAlmostEqual(plan["min_information"], round(oracle_best, 12), places=12)
        self.assertEqual(
            plan["min_information"],
            min(plan["teams"][0]["total_information"], plan["teams"][1]["total_information"]),
        )

    def test_plan_deterministic_across_runs(self):
        fields, ca, cb = self._coordinator_inputs()
        first = plan_joint(ca, cb, 2)
        second = plan_joint(ca, cb, 2)
        self.assertEqual(
            [t["selected"] for t in first["teams"]],
            [t["selected"] for t in second["teams"]],
        )

    def test_no_usable_fields_suspends_team(self):
        # A fully constant, zero-information field set leaves no candidate.
        dead = [{"id": f"d{i}", "x": 1.0, "needs_recut": i % 2} for i in range(40)]
        profile = candidates_for_team(dead, ["x"])
        self.assertEqual(profile["accepted"], [])
        fields, ca, cb = self._coordinator_inputs()
        plan = plan_joint(profile, cb, 3)
        self.assertFalse(plan["feasible"])
        self.assertIn("a", plan["suspended"])

    def test_replan_excludes_rejected_and_keeps_claimed_in_budget(self):
        fields, ca, cb = self._coordinator_inputs()
        claimed_union = ["f2"]  # team b already claimed f2
        result = replan_after_rejection(
            ca, rejected_fields=["f1"], other_selected=["f2"],
            claimed_union=claimed_union, shared_budget=2,
        )
        self.assertTrue(result["feasible"])
        self.assertNotIn("f1", result["selected"])
        self.assertLessEqual(result["budget_used"], 2)
        # Rejecting every remaining option suspends the team.
        exhausted = replan_after_rejection(
            ca, rejected_fields=ca["accepted"], other_selected=[],
            claimed_union=[], shared_budget=3,
        )
        self.assertFalse(exhausted["feasible"])
        self.assertTrue(exhausted["suspended"])


class LifecycleTests(unittest.TestCase):
    def _make(self, budget=3):
        return TwoTeamCoordinator(
            sample_rows("a"), sample_rows("b"), FIELDS, shared_budget=budget,
        )

    def test_review_input_validation(self):
        coord = self._make()
        with self.assertRaises(ValueError):
            coord.review("a", ReviewVerdict.APPROVE, note="bad",
                         rejected_fields=["lead_ms"])
        with self.assertRaises(ValueError):
            coord.review("a", ReviewVerdict.REJECT, note="bad",
                         rejected_fields=["nope"])
        with self.assertRaises(ValueError):
            coord.review("a", ReviewVerdict.REJECT, note="bad",
                         rejected_fields=["glyph_density"])  # never a candidate
        with self.assertRaises(UnknownTeam):
            coord.review("c", ReviewVerdict.APPROVE, note="no such team")

    def test_whole_list_rejection_blocks_claims_until_resubmission(self):
        coord = self._make()
        coord.review("a", ReviewVerdict.REJECT, note="whole list sent back")
        self.assertEqual(coord.snapshot()["teams"]["a"]["state"],
                         TeamState.REJECTED.value)
        request = coord.claim("a", "key-a")
        self.assertFalse(request.accepted)
        self.assertTrue(request.reason.startswith("not_approved"))

    def test_happy_path_handoff_uses_actual_claims(self):
        coord = self._make(budget=4)
        for team in ("a", "b"):
            coord.review(team, ReviewVerdict.APPROVE, note="looks good")
            coord.claim(team, f"key-{team}")
        handoff = coord.handoff()
        self.assertLessEqual(handoff["budget_used"], 4)
        self.assertEqual(handoff["fields"], sorted(set(handoff["fields"])))
        # Every handoff field is traceable to an actual claimed team list.
        claimed = {f for t in handoff["teams"] for f in t["fields"]}
        self.assertEqual(set(handoff["fields"]), claimed)
        self.assertTrue(all(t["total_information"] > 0 for t in handoff["teams"]))

    def test_approved_but_unclaimed_is_not_handed_off(self):
        coord = self._make()
        coord.review("a", ReviewVerdict.APPROVE, note="ok")
        coord.claim("a", "key-a")
        coord.review("b", ReviewVerdict.APPROVE, note="ok")
        # b never claims: its fields must not appear in the manifest.
        handoff = coord.handoff()
        b_team = next(t for t in handoff["teams"] if t["team"] == "b")
        self.assertEqual(b_team["fields"], [])
        self.assertEqual(coord.snapshot()["teams"]["b"]["state"], TeamState.APPROVED.value)

    def test_idempotent_retry_does_not_double_reserve(self):
        coord = self._make()
        coord.review("a", ReviewVerdict.APPROVE, note="ok")
        first = coord.claim("a", "same-key")
        second = coord.claim("a", "same-key")
        third = coord.claim("a", "same-key")
        self.assertEqual(first.request_id, second.request_id)
        self.assertEqual(second.request_id, third.request_id)
        self.assertEqual(coord.snapshot()["budget_used"], len(first.granted))

    def test_rejection_triggers_replan_and_preserves_other_claims(self):
        coord = self._make(budget=3)
        # b reviews first and claims.
        coord.review("b", ReviewVerdict.APPROVE, note="b first")
        claim_b = coord.claim("b", "key-b")
        b_fields = set(claim_b.granted)

        # a gets one field sent back, then re-reviews and claims.
        planned_a = list(coord.snapshot()["teams"]["a"]["planned"])
        self.assertGreaterEqual(len(planned_a), 2)
        sent_back = planned_a[0]
        coord.review("a", ReviewVerdict.REJECT, note="drop one",
                     rejected_fields=[sent_back])
        snap = coord.snapshot()
        self.assertEqual(snap["teams"]["a"]["state"], TeamState.RESUBMITTING.value)
        self.assertNotIn(sent_back, snap["teams"]["a"]["planned"])
        # b's claimed list is untouched.
        self.assertEqual(set(snap["teams"]["b"]["claimed"]), b_fields)

        coord.review("a", ReviewVerdict.APPROVE, note="revised ok")
        claim_a = coord.claim("a", "key-a")
        self.assertTrue(claim_a.accepted)
        self.assertNotIn(sent_back, claim_a.granted)
        handoff = coord.handoff()
        self.assertLessEqual(handoff["budget_used"], 3)
        self.assertEqual(set(handoff["fields"]), b_fields | set(claim_a.granted))

    def test_rejecting_everything_suspends_team(self):
        coord = self._make()
        # Send back every redundancy-free candidate, not just the current list.
        candidates = list(coord.snapshot()["teams"]["a"]["candidate_order"])
        coord.review("a", ReviewVerdict.REJECT, note="all back",
                     rejected_fields=candidates)
        self.assertEqual(coord.snapshot()["teams"]["a"]["state"],
                         TeamState.SUSPENDED.value)
        request = coord.claim("a", "key-a")
        self.assertFalse(request.accepted)
        self.assertEqual(request.reason, "team_suspended")
        self.assertIn("a", coord.handoff()["suspended_teams"])

    def test_concurrent_claims_keep_budget_invariant(self):
        coord = self._make(budget=2)
        for team in ("a", "b"):
            coord.review(team, ReviewVerdict.APPROVE, note="ok")
        outcomes = []

        def worker(team, key):
            outcomes.append((team, coord.claim(team, key)))

        threads = [
            threading.Thread(target=worker, args=("a", "race-a")),
            threading.Thread(target=worker, args=("b", "race-b")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(outcomes), 2)
        self.assertLessEqual(coord.snapshot()["budget_used"], 2)
        self.assertLessEqual(coord.handoff()["budget_used"], 2)

    def test_claim_guard_blocks_list_that_no_longer_fits_budget(self):
        # After the other team claims first, a stale approved list whose new
        # fields no longer fit must be refused rather than overspending.
        fields = ["f1", "f2", "f3"]
        rows_a = signal_rows(240, "f1", strength=0.98, seed=11,
                             extra_fields=("f2", "f3"))
        rows_b = signal_rows(240, "f2", strength=0.98, seed=22,
                             extra_fields=("f1", "f3"))
        coord = TwoTeamCoordinator(rows_a, rows_b, fields, shared_budget=1)
        coord.review("a", ReviewVerdict.APPROVE, note="ok")
        grant_a = coord.claim("a", "key-a")
        self.assertTrue(grant_a.accepted)
        self.assertEqual(coord.snapshot()["budget_used"], 1)

        # Simulate b holding an approved list on a different, unclaimed field
        # (e.g. a list prepared before a's claim landed).
        record_b = coord.teams["b"]
        disjoint = next(
            f for f in record_b.candidate["accepted"] if f not in grant_a.granted
        )
        record_b.selected = [disjoint]
        record_b.state = TeamState.APPROVED
        refused = coord.claim("b", "key-b")
        self.assertFalse(refused.accepted)
        self.assertEqual(refused.reason, "budget_exceeded")
        # The refused attempt consumed nothing and is retry-safe.
        self.assertEqual(coord.snapshot()["budget_used"], 1)
        retry = coord.claim("b", "key-b")
        self.assertEqual(retry.request_id, refused.request_id)

    def test_concurrent_duplicate_retries_reserve_once(self):
        coord = self._make()
        coord.review("a", ReviewVerdict.APPROVE, note="ok")
        results = []

        def worker():
            results.append(coord.claim("a", "shared-key"))

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len({r.request_id for r in results}), 1)
        self.assertEqual(coord.snapshot()["budget_used"], len(results[0].granted))

    def test_budget_never_exceeds_shared_limit_under_mixed_traffic(self):
        coord = self._make(budget=2)
        errors = []

        def traffic(team):
            try:
                for round_no in range(5):
                    snap = coord.snapshot()["teams"][team]
                    if snap["state"] in (TeamState.PLANNING.value,
                                         TeamState.RESUBMITTING.value):
                        coord.review(team, ReviewVerdict.APPROVE, note="auto")
                    if snap["state"] == TeamState.APPROVED.value:
                        coord.claim(team, f"{team}-{round_no}")
            except Exception as exc:  # pragma: no cover - surfaced as failure
                errors.append(exc)

        threads = [threading.Thread(target=traffic, args=(t,)) for t in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(coord.snapshot()["budget_used"], 2)
        self.assertLessEqual(coord.handoff()["budget_used"], 2)


if __name__ == "__main__":
    unittest.main()
