"""Deterministic synthetic 退修 samples for the two subtitle teams.

Pure standard library so the demo and the test suite run without numpy.
The two teams use different label-generating rules, which gives them different
MI rankings; ``glyph_density`` is a deliberately redundant twin of
``speech_rate`` to exercise the within-team correlation cutoff.
"""
from __future__ import annotations

import random

FIELDS = ["lead_ms", "overlap_ratio", "speech_rate", "glyph_density", "gap_ms"]
LABEL = "needs_recut"


def _team_a_row(rng: random.Random) -> dict:
    overlap = rng.betavariate(1.1, 3.0)
    speech = rng.uniform(2.0, 13.0)
    lead = rng.uniform(-510.0, 400.0)
    density = speech * 1.65 + rng.uniform(-0.4, 0.7)
    gap = rng.uniform(60.0, 1500.0)
    recut = overlap > 0.34 or (speech > 10.7 and lead > 80.0) or lead < -405.0
    return {
        "lead_ms": lead, "overlap_ratio": overlap, "speech_rate": speech,
        "glyph_density": density, "gap_ms": gap, LABEL: int(recut),
    }


def _team_b_row(rng: random.Random) -> dict:
    # Different editorial rules: timing gaps and lead dominate this team's
    # recut decisions, while overlap is mostly noise.
    lead = rng.uniform(-900.0, 900.0)
    gap = rng.uniform(40.0, 2400.0)
    speech = rng.uniform(1.0, 20.0)
    density = speech * 1.65 + rng.uniform(-0.4, 0.7)
    overlap = rng.betavariate(1.4, 2.6)
    recut = gap > 1850.0 or lead < -620.0 or (speech > 16.0 and gap > 1200.0)
    return {
        "lead_ms": lead, "overlap_ratio": overlap, "speech_rate": speech,
        "glyph_density": density, "gap_ms": gap, LABEL: int(recut),
    }


def sample_rows(team: str, n: int = 180) -> list[dict]:
    if team not in ("a", "b"):
        raise ValueError("team must be 'a' or 'b'")
    rng = random.Random(553 if team == "a" else 811)
    factory = _team_a_row if team == "a" else _team_b_row
    rows = []
    for i in range(n):
        row = factory(rng)
        rows.append({"id": f"{team}-caption-{i + 1:03d}", **row})
    return rows
