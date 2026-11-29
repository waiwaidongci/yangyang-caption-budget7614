"""Generate the deterministic synthetic observation batch."""
import numpy as np


def observation(i, rng):
    overlap = rng.beta(1.1, 3)
    speech = rng.uniform(2, 13)
    lead = rng.uniform(-510, 400)
    density = speech * 1.65 + rng.uniform(-0.4, 0.7)
    recut = overlap > 0.34 or (speech > 10.7 and lead > 80) or lead < -405
    return {"lead_ms": lead, "overlap_ratio": overlap, "speech_rate": speech, "glyph_density": density,
            "gap_ms": rng.uniform(60, 1500), "needs_recut": int(recut)}


def sample_rows():
    rng = np.random.default_rng(553)
    rows = []
    for i in range(180):
        measurements = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value for key, value in measurements.items()}
        rows.append({"id": f"caption-{i + 1:03d}", **values})
    return rows
