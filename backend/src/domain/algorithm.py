"""Select information-bearing subtitle fields under a redundancy and size budget."""
import numpy as np
from sklearn.feature_selection import mutual_info_classif

from src.domain.numeric import binary_labels, matrix, number


FEATURES = ["lead_ms", "overlap_ratio", "speech_rate", "glyph_density", "gap_ms"]


def evaluate(rows, params):
    features = matrix(rows, FEATURES)
    labels = binary_labels(rows, "needs_recut")
    information = mutual_info_classif(features, labels, random_state=41)
    centered = features - features.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    correlation = (centered / np.maximum(norm, 1e-12)).T @ (centered / np.maximum(norm, 1e-12))
    order = sorted(range(len(FEATURES)), key=lambda i: (-information[i], FEATURES[i]))
    selected = []
    records = []
    for rank, index in enumerate(order, 1):
        duplicate = next((FEATURES[prior] for prior in selected if abs(correlation[prior, index]) >= 0.86), "")
        keep = not duplicate and information[index] > 0 and len(selected) < params.feature_budget
        if keep:
            selected.append(index)
        records.append({
            "id": FEATURES[index], "information_rank": rank, "mutual_information": number(information[index]),
            "selected": bool(keep), "overlaps_with": duplicate, "review": not keep,
        })
    return {
        "metrics": {"top_information": number(max(information)), "selected_count": len(selected)},
        "diagnostics": {"selected": [FEATURES[index] for index in selected], "redundancy_cutoff": 0.86},
        "records": records,
    }
