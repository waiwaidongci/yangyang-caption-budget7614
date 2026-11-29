"""Pure-stdlib mutual information and correlation helpers.

No third-party dependency is required: continuous render-detection fields are
discretised with quantile bins, then discrete mutual information is computed
exactly from joint frequencies (with a Laplace-free plug-in estimate, matching
the convention used by sklearn's ``mutual_info_classif`` after discretisation).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

Bin = int
Label = int


def quantile_bins(values: Sequence[float], bin_count: int = 10) -> list[Bin]:
    """Map continuous values onto at most ``bin_count`` equal-frequency bins.

    Ties always land in the same bin, so the number of occupied bins may be
    smaller than requested. Deterministic: rank-splitting uses stable sorting.
    """
    if bin_count < 2:
        raise ValueError("bin_count must be at least two")
    ordered = sorted(values)
    n = len(ordered)
    if n < 2:
        raise ValueError("at least two observations are required")
    # Cut positions on the sorted order; adjacent equal cut values would
    # produce empty bins, so the effective cuts are de-duplicated afterwards.
    cuts = [ordered[min(n - 1, math.ceil(n * k / bin_count) - 1)] for k in range(1, bin_count)]
    cuts = sorted(set(cuts))

    def bin_of(value: float) -> Bin:
        index = 0
        while index < len(cuts) and value > cuts[index]:
            index += 1
        return index

    return [bin_of(value) for value in values]


def discrete_mutual_information(xs: Sequence, ys: Sequence[Label]) -> float:
    """Plug-in mutual information I(X; Y) in nats for two discrete columns."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("paired, non-empty sequences required")
    n = len(xs)
    joint: Counter[tuple] = Counter(zip(xs, ys))
    margin_x: Counter = Counter(xs)
    margin_y: Counter = Counter(ys)
    total = 0.0
    for (x_val, y_val), count in joint.items():
        p_xy = count / n
        p_x = margin_x[x_val] / n
        p_y = margin_y[y_val] / n
        total += p_xy * math.log(p_xy / (p_x * p_y))
    # Guard against tiny negative rounding noise.
    return max(total, 0.0)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson product-moment correlation; zero for degenerate columns."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("paired sequences of length >= 2 required")
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return 0.0
    return cov / denom


def label_check(rows: Sequence[dict], label_field: str, min_per_class: int = 5) -> list[Label]:
    labels = [int(row[label_field]) for row in rows]
    counts = Counter(labels)
    for label in (0, 1):
        if counts.get(label, 0) < min_per_class:
            raise ValueError(f"{label_field} must include at least {min_per_class} observations per label")
    return labels


def field_profile(
    rows: Sequence[dict],
    fields: Sequence[str],
    label_field: str = "needs_recut",
    *,
    bin_count: int = 10,
    redundancy_cutoff: float = 0.86,
) -> dict:
    """Compute per-field MI against the recut label and the redundancy graph.

    Returns a mapping with::

        information: {field: MI in nats}
        redundant:  {field: [prior fields whose |corr| >= cutoff, MI order]}
        order:      fields sorted by (-MI, field name)
    """
    labels = label_check(rows, label_field)
    information: dict[str, float] = {}
    binned: dict[str, list[Bin]] = {}
    for field in fields:
        values = [float(row[field]) for row in rows]
        bins = quantile_bins(values, bin_count)
        binned[field] = bins
        information[field] = discrete_mutual_information(bins, labels)

    order = sorted(fields, key=lambda f: (-information[f], f))
    redundant: dict[str, list[str]] = {field: [] for field in fields}
    for position, field in enumerate(order):
        values_f = [float(row[field]) for row in rows]
        for prior in order[:position]:
            values_p = [float(row[prior]) for row in rows]
            if abs(pearson(values_f, values_p)) >= redundancy_cutoff:
                redundant[field].append(prior)
    return {
        "information": information,
        "redundant": redundant,
        "order": order,
        "cutoff": redundancy_cutoff,
    }
