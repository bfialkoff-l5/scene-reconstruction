"""Opt-in review flag for disconnected mesh sheets above surveyed-area terrain.

Call after comparing each upper probe with the dominant mesh immediately below
it. Camera depth agreement counts are grouped by acquisition flight. A flag
identifies a candidate for reversible overlay separation; it does not remove
geometry. Thresholds are exploratory and need cross-site validation.
"""
import numpy as np


def assess_component(*, detached, height_above_terrain, paired_gaps,
                     valid_views, agreeing_views, median_convergence_deg,
                     terrain_offsets=(-15, -10, 0, 10, 15)):
    """Assess one component. Height/gap units are metres and angles are degrees.

    Heights include all probes. Gaps and counts include only matched lower
    surfaces. Counts have axes (paired probe, flight, upper/lower).
    """
    heights = np.asarray(height_above_terrain, dtype=float)
    gaps = np.asarray(paired_gaps, dtype=float)
    counts = np.asarray(valid_views)
    agrees = np.asarray(agreeing_views)
    if heights.ndim != 1 or gaps.ndim != 1 or len(gaps) > len(heights):
        raise ValueError("Expected one terrain height per probe and one gap per pair")
    if counts.ndim != 3 or counts.shape != agrees.shape or counts.shape[::2] != (len(gaps), 2):
        raise ValueError("Expected per-flight upper/lower counts for each paired probe")
    if not np.all(np.isfinite(heights)) or not np.all(np.isfinite(gaps)):
        raise ValueError("Nonfinite heights or surface gaps")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (counts, agrees)):
        raise ValueError("View counts must be integers")
    if np.any(agrees < 0) or np.any(agrees > counts):
        raise ValueError("Inconsistent view agreement counts")

    samples = len(heights)
    paired = len(gaps)
    support = ((counts >= 3) & (agrees >= 0.6 * counts)).sum(axis=1)
    upper = int((support[:, 0] >= 2).sum())
    lower = int((support[:, 1] >= 2).sum())
    high = float(np.percentile(heights, 10)) if samples else None
    weak_sheet = (detached and samples >= 32 and paired >= 0.9 * samples
                  and lower >= max(5, 0.1 * samples) and upper == 0
                  and median_convergence_deg is not None and 0 <= median_convergence_deg < 8
                  and np.percentile(gaps, 10) > 30)
    flags = {str(offset): bool(weak_sheet and high - offset > 30) for offset in terrain_offsets}
    return dict(samples=samples, paired=paired, lower_two_flights=lower,
                upper_two_flights=upper, median_max_convergence_deg=median_convergence_deg,
                p10_height_above_dtm=high, review_at_offsets=flags, automatic_suppression=False)


def needs_review(assessment, offsets=(-10, 0, 10)):
    """Require the flag to survive all requested terrain-height perturbations."""
    if not offsets:
        raise ValueError("Specify at least one terrain offset")
    return all(assessment['review_at_offsets'][str(offset)] for offset in offsets)
