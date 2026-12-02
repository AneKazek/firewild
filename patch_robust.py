"""Cloud-outage simulation and rare-event objectives for patch-level neural forecasts."""

import numpy as np
from sklearn.metrics import average_precision_score

from patch_cnn import RANGES

BAND_COUNT = len(RANGES)
BAND_INDEX = {name: i for i, name in enumerate(RANGES)}
# Remove dependent indices with their source bands, not just the raw measurement.
GROUPS = (("ndvi", "vci", "vhi"), ("lst", "tsi_heat", "vhi"),
          ("et", "pet", "evaporative_stress", "water_balance"))
MASK_PROBABILITY = (0.25, 0.20, 0.12)


def mark_missing_stats(features):
    stats = features[..., :3 * BAND_COUNT].reshape(*features.shape[:-1], 3, BAND_COUNT)
    stats[...] = np.where(features[..., 3 * BAND_COUNT:4 * BAND_COUNT][..., None, :] > 0, stats, np.nan)
    return features


def hide_groups(values, drops, coverage_zero):
    """Mask selected groups in standardized [values, known] features; preserve unrelated bands."""
    count = values.shape[-1] // 2
    hidden = np.zeros(values.shape[:-1] + (count,), dtype=bool)
    for group_id, group in enumerate(GROUPS):
        bands = np.array([BAND_INDEX[name] for name in group])
        stats = (bands + BAND_COUNT * np.arange(3)[:, None]).ravel()
        coverage = 3 * BAND_COUNT + bands
        hidden[..., stats] |= drops[..., group_id, None]
        values[..., coverage] = np.where(drops[..., group_id, None], coverage_zero[coverage], values[..., coverage])
    reconstruct = hidden & (values[..., count:] != 0)
    values[..., :count][hidden] = 0
    values[..., count:][hidden] = 0
    return reconstruct


def focal_loss(logits, target, positive_weight, torch, gamma):
    base = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    difficulty = -torch.expm1(-base)
    weight = 1 + (positive_weight - 1) * target
    return (weight * difficulty.pow(gamma) * base).mean()


def coverage_report(raw_context, labels, natural, outage):
    columns = [3 * BAND_COUNT + BAND_INDEX[name] for name in ("ndvi", "lst")]
    low = raw_context[..., columns].min(axis=-1) < 0.5
    report = {}
    for name, mask in (("low_coverage", low), ("higher_coverage", ~low), ("all", np.ones_like(low))):
        keep = mask & (labels >= 0)
        y = labels[keep]
        report[name] = {"patches": int(y.size), "positives": int(y.sum())}
        for kind, scores in (("natural_ap", natural), ("outage_ap", outage)):
            report[name][kind] = float(average_precision_score(y, scores[keep])) if y.any() else None
    return report
