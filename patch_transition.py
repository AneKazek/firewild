"""Antecedent MODIS detection features shared by the temporal encoder."""

import numpy as np
from scipy.ndimage import gaussian_filter
from patch_front import fire_front


def exposure_features(previous, inside, active):
    """Return antecedent fire density and support; unknown pixels are not quiet pixels."""
    observed = (previous != 0).sum(axis=(-2, -1))
    count = (previous == 255).sum(axis=(-2, -1))
    area = inside.sum(axis=(-2, -1)).astype(np.float32)
    rr, cc = np.nonzero(active)
    fires = np.zeros(active.shape, dtype=np.float32)
    support = np.zeros_like(fires)
    fires[rr, cc] = count
    support[rr, cc] = observed
    patch_fraction = np.divide(count, observed, out=np.full(area.shape, np.nan, dtype=np.float32), where=observed > 0)
    features = [np.log1p(1000 * patch_fraction), *fire_front(count / area, observed, area, active).T]
    for radius in (1.5, 4., 8.):
        subtotal = gaussian_filter(fires, radius, mode="constant")[active]
        denominator = gaussian_filter(support, radius, mode="constant")[active]
        density = np.divide(subtotal, denominator, out=np.full_like(subtotal, np.nan), where=denominator > 0)
        features.append(np.log1p(1000 * density))
    return np.column_stack(features).astype(np.float32), float((count > 0).mean()) if observed.any() else np.nan
