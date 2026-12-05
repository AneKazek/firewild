"""Distance and neighborhood features from observed fire pixels."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

def fire_front(fraction, observed, area, active):
    count = fraction * area
    if not observed.any():
        return np.full((area.size, 8), np.nan, dtype=np.float32)
    at = np.zeros(active.shape, dtype=np.float32)
    coverage = np.zeros_like(at)
    at[active] = count
    coverage[active] = observed
    features = [np.log1p(count), observed / area]
    for cutoff in (0.5, 2.5):
        fire = at > cutoff
        distance = distance_transform_edt(~fire)[active] if fire.any() else np.full_like(area, np.hypot(*active.shape))
        features.append(np.log1p(distance))
    for radius in (0.75, 1.5, 3.):
        signal = gaussian_filter(at, radius, mode="constant")[active]
        support = gaussian_filter(coverage, radius, mode="constant")[active]
        density = np.divide(signal, support, out=np.full_like(signal, np.nan), where=support > 0)
        features.append(np.log1p(1000 * density))
    features.append(np.full_like(area, np.log1p(1000 * count.sum() / observed.sum())))
    return np.column_stack(features).astype(np.float32)
