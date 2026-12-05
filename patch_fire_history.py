"""Use every historical fire season with cutoff-safe patch climate and detection history."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from patch_cnn import patch_labels, tiles
from patch_transition import exposure_features
from wildfire import HORIZON, RAW, REFERENCE_END, inputs, slot
BANDS = ("ndvi", "lst", "et", "pet", "chirps", "soil_moisture", "peatland", "burned_area", "esi")
WEATHER = (0, 1, 4, 5)


def raster_summary(raster, inside, active):
    v = tiles(raster, np.nan)[active]
    known = inside & np.isfinite(v)
    n = known.sum(axis=(-2, -1))
    total = np.where(known, v, 0).sum(axis=(-2, -1))
    mean = np.divide(total, n, out=np.full(total.shape, np.nan, dtype=np.float32), where=n > 0)
    centered = np.where(known, v - mean[:, None, None], 0)
    variance = np.divide((centered ** 2).sum(axis=(-2, -1)), n, out=np.zeros_like(mean), where=n > 0)
    return np.column_stack((mean, np.sqrt(variance), n / inside.sum(axis=(-2, -1)))).astype(np.float32)


def histories(means, targets, ends, starts, slots, active):
    """Summarize only observed input periods and targets fully elapsed by the cutoff."""
    values = []
    last = {start: i for i, start in enumerate(starts)}
    empty = np.full_like(means[0], np.nan)
    dense = np.zeros(active.shape, dtype=np.float32)
    for i, start in enumerate(starts):
        season_distance = np.abs(slots - slots[i])
        history = (starts < start) & (np.minimum(season_distance, 23 - season_distance) <= 1)
        sample = means[history]
        known = np.isfinite(sample)
        n = known.sum(axis=0)
        climate = np.divide(np.nansum(sample, axis=0), n, out=np.full_like(empty, np.nan), where=n >= 4)
        sd = np.sqrt(np.divide(np.nansum((sample - climate) ** 2, axis=0), n, out=np.full_like(empty, np.nan), where=n >= 4))
        z = (means[i] - climate) / np.maximum(sd, np.array([0.03, 1, 15, 0.02], dtype=np.float32))
        lag = np.stack([means[last[start - HORIZON.to_timedelta64() * j]] if start - HORIZON.to_timedelta64() * j in last
                        else empty for j in range(6)])
        fire_features = []
        for selection in (ends <= start, (ends <= start) & (np.minimum(season_distance, 23 - season_distance) <= 1),
                          (ends <= start) & (ends > start - np.timedelta64(365, 'D'))):
            t = targets[selection]
            hit, coverage = (t == 1).sum(axis=0), (t >= 0).sum(axis=0)
            rate = np.divide(hit, coverage, out=np.full(hit.shape, np.nan, dtype=np.float32), where=coverage > 0)
            dense[active] = hit
            neighbor = gaussian_filter(dense, 1, mode="constant")[active]
            dense[active] = coverage
            support = gaussian_filter(dense, 1, mode="constant")[active]
            near = np.divide(neighbor, support, out=np.full_like(rate, np.nan), where=support > 0)
            fire_features.extend((rate, near))
        values.append(np.column_stack((z, means[i] - lag[1], lag[:3, :, 2].sum(axis=0),
                                       lag[:, :, 2].sum(axis=0), lag[:3, :, 3].mean(axis=0), *fire_features)))
    return np.stack(values)


def subpatch_features(bands, previous, inside, active):
    half = inside.shape[-1] // 2

    def quadrant(values):
        return values.reshape(len(inside), 2, half, 2, half)

    parts = []
    for name in ("ndvi", "lst", "soil_moisture", "peatland", "burned_area"):
        values = tiles(bands[name], np.nan)[active]
        known = inside & np.isfinite(values)
        n = quadrant(known).sum(axis=(2, 4))
        total = quadrant(np.where(known, values, 0)).sum(axis=(2, 4))
        mean = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
        parts.append(mean.reshape(len(inside), 4))
    count = quadrant(previous == 255).sum(axis=(2, 4))
    support = quadrant(previous != 0).sum(axis=(2, 4))
    density = np.divide(1000 * count, support, out=np.full(count.shape, np.nan, np.float32), where=support > 0)
    parts.append(np.log1p(density).reshape(len(inside), 4))
    return np.column_stack(parts)


def extract(rows, grid, active, inside, *, analog=False, subpatch=False, burden=False, patterns=False, quadrant=False,
            drought=False, spread=False, proximity=False, raw_path=RAW):
    area = inside.sum(axis=(-2, -1))
    rr, cc = np.nonzero(active)
    target, features, means, recent = [], [], [], []
    states = []
    intensities = []
    exposures = {}
    cached_masks = {}
    observed_inputs = {}
    missing = None
    subpatch_start = None
    for row in rows.itertuples(index=False):
        bands = inputs(raw_path, grid, row)
        et, pet = bands["et"], bands["pet"]
        bands["esi"] = 1 - np.clip(np.divide(et, pet, out=np.full_like(et, np.nan), where=pet > 0), 0, 1)
        if row.input_start < REFERENCE_END:
            for name in ("et", "pet", "esi"):
                bands[name] = np.full_like(et, np.nan)
        summaries = np.stack([raster_summary(bands[name], inside, active) for name in BANDS], axis=1)
        means.append(summaries[:, WEATHER, 0])
        land = tiles(bands["land_cover"], np.nan)[active]
        composition = np.stack([((land == i) & inside).sum(axis=(-2, -1)) / area for i in range(1, 18)], axis=1)
        before = cached_masks.pop((row.input_start, row.input_end), None)
        if before is None:
            before = np.zeros(inside.shape, dtype=np.uint8)
        exposure, severity = exposure_features(before, inside, active)
        if analog:
            ndvi, heat, rain, moisture = means[-1].T
            states.append(np.column_stack((ndvi / 0.1, heat / 3, np.log1p(rain) / 0.8, moisture / 0.05,
                                           exposure[:, 0], np.full_like(ndvi, 6 * severity))))
        if missing is None:
            missing = np.full_like(exposure, np.nan)
        exposures[row.input_start] = exposure
        lags = [exposures.get(row.input_start - j * HORIZON, missing) for j in range(4)]
        recent.append((before == 255).sum(axis=(-2, -1)) / area)
        time = 2 * np.pi * row.input_end.day_of_year / 365.25
        constant = np.broadcast_to([np.sin(time), np.cos(time), severity], (len(area), 3))
        features.append(np.column_stack((summaries.reshape(len(area), -1), composition, rr, cc, area, constant, *lags)))
        if subpatch:
            subpatch_start = features[-1].shape[-1]
            features[-1] = np.column_stack((features[-1], subpatch_features(bands, before, inside, active)))
        if proximity:
            features[-1] = np.column_stack((features[-1], hotspot_proximity(before, inside, active)))
        if spread:
            older = [observed_inputs.get(row.input_start - k * HORIZON) for k in (1, 2)]
            transitions = [observed_transitions(before, earlier, active) for earlier in older]
            features[-1] = np.column_stack((features[-1], *transitions))
            observed_inputs[row.input_start] = before
            observed_inputs = {d: mask for d, mask in observed_inputs.items() if d >= row.input_start - 2 * HORIZON}
        actual = tiles(grid.read(raw_path / row.mask, 1, labels=True), fill=255)[active]
        cached_masks = {period: a for period, a in cached_masks.items() if period[0] > row.input_start}
        cached_masks[row.target_start, row.target_end] = np.where(inside & (actual != 255), 1 + 254 * actual, 0).astype(np.uint8)
        target.append(patch_labels(actual, inside))
        if quadrant:
            intensities.append(np.stack([
                patch_labels(actual[:, r:r + 16, c:c + 16], inside[:, r:r + 16, c:c + 16])
                for r in (0, 16) for c in (0, 16)
            ], axis=-1).astype(np.float32))
        if burden:
            count = ((actual == 1) & inside).sum(axis=(-2, -1))
            observed = ((actual != 255) & inside).sum(axis=(-2, -1))
            density = np.divide(1000 * count, observed, out=np.full(len(area), np.nan, np.float32),
                                where=5 * observed >= 4 * area)
            dense = np.zeros(active.shape, dtype=np.float32)
            dense[active] = np.nan_to_num(density)
            signal = gaussian_filter(dense, 1, mode="constant")[active]
            dense[active] = np.isfinite(density)
            support = gaussian_filter(dense, 1, mode="constant")[active]
            near = np.divide(signal, support, out=np.full_like(signal, np.nan), where=support >= 0.2)
            intensities.append(np.log1p(np.column_stack((density, near))))
    target = np.stack(target)
    ends = rows.target_end.to_numpy()
    starts = rows.input_start.to_numpy()
    slots = np.array([slot(s) for s in rows.input_start])
    context = histories(np.stack(means), target, ends, starts, slots, active)
    parts = [np.stack(features), context]
    if analog:
        parts.append(analog_risk(np.stack(states), target, starts, ends, slots))
    if patterns:
        parts.append(pattern_risk(np.stack(means), np.asarray(recent), target, starts, ends, slots))
    if drought:
        parts.append(drought_memory(context[..., :4], starts))
    return (np.concatenate(parts, axis=-1).astype(np.float32), target, np.asarray(recent),
            np.stack(intensities) if intensities else None, subpatch_start)


def hotspot_proximity(before, inside, active):
    """Distance to a detected fire at source-pixel resolution, not patch-centroid distance."""
    hits = before == 255
    if not (before != 0).any():
        return np.full((len(before), 4), np.nan, dtype=np.float32)
    if not hits.any():
        return np.zeros((len(before), 4), dtype=np.float32)
    size = before.shape[-1]
    canvas = np.zeros((*active.shape, size, size), dtype=bool)
    canvas[active] = hits
    canvas = canvas.transpose(0, 2, 1, 3).reshape(active.shape[0] * size, active.shape[1] * size)
    distances = tiles(distance_transform_edt(~canvas).astype(np.float32))[active]
    area = inside.sum(axis=(-2, -1))
    return np.column_stack([((distances <= r) & inside).sum(axis=(-2, -1)) / area
                            for r in (4, 16, 32, 64)]).astype(np.float32)


def observed_transitions(current, earlier, active):
    """Compare the same pixels in two completed masks, excluding unknown pairs."""
    if earlier is None:
        return np.full((len(current), 6), np.nan, dtype=np.float32)
    known = (current != 0) & (earlier != 0)
    support = known.sum(axis=(-2, -1)).astype(np.float32)
    now, old = current == 255, earlier == 255
    grid = np.zeros(active.shape, dtype=np.float32)
    grid[active] = support
    near_support = gaussian_filter(grid, 1, mode="constant")[active]
    result = []
    for change in (now & ~old, now & old, old & ~now):
        count = (known & change).sum(axis=(-2, -1))
        grid[active] = count
        near_count = gaussian_filter(grid, 1, mode="constant")[active]
        for hits, total in ((count, support), (near_count, near_support)):
            density = np.divide(1000 * hits, total, out=np.full_like(support, np.nan), where=total > 0)
            result.append(np.log1p(density))
    return np.column_stack(result)


def drought_memory(anomalies, starts):
    """Positive anomalies of persistent drying, with contiguous 16-day support."""
    dry = (anomalies * np.array([-1, 1, -1, -1], dtype=np.float32)).clip(0, 5)
    empty = np.full_like(dry[0], np.nan)
    history = dict(zip(starts, dry, strict=True))
    result = []
    for date in starts:
        window = np.stack([history.get(date - j * HORIZON.to_timedelta64(), empty) for j in range(6)])
        stats = []
        for length in (3, 6):
            n = np.isfinite(window[:length]).sum(axis=0)
            total = np.nansum(window[:length], axis=0)
            stats.append(np.divide(total, n, out=np.full_like(total, np.nan), where=3 * n >= 2 * length))
        result.append(np.concatenate(stats, axis=-1))
    return np.stack(result)


def analog_risk(state, y, starts, ends, slots):
    """Estimate observed fire frequencies in past hydroclimate analogs of each patch."""
    output = []
    weights = np.array([1., 0.75, 1., 1., 0.7, 0.5], dtype=np.float32)
    for i, d in enumerate(starts):
        distance = np.abs(slots - slots[i])
        candidates = (ends <= d - np.timedelta64(48, "D")) & (np.minimum(distance, 23 - distance) <= 3)
        sample = state[candidates]
        label = y[candidates]
        present = np.isfinite(sample) & np.isfinite(state[i])
        error = np.where(present, (sample - state[i]) ** 2, 0)
        available = (present * weights).sum(axis=-1)
        distance = np.divide((error * weights).sum(axis=-1), available,
                             out=np.full(label.shape, np.inf, dtype=np.float32), where=available >= 2.5)
        distance[label < 0] = np.inf
        rates = []
        for precision in (0.5, 2., 8.):
            similarity = np.exp(-precision * distance)
            support = similarity.sum(axis=0)
            positive = (similarity * (label == 1)).sum(axis=0)
            rates.append(np.divide(positive, support, out=np.full_like(support, np.nan), where=support > 0.05))
        rates.append(distance.min(axis=0, initial=np.inf))
        output.append(np.column_stack(rates))
    result = np.stack(output)
    result[~np.isfinite(result)] = np.nan
    return result


def pattern_risk(weather, recent, y, starts, ends, slots):
    """Retrieve completed seasons with similar island-wide fire and drought footprints."""
    fire = np.sqrt(recent).astype(np.float32)
    norm = np.linalg.norm(fire, axis=1, keepdims=True)
    fire = np.divide(fire, norm, out=np.zeros_like(fire), where=norm > 0)
    intensity = np.log1p(20 * (recent > 0).mean(axis=1))
    drought = np.stack((np.log1p(weather[..., 2]) / 0.8, weather[..., 3] / 0.05), axis=-1)
    output = []
    for i, d in enumerate(starts):
        gap = np.abs(slots - slots[i])
        candidates = (ends <= d - np.timedelta64(48, "D")) & (np.minimum(gap, 23 - gap) <= 3)
        climate = drought[candidates] - drought[i]
        observed = np.isfinite(climate)
        distance = np.nan_to_num(climate ** 2).sum(axis=(1, 2)) / observed.sum(axis=(1, 2)).clip(min=1)
        distance += 2 * (1 - fire[candidates] @ fire[i]) + np.abs(intensity[candidates] - intensity[i])
        labels = y[candidates]
        rates = []
        for sharpness in (0.5, 2., 5.):
            weights = np.exp(-sharpness * distance)[:, None]
            support = (weights * (labels >= 0)).sum(axis=0)
            hit = (weights * (labels == 1)).sum(axis=0)
            rates.append(np.divide(hit, support, out=np.full_like(hit, np.nan), where=support > 0.002))
        output.append(np.column_stack(rates))
    return np.stack(output)


def calibration_covariates(prior, ends, raw=None):
    activity = np.log1p(20 * (prior > 0).mean(axis=1))
    if raw is None:
        return activity[:, None]
    rain = raw[..., 3 * BANDS.index("chirps")]
    rainfall = np.nanmedian(rain, axis=1)
    dryness = np.log1p(80 / np.maximum(rainfall, 5))
    lag = np.zeros_like(activity)
    contiguous = ends[1:] - ends[:-1] == HORIZON.to_timedelta64()
    lag[1:] = np.where(contiguous, np.diff(activity), 0)
    return np.column_stack((activity, lag, np.nan_to_num(dryness)))

