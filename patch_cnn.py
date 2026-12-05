"""Shared 32×32 patch data, scoring, and map exports."""

import matplotlib
import numpy as np
import rasterio
from rasterio.transform import Affine
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from wildfire import PROCESSED, REFERENCE_END, fit_reference, make_features, period_index

PATCH = 32
# Fixed physical ranges avoid fitting transforms on validation/test. Code 0 is reserved for NoData.
RANGES = dict(ndvi=(-0.2, 1), lst=(0, 55), et=(0, 150), pet=(0, 150), chirps=(0, 500),
              soil_moisture=(0, 0.65), peatland=(0, 1), burned_area=(0, 0.3), vci=(0, 100),
              tsi_heat=(0, 100), vhi=(0, 100), evaporative_stress=(0, 1), water_balance=(-150, 500),
              rain_32d=(0, 1000), soil_change=(-0.25, 0.25), history_fire=(0, 0.05),
              previous_fire=(0, 1), recent_fire=(0, 1), season_sin=(-1, 1), season_cos=(-1, 1))
CHANNELS = (*RANGES, "region", "land_cover")


def tiles(raster, fill=0):
    h, w = raster.shape
    a = np.pad(raster, ((0, -h % PATCH), (0, -w % PATCH)), constant_values=fill)
    return a.reshape(a.shape[0] // PATCH, PATCH, a.shape[1] // PATCH, PATCH).transpose(0, 2, 1, 3)


def patch_labels(labels, inside):
    positive = ((labels == 1) & inside).any(axis=(-2, -1))
    observed = ((labels != 255) & inside).sum(axis=(-2, -1))
    area = inside.sum(axis=(-2, -1))
    # One detection proves a positive; require >=80% known study-area pixels to call a negative.
    return np.where(positive, 1, np.where((area > 0) & (5 * observed >= 4 * area), 0, -1)).astype(np.int8)


def encode(values, low, high):
    result = np.zeros(values.shape, dtype=np.uint8)
    known = np.isfinite(values)
    scaled = np.clip((values[known] - low) / (high - low), 0, 1)
    result[known] = 1 + np.rint(scaled * 254).astype(np.uint8)
    return result


def prepare(raw, rows, grid, region, inside, active, *, start=REFERENCE_END):
    path = PROCESSED / "reference.npz"
    if start == REFERENCE_END and path.is_file():
        with np.load(path) as saved:
            reference = dict(saved)
    else:
        reference = fit_reference(raw, grid, rows[rows.target_end <= start], region)
    previous = period_index(rows)
    tile_area = inside.sum(axis=(-2, -1))
    region_channel = inside * np.uint8(255)
    eligible = rows.loc[rows.input_start >= start]
    datasets = {}
    for split, group in eligible.groupby("split", sort=False):
        x = np.empty((len(group), active.sum(), len(CHANNELS), PATCH, PATCH), dtype=np.uint8)
        y = np.empty(x.shape[:2], dtype=np.int8)
        recent = np.empty(x.shape[:2], dtype=np.float32)
        scratch = np.zeros(grid.shape, dtype=np.uint8)
        for i, row in enumerate(group.itertuples(index=False)):
            data = make_features(raw, grid, row, previous, region, reference)
            if row.input_start < REFERENCE_END:
                # Historical MOD16A2GF may use retrospective gap-filling.
                for name in ("et", "pet", "evaporative_stress", "water_balance"):
                    data[name].fill(np.nan)
            for c, (name, (low, high)) in enumerate(RANGES.items()):
                scratch[region] = encode(data[name], low, high)
                x[i, :, c] = tiles(scratch)[active]
            x[i, :, -2] = region_channel
            land = data["land_cover"]
            scratch[region] = np.where((land >= 1) & (land <= 17), land, 0).astype(np.uint8)
            x[i, :, -1] = tiles(scratch)[active]
            labels = grid.read(raw / row.mask, 1, labels=True)
            y[i] = patch_labels(tiles(labels, fill=255)[active], inside)
            prior = np.zeros(grid.shape, dtype=np.float32)
            prior[region] = np.nan_to_num(data["previous_fire"])
            recent[i] = tiles(prior)[active].sum(axis=(-2, -1)) / tile_area
        datasets[split] = (group, x, y, recent)
        print(f"{split}: {len(group)} windows, {(y == 1).sum()} positive, {(y == 0).sum()} negative, "
              f"{(y < 0).sum()} ignored patches", flush=True)
    return datasets


def metrics(y, scores, baseline, threshold):
    valid = y >= 0
    y, scores, baseline = y[valid], scores[valid], baseline[valid]
    predicted = scores >= threshold
    tp, fp, fn = (int((predicted & (y == 1)).sum()), int((predicted & (y == 0)).sum()),
                  int((~predicted & (y == 1)).sum()))
    return dict(patches=int(y.size), positives=int(y.sum()), prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y, scores)),
                previous_fire_ap=float(average_precision_score(y, baseline)),
                roc_auc=float(roc_auc_score(y, scores)), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                tp=tp, fp=fp, fn=fn, tn=int(y.size) - tp - fp - fn)


def export_maps(reports, grid, active, group, truth, risks, threshold, sample, *, name="patch_cnn"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    folder = reports / name
    folder.mkdir(parents=True, exist_ok=True)
    transform = grid.transform * Affine.scale(PATCH)
    for i, row in enumerate(group.itertuples(index=False)):
        date = row.input_end.strftime("%Y%m%d")
        scores = np.full(active.shape, -9999, dtype=np.float32)
        scores[active] = risks[i]
        tags = dict(input_start=str(row.input_start.date()), input_end=str(row.input_end.date()),
                    target_start_inclusive=str(row.target_start.date()), target_end_exclusive=str(row.target_end.date()),
                    patch_source_pixels=str(PATCH), threshold=str(threshold))
        with rasterio.open(folder / f"risk_{date}.tif", "w", driver="GTiff", height=active.shape[0],
                           width=active.shape[1], count=1, crs=grid.crs, transform=transform,
                           dtype="float32", nodata=-9999) as dst:
            dst.write(scores, 1)
            dst.set_band_description(1, "patch_risk_score")
            dst.update_tags(**tags)
        if row.date != sample and i != len(group) - 1:
            continue
        actual = np.full(active.shape, -1, dtype=np.int8)
        actual[active] = truth[i]
        prediction = scores >= threshold
        classes = np.where(actual < 0, -1, actual * 2 + prediction)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
        axes[0].imshow(np.ma.masked_less(actual, 0), vmin=0, vmax=1, cmap=ListedColormap(["#3c885d", "#ca2725"]))
        image = axes[1].imshow(np.ma.masked_less(scores, 0), vmin=0, vmax=1, cmap="RdYlGn_r")
        colors = ["#3c885d", "#f68d46", "#458ad4", "#ca2725"]
        axes[2].imshow(np.ma.masked_less(classes, 0), cmap=ListedColormap(colors),
                       norm=BoundaryNorm(np.arange(5) - 0.5, 4))
        for ax, title in zip(axes, ("Ground truth", "Patch risk score", "Prediction vs ground truth"), strict=True):
            ax.set_title(title)
            ax.set_facecolor("#e4edf0")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].legend(handles=[Patch(color=colors[0], label="No fire"), Patch(color=colors[3], label="Fire")],
                       loc="lower left", fontsize=8)
        axes[2].legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, ("TN", "FP", "FN", "TP"), strict=True)],
                       loc="lower left", fontsize=8, ncols=2)
        fig.colorbar(image, ax=axes[1], orientation="horizontal", shrink=0.8)
        fig.suptitle(f"Kalimantan · 32×32 patches · input start {row.input_start:%Y-%m-%d}\n"
                     f"Target [{row.target_start:%Y-%m-%d}, {row.target_end:%Y-%m-%d}) · threshold {threshold:.3f}")
        fig.savefig(folder / f"map_{date}.png", dpi=150)
        plt.close(fig)
    return folder


def f1_threshold(y, scores):
    known = y >= 0
    p, r, thresholds = precision_recall_curve(y[known], scores[known])
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]).clip(min=1e-8)
    return float(thresholds[f1.argmax()])
