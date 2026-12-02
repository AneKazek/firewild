"""Train one 32×32 U-Net and map 16-day wildfire scores at native raster resolution."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from sklearn.metrics import average_precision_score

from patch_cnn import CHANNELS, PATCH, RANGES, encode, model_input
from wildfire import (PROCESSED, RAW, REFERENCE_END, REPORTS, Grid, fit_reference, load_manifest,
                      make_features, period_index)

NAME = "patch_segmentation"
HALO = 4
CORE = PATCH - 2 * HALO
BINS = 2048


def windows(raster, fill=0):
    h, w = raster.shape
    padded = np.pad(raster, ((HALO, HALO + (-h % CORE)), (HALO, HALO + (-w % CORE))), constant_values=fill)
    return sliding_window_view(padded, (PATCH, PATCH))[::CORE, ::CORE]


def stitch(cores, active, shape):
    h, w = active.shape
    dense = np.zeros((h, w, CORE, CORE), dtype=cores.dtype)
    dense[active] = cores
    return dense.transpose(0, 2, 1, 3).reshape(h * CORE, w * CORE)[:shape[0], :shape[1]]


def target_windows(labels, region):
    return windows(np.where(region, labels, 255), 255)[..., HALO:-HALO, HALO:-HALO]


def sample_tiles(targets, rng):
    positive = (targets == 1).any(axis=(-2, -1))
    negative = np.argwhere(~positive & (targets == 0).any(axis=(-2, -1)))
    keep = positive.copy()
    if len(negative):
        selected = rng.choice(len(negative), min(len(negative), max(32, 3 * positive.sum())), replace=False)
        rr, cc = negative[selected].T
        keep[rr, cc] = True
    return keep


def feature_tiles(raw, grid, row, previous, region, reference, active, region_tiles):
    data = make_features(raw, grid, row, previous, region, reference)
    out = np.empty((active.sum(), len(CHANNELS), PATCH, PATCH), dtype=np.uint8)
    raster = np.zeros(grid.shape, dtype=np.uint8)
    for i, (name, (low, high)) in enumerate(RANGES.items()):
        raster[region] = encode(data[name], low, high)
        out[:, i] = windows(raster)[active]
    out[:, -2] = region_tiles[active]
    land = data["land_cover"]
    raster[region] = np.where((land >= 1) & (land <= 17), land, 0).astype(np.uint8)
    out[:, -1] = windows(raster)[active]
    return out


def network(torch):
    nn = torch.nn

    def block(source, target):
        return nn.Sequential(nn.Conv2d(source, target, 3, padding=1, bias=False), nn.BatchNorm2d(target), nn.SiLU(),
                             nn.Conv2d(target, target, 3, padding=1, bias=False), nn.BatchNorm2d(target), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down1 = block(len(CHANNELS) + 16, 16)
            self.down2 = block(16, 24)
            self.center = block(24, 40)
            self.up2 = block(40 + 24, 24)
            self.up1 = block(24 + 16, 16)
            self.head = nn.Conv2d(16, 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            a = self.down1(x)
            b = self.down2(self.pool(a))
            h = self.center(self.pool(b))
            h = self.up2(torch.cat((b, nn.functional.interpolate(h, scale_factor=2, mode="nearest")), dim=1))
            h = self.up1(torch.cat((a, nn.functional.interpolate(h, scale_factor=2, mode="nearest")), dim=1))
            return self.head(h)[:, 0, HALO:-HALO, HALO:-HALO]

    return UNet()


def scores(model, x, torch, device, batch):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(model_input(torch.as_tensor(a, device=device), torch)).sigmoid().cpu().numpy()
                               for a in np.array_split(x, (len(x) + batch - 1) // batch)])


def choose_threshold(positive, negative):
    tp = positive[::-1].cumsum()
    fp = negative[::-1].cumsum()
    ap = ((tp / np.maximum(tp + fp, 1)) * positive[::-1]).sum() / positive.sum()
    f1 = 2 * tp / (positive.sum() + tp + fp)
    return float(ap), (BINS - 1 - int(f1.argmax())) / BINS


def fit(train, validation, model, epochs, batch, torch, device):
    x = np.concatenate([a for a, _ in train])
    y = np.concatenate([b for _, b in train])
    train.clear()
    positive_weight = np.sqrt((y == 0).sum() / (y == 1).sum())
    print(f"Training patches={len(y):,}; pixel positive weight={positive_weight:.3f}", flush=True)
    weight = torch.as_tensor(positive_weight, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    rng = np.random.default_rng(917)
    best_ap = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)), (len(y) + batch - 1) // batch):
            a = torch.as_tensor(x[idx], device=device)
            b = torch.as_tensor(y[idx], device=device)
            if rng.random() < 0.5:
                a, b = a.flip((-1,)), b.flip((-1,))
            logits = model(model_input(a, torch))
            keep = b != 255
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[keep], b[keep].float(), pos_weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        pos, neg = np.zeros(BINS, dtype=np.int64), np.zeros(BINS, dtype=np.int64)
        for a, yv in validation:
            p = scores(model, a, torch, device, batch)
            bins = np.minimum((p * BINS).astype(np.int32), BINS - 1)
            pos += np.bincount(bins[yv == 1], minlength=BINS)
            neg += np.bincount(bins[yv == 0], minlength=BINS)
        ap, cutoff = choose_threshold(pos, neg)
        print(f"epoch {epoch:02d} validation AP (binned)={ap:.5f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch, threshold = ap, epoch, cutoff
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best_epoch, best_ap, threshold


def summary(labels, prediction, threshold):
    truth = labels == 1
    fire = prediction >= threshold
    tp = int((truth & fire).sum())
    fp = int((~truth & fire).sum())
    fn = int((truth & ~fire).sum())
    return dict(observed=int(labels.size), positive=int(truth.sum()), prevalence=float(truth.mean()),
                ap=float(average_precision_score(truth, prediction)) if truth.any() else None,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                tp=tp, fp=fp, fn=fn, tn=int(labels.size) - tp - fp - fn)


def save_raster(folder, grid, row, risk, region, threshold):
    date = row.input_end.strftime("%Y%m%d")
    tags = dict(input_start=str(row.input_start.date()), input_end=str(row.input_end.date()),
                target_start_inclusive=str(row.target_start.date()), target_end_exclusive=str(row.target_end.date()),
                input_patch_pixels=str(PATCH), output_core_pixels=str(CORE), threshold=str(threshold))
    layers = (("risk", np.where(region, risk, -9999), "float32", -9999),
              ("segment", np.where(region, risk >= threshold, 255).astype(np.uint8), "uint8", 255))
    for name, pixels, dtype, nodata in layers:
        with rasterio.open(folder / f"{name}_{date}.tif", "w", driver="GTiff", height=grid.shape[0],
                           width=grid.shape[1], count=1, crs=grid.crs, transform=grid.transform,
                           dtype=dtype, nodata=nodata, tiled=True, compress="deflate") as dst:
            dst.write(pixels, 1)
            dst.update_tags(**tags)


def draw_map(folder, grid, row, labels, risk, provinces, names, threshold):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch

    for code, name in enumerate(("Kalimantan", *names)):
        region = provinces == code if code else provinces > 0
        iy, ix = np.nonzero(region)
        ymin, ymax, xmin, xmax = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1
        window = np.s_[ymin:ymax, xmin:xmax]
        p = risk[window]
        inside = region[window]
        y = labels[window]
        found = (p >= threshold) & inside
        ranked = np.flatnonzero(inside)
        budget = int(np.ceil(len(ranked) * 0.01))
        priority = np.zeros(inside.shape, dtype=bool)
        priority.flat[ranked[np.argpartition(p.flat[ranked], -budget)[-budget:]]] = True
        known = inside & (y != 255)
        compare = np.where(known, 2 * (y == 1).astype(np.uint8) + found, 0)
        west, south, east, north = array_bounds(*inside.shape, grid.transform * grid.transform.translation(xmin, ymin))
        extent = (west, east, south, north)
        fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), layout="constrained")
        colors = ["#d8ddcc", "#f2a342", "#2369bc", "#ad142b"]
        for ax in axes:
            ax.set_facecolor("#e8f0f5")
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.set_xlabel("Longitude (°E)")
            ax.tick_params(labelsize=8)
            ax.imshow(np.ma.masked_where(~inside, np.ones_like(y)), cmap=ListedColormap(["#d8ddcc"]),
                      vmin=0, vmax=1, extent=extent, interpolation="nearest")
        axes[0].set_ylabel("Latitude (°)")
        axes[0].imshow(np.ma.masked_where(~known | (y == 0), y), cmap=ListedColormap([colors[3]]),
                       vmin=0, vmax=1, extent=extent, interpolation="nearest")
        axes[0].imshow(np.ma.masked_where(~inside | known, y), cmap=ListedColormap(["#989b95"]),
                       vmin=0, vmax=255, extent=extent, interpolation="nearest")
        image = axes[1].imshow(np.ma.masked_where(~priority, p), cmap="YlOrRd", norm=Normalize(0, 1),
                               extent=extent, interpolation="nearest")
        axes[2].imshow(np.ma.masked_where(~known | (compare == 0), compare), cmap=ListedColormap(colors),
                       vmin=0, vmax=3, extent=extent, interpolation="nearest")
        for ax, title in zip(axes, ("MODIS detections", "Top 1% monitoring priority", "Threshold errors vs MODIS"), strict=True):
            ax.set_title(title)
            if code == 0:
                for j in range(1, len(names) + 1):
                    ax.contour(provinces[window] == j, levels=[0.5], colors=["#48585c"], linewidths=0.45,
                               extent=extent, origin="upper")
        axes[0].legend(handles=[Patch(color=colors[3], label="Detection"), Patch(color="#989b95", label="Unknown")],
                       fontsize=8, loc="lower left")
        axes[2].legend(handles=[Patch(color=colors[i], label=label) for i, label in ((1, "False positive"),
                       (2, "Missed"), (3, "True positive"))], fontsize=8, loc="lower left")
        fig.colorbar(image, ax=axes[1], orientation="horizontal", shrink=0.8, label="Model score (not calibrated)")
        fig.suptitle(f"{name} · native-grid pixels · target [{row.target_start:%Y-%m-%d}, {row.target_end:%Y-%m-%d})\n"
                     f"Validation threshold {threshold:.3f}  |  {found.sum():,} pixels above cutoff / {inside.sum():,} in region")
        slug = name.lower().replace(" ", "_")
        fig.savefig(folder / f"map_{row.input_end:%Y%m%d}_{slug}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--sample", default="20260728", help="Input start (YYYYMMDD) for the national and province maps")
    parser.add_argument("--render-only", action="store_true", help="Render PNGs from an existing risk GeoTIFF")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Sample must be a test input start date")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    boundaries = json.loads((RAW / "boundary/kalimantan.geojson").read_text())["features"]
    names = [p["properties"]["shapeName"] for p in boundaries]
    provinces = rasterize([(p["geometry"], i) for i, p in enumerate(boundaries, 1)],
                          out_shape=grid.shape, transform=grid.transform, dtype="uint8")
    if not np.array_equal(provinces > 0, region):
        raise ValueError("Province boundaries do not match the study region")
    folder = REPORTS / NAME
    if args.render_only:
        row = next(rows.loc[rows.date == args.sample].itertuples(index=False))
        risk = grid.read(folder / f"risk_{row.input_end:%Y%m%d}.tif", 1)[0]
        y = grid.read(RAW / row.mask, 1, labels=True)
        threshold = json.loads((folder / "metrics.json").read_text())["validation_f1_threshold"]
        draw_map(folder, grid, row, y, risk, provinces, names, threshold)
        print(f"Rendered {len(names) + 1} PNGs for {row.input_end.date()} in {folder}", flush=True)
        return

    import torch

    torch.manual_seed(917)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    region_tiles = windows(region.astype(np.uint8) * 255)
    active = region_tiles[..., HALO:-HALO, HALO:-HALO].any(axis=(-2, -1))
    previous = period_index(rows)
    reference_file = PROCESSED / "reference.npz"
    if reference_file.is_file():
        with np.load(reference_file) as saved:
            reference = dict(saved)
    else:
        reference = fit_reference(RAW, grid, rows, region)

    def inputs(row, use):
        return feature_tiles(RAW, grid, row, previous, region, reference, use, region_tiles)

    rng = np.random.default_rng(917)
    sets = {"train": [], "val": []}
    eligible = rows.loc[rows.input_start >= REFERENCE_END]
    for split, group in eligible.loc[eligible.split != "test"].groupby("split", sort=False):
        for row in group.itertuples(index=False):
            targets = target_windows(grid.read(RAW / row.mask, 1, labels=True), region)
            use = sample_tiles(targets, rng) if split == "train" else active
            sets[split].append((inputs(row, use), targets[use]))
        print(f"{split}: {len(group)} windows, {sum(len(y) for _, y in sets[split]):,} tiles", flush=True)
    model = network(torch).to(device)
    epoch, val_ap, threshold = fit(sets["train"], sets["val"], model, args.epochs, args.batch_size, torch, device)
    del sets
    print(f"Selected epoch {epoch}; validation AP (binned)={val_ap:.5f}; threshold={threshold:.5f}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    labels, estimates, places, recent = [], [], [], []
    for row in eligible.loc[eligible.split == "test"].itertuples(index=False):
        y = grid.read(RAW / row.mask, 1, labels=True)
        x = inputs(row, active)
        risk = stitch(scores(model, x, torch, device, args.batch_size), active, grid.shape)
        save_raster(folder, grid, row, risk, region, threshold)
        keep = region & (y != 255)
        labels.append(y[keep])
        estimates.append(risk[keep])
        places.append(provinces[keep])
        baseline = stitch(x[:, CHANNELS.index("recent_fire"), HALO:-HALO, HALO:-HALO], active, grid.shape)
        recent.append(baseline[keep])
        if row.date == args.sample:
            draw_map(folder, grid, row, y, risk, provinces, names, threshold)
    y, p, province, baseline = (np.concatenate(parts) for parts in (labels, estimates, places, recent))
    reports = {"Kalimantan": summary(y, p, threshold)}
    reports["Kalimantan"]["recent_fire_ap"] = float(average_precision_score(y, baseline))
    for i, name in enumerate(names, 1):
        keep = province == i
        reports[name] = summary(y[keep], p[keep], threshold)
    result = dict(epoch=epoch, validation_ap_binned=val_ap, validation_f1_threshold=threshold,
                  patch_size=PATCH, core_size=CORE, test_windows=len(labels), test=reports)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), threshold=threshold, channels=CHANNELS), models / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
