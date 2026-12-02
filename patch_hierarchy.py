"""Compare single patch/pixel networks for a fixed 16-day monitoring budget."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, array_bounds
from sklearn.metrics import average_precision_score

from patch_cnn import CHANNELS, RANGES, encode, model_input, patch_labels
from patch_front import fire_front
from patch_segmentation import sample_tiles
from patch_single import embedded_network, standardized, trailing
from patch_temporal import SEQUENCE_BANDS, STEPS, scalar_recurrence
from wildfire import (PROCESSED, RAW, REFERENCE_END, REPORTS, Grid, fit_reference, load_manifest,
                      make_features, period_index)

NAME = "patch_hierarchy"
SIZES = (16, 32)
AREA_BUDGET = 32768
PIXEL_BUDGET = 2048
TEMPORAL_BANDS = [CHANNELS.index(name) for name in SEQUENCE_BANDS]


def tile_grid(raster, size, fill=0):
    h, w = raster.shape[-2:]
    lead = raster.shape[:-2]
    padded = np.pad(raster, [(0, 0)] * len(lead) + [(0, -h % size), (0, -w % size)], constant_values=fill)
    return padded.reshape(*lead, padded.shape[-2] // size, size, padded.shape[-1] // size, size).swapaxes(-3, -2)


def stitch(data, active, shape):
    size = data.shape[-1]
    dense = np.zeros((*active.shape, size, size), dtype=data.dtype)
    dense[active] = data
    return dense.swapaxes(1, 2).reshape(active.shape[0] * size, active.shape[1] * size)[:shape[0], :shape[1]]


def top_ids(values, k):
    k = min(k, len(values))
    if k == 0:
        return np.empty(0, dtype=np.intp)
    # Stable tie-break by raster order at the boundary of the budget.
    cutoff = np.partition(values, len(values) - k)[-k]
    above = np.flatnonzero(values > cutoff)
    return np.concatenate((above, np.flatnonzero(values == cutoff)[:k - len(above)]))


def shortlist(patch, pixel, inside, area_budget=AREA_BUDGET, pixel_budget=PIXEL_BUDGET):
    size = inside.shape[-1]
    selected = top_ids(patch, area_budget // size**2)
    local = inside[selected].ravel()
    eligible = np.flatnonzero(local)
    best = eligible[top_ids(pixel[selected].ravel()[eligible], pixel_budget)]
    priority = np.zeros(inside.shape, dtype=bool)
    tile, index = np.divmod(best, size**2)
    rr, cc = np.divmod(index, size)
    priority[selected[tile], rr, cc] = True
    return selected, priority


def encode_raster(raw, grid, row, previous, region, reference):
    values = make_features(raw, grid, row, previous, region, reference)
    raster = np.zeros((len(CHANNELS), *grid.shape), dtype=np.uint8)
    for j, (name, (low, high)) in enumerate(RANGES.items()):
        raster[j, region] = encode(values[name], low, high)
    raster[-2, region] = 255
    land = values["land_cover"]
    raster[-1, region] = np.where((land >= 1) & (land <= 17), land, 0).astype(np.uint8)
    return raster


def tile_features(x, inside, active):
    data = x[:, :-2].reshape(len(x), len(RANGES), -1)
    n = np.count_nonzero(data, axis=-1)
    area = inside.sum(axis=(-2, -1), dtype=np.float32)
    mean = np.divide(data.sum(axis=-1, dtype=np.float32), n, out=np.full(n.shape, np.nan, np.float32), where=n > 0)
    coverage = (n / area[:, None]).astype(np.float32)
    peak = np.where(n > 0, data.max(axis=-1), np.nan).astype(np.float32)
    land = x[:, -1]
    cover = np.stack([(land == i).sum(axis=(-2, -1)) for i in range(1, 18)], axis=1) / area[:, None]
    fire = data[:, CHANNELS.index("previous_fire")]
    fronts = fire_front((fire == 255).sum(axis=-1) / area, np.count_nonzero(fire, axis=-1).astype(np.float32), area, active)
    spatial = np.column_stack((*np.nonzero(active), area / inside.shape[-1]**2))
    context = np.column_stack((mean, peak, coverage, cover, fronts, spatial)).astype(np.float32)
    history = np.column_stack((mean[:, TEMPORAL_BANDS], coverage[:, TEMPORAL_BANDS]))
    return context, history


@dataclass
class Frame:
    x: np.ndarray
    context: np.ndarray
    sequence: np.ndarray
    pixel: np.ndarray
    patch: np.ndarray


def build_frames(rows, raw, grid, previous, region, reference, layouts, periods, rng=None):
    for row in rows.itertuples(index=False):
        raster = encode_raster(raw, grid, row, previous, region, reference)
        y = np.where(region, grid.read(raw / row.mask, 1, labels=True), 255)
        frames = {}
        for size, (active, inside) in layouts.items():
            x = tile_grid(raster, size)[:, active].swapaxes(0, 1)
            target = tile_grid(y, size, 255)
            keep = sample_tiles(target, rng)[active] if rng is not None else slice(None)
            context, history = tile_features(x, inside, active)
            periods[size][row.input_start] = history
            seq = trailing(periods[size], row.input_start, STEPS)[::-1].transpose(1, 0, 2)
            labels = target[active]
            coarse = patch_labels(labels, inside)
            frames[size] = Frame(x[keep], context[keep], seq[keep], labels[keep], coarse[keep])
        yield row, frames


def normalization(values):
    count = np.isfinite(values).sum(axis=0)
    mean = np.nansum(values, axis=0) / np.maximum(count, 1)
    variance = np.nansum((values - mean)**2, axis=0) / np.maximum(count, 1)
    return mean.astype(np.float32), np.maximum(np.sqrt(variance), 1e-5).astype(np.float32)


def scale_frame(frame, norm):
    frame.context = standardized(frame.context, *norm[0])
    frame.sequence = standardized(frame.sequence, *norm[1])
    return frame


def network(torch, context_size, sequence_size, recurrent):
    nn = torch.nn

    def block(source, target):
        return nn.Sequential(nn.Conv2d(source, target, 3, padding=1, bias=False), nn.BatchNorm2d(target), nn.SiLU(),
                             nn.Conv2d(target, target, 3, padding=1, bias=False), nn.BatchNorm2d(target), nn.SiLU())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            encoder = embedded_network(torch, context_size, "periodic", None)
            del encoder.head
            self.context = encoder
            self.down = block(len(CHANNELS) + 16, 16)
            self.deep = block(16, 24)
            self.up = block(40, 16)
            self.condition = nn.Linear(96, 24)
            self.pixel = nn.Conv2d(16, 1, 1)
            self.patch = nn.Sequential(nn.Linear(96 + 48, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 1))
            if recurrent:
                self.sequence = nn.Linear(sequence_size, 24)
                self.input_gates = nn.Linear(24, 96)
                self.recurrent_gates = nn.Linear(24, 96, bias=False)
                self.fusion = nn.Linear(24, 96, bias=False)

        def forward(self, x, context, sequence):
            h = self.context.encode(context)
            if recurrent:
                memory = scalar_recurrence(self.sequence(sequence), self.input_gates, self.recurrent_gates, torch)
                h = h + self.fusion(memory)
            local = self.down(x)
            deep = self.deep(nn.functional.max_pool2d(local, 2))
            patch_input = torch.cat((h, deep.mean((2, 3)), deep.amax((2, 3))), dim=1)
            patch = self.patch(patch_input).squeeze(1)
            deep = deep + self.condition(h)[..., None, None]
            up = nn.functional.interpolate(deep, scale_factor=2, mode="nearest")
            pixel = self.pixel(self.up(torch.cat((local, up), dim=1)))[:, 0]
            return patch, pixel

    return Model()


def feed(model, x, context, sequence, torch, device):
    return model(model_input(torch.as_tensor(x, device=device), torch), torch.as_tensor(context, device=device),
                 torch.as_tensor(sequence, device=device))


def predict(model, frame, torch, device, batch):
    model.eval()
    with torch.inference_mode():
        parts = [feed(model, frame.x[i:i+batch], frame.context[i:i+batch], frame.sequence[i:i+batch], torch, device)
                 for i in range(0, len(frame.x), batch)]
        return tuple(torch.cat(part).sigmoid().cpu().numpy() for part in zip(*parts, strict=True))


def fit(train, val, inside, epochs, batch, recurrent, torch, device, name):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = network(torch, train.context.shape[-1], train.sequence.shape[-1], recurrent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    pix_weight = torch.tensor(np.sqrt((train.pixel == 0).sum() / (train.pixel == 1).sum()), device=device, dtype=torch.float32)
    tile_weight = torch.tensor(np.sqrt((train.patch == 0).sum() / (train.patch == 1).sum()), device=device, dtype=torch.float32)
    total = sum(int((frame.pixel == 1).sum()) for frame in val)
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train.x))
        for idx in np.array_split(order, (len(order) + batch - 1) // batch):
            patch, pixel = feed(model, train.x[idx], train.context[idx], train.sequence[idx], torch, device)
            a = torch.as_tensor(train.patch[idx], device=device)
            b = torch.as_tensor(train.pixel[idx], device=device)
            keep, known = a >= 0, b != 255
            patch_loss = bce(patch[keep], a[keep].float(), pos_weight=tile_weight, reduction="sum") / keep.sum().clamp_min(1)
            pixel_loss = bce(pixel[known], b[known].float(), pos_weight=pix_weight)
            # Within a positive patch, allocate probability mass to observed fire pixels only.
            positive = (b == 1).flatten(1)
            has_fire = positive.any(1)
            rank = pixel.flatten(1)[has_fire].masked_fill(~known.flatten(1)[has_fire], -1e4)
            positive = positive[has_fire]
            rank_loss = (-(rank.log_softmax(1) * positive).sum(1) / positive.sum(1)).sum() / has_fire.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            (patch_loss + pixel_loss + 0.1 * rank_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        lr.step()
        hits = 0
        for frame in val:
            patch, pixel = predict(model, frame, torch, device, batch)
            _, marked = shortlist(patch, pixel, inside)
            hits += int(((frame.pixel == 1) & marked).sum())
        print(f"{name} epoch={epoch:02d} validation hits={hits}/{total}", flush=True)
        if hits > best:
            best, best_epoch = hits, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(epoch=best_epoch, hits=best, positives=total, recall=best / total), state


def save_raster(path, grid, transform, data, nodata, tags):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       crs=grid.crs, transform=transform, dtype=data.dtype, nodata=nodata,
                       tiled=True, compress="deflate") as dst:
        dst.write(data, 1)
        dst.update_tags(**tags)


def draw_maps(folder, grid, row, region, provinces, names, size, selected, priority, truth):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    west, south, east, north = array_bounds(*grid.shape, grid.transform)
    extent = (west, east, south, north)
    for code, name in enumerate(("Kalimantan", *names)):
        inside = provinces == code if code else region
        rr, cc = np.nonzero(inside)
        left, top = grid.transform * (cc.min(), rr.min())
        right, bottom = grid.transform * (cc.max()+1, rr.max()+1)
        fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
        for ax, title in zip(axes, ("Monitoring priority (not burned area)", "MODIS detections in the target window"), strict=True):
            ax.imshow(np.ma.masked_where(~inside, inside), extent=extent, interpolation="nearest",
                      cmap=ListedColormap(["#e0dfd2"]), vmin=0, vmax=1)
            ax.set(xlim=(left, right), ylim=(bottom, top), title=title, xlabel="Longitude (°E)")
            ax.set_facecolor("#e7eff3")
        axes[0].set_ylabel("Latitude (°)")
        for r, c in selected:
            y0, x0 = r * size, c * size
            if not inside[y0:y0+size, x0:x0+size].any():
                continue
            x, y = grid.transform * (x0, y0)
            axes[0].add_patch(Rectangle((x, y), grid.transform.a * size, grid.transform.e * size,
                                        ec="#765508", fc="none", lw=0.55))
        axes[0].imshow(np.ma.masked_where(~inside | ~priority, priority), extent=extent, interpolation="nearest",
                       cmap=ListedColormap(["#d57400"]), vmin=0, vmax=1, zorder=3)
        axes[1].imshow(np.ma.masked_where(~inside | (truth != 1), truth), extent=extent, interpolation="nearest",
                       cmap=ListedColormap(["#ae0f2f"]), vmin=0, vmax=1)
        axes[0].legend(handles=[Patch(fc="none", ec="#765508", label=f"Selected {size}×{size} patch"),
                                Patch(color="#d57400", label="Pixel to inspect")], loc="lower left", fontsize=8)
        captures = int((inside & priority & (truth == 1)).sum())
        detections = int((inside & (truth == 1)).sum())
        fig.suptitle(f"{name} · 16-day target [{row.target_start:%Y-%m-%d}, {row.target_end:%Y-%m-%d})\n"
                     f"{(inside & priority).sum():,} pixels prioritized · {captures:,}/{detections:,} MODIS detections covered")
        fig.savefig(folder / f"map_{row.input_end:%Y%m%d}_{name.lower().replace(' ', '_')}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--sample", default="20260728", help="Test input start date to render")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Epochs and batch must be positive")
    import torch

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    raw = RAW
    rows = load_manifest(raw)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("--sample must match a test input start date")
    grid = Grid.from_image(raw / rows.image.iloc[0])
    region = grid.region(raw)
    boundaries = json.loads((raw / "boundary/kalimantan.geojson").read_text())["features"]
    names = [feature["properties"]["shapeName"] for feature in boundaries]
    provinces = rasterize([(f["geometry"], i) for i, f in enumerate(boundaries, 1)],
                          out_shape=grid.shape, transform=grid.transform, dtype="uint8")
    if not np.array_equal(provinces > 0, region):
        raise ValueError("Province boundaries do not match study region")
    layouts = {}
    for size in SIZES:
        tiled = tile_grid(region, size)
        active = tiled.any(axis=(-2, -1))
        layouts[size] = active, tiled[active]
    periods = {s: {} for s in SIZES}
    previous = period_index(rows)
    path = PROCESSED / "reference.npz"
    if path.is_file():
        with np.load(path) as saved:
            reference = dict(saved)
    else:
        reference = fit_reference(raw, grid, rows, region)
    eligible = rows.loc[rows.input_start >= REFERENCE_END]
    sets = {"train": {s: [] for s in SIZES}, "val": {s: [] for s in SIZES}}
    for split in sets:
        rng = np.random.default_rng(917) if split == "train" else None
        for _, frames in build_frames(eligible.loc[eligible.split == split], raw, grid, previous, region,
                                      reference, layouts, periods, rng):
            for size, frame in frames.items():
                sets[split][size].append(frame)
        print(f"{split}: {[(s, sum(len(f.x) for f in sets[split][s])) for s in SIZES]}", flush=True)
    trials, states, norms = {}, {}, {}
    for size in SIZES:
        frames = sets["train"].pop(size)
        train = Frame(*(np.concatenate([getattr(f, k) for f in frames]) for k in Frame.__annotations__))
        del frames
        seq = np.concatenate([p for date, p in periods[size].items() if date.year <= 2024])
        norms[size] = (normalization(train.context), normalization(seq))
        scale_frame(train, norms[size])
        val = [scale_frame(f, norms[size]) for f in sets["val"].pop(size)]
        for recurrent in (False, True):
            name = f"{size}_{'slstm' if recurrent else 'spatial'}"
            trials[name], states[name] = fit(train, val, layouts[size][1], args.epochs, args.batch, recurrent, torch, device, name)
        del train, val
    name = max(trials, key=lambda key: trials[key]["hits"])
    size = int(name.split("_")[0])
    recurrent = name.endswith("slstm")
    active, inside = layouts[size]
    norm = norms[size]
    context_size, seq_size = (2 * len(s[0]) for s in norm)
    model = network(torch, context_size, seq_size, recurrent).to(device)
    model.load_state_dict(states[name])
    print(f"Selected {name}: {trials[name]}", flush=True)
    folder = REPORTS / NAME
    folder.mkdir(parents=True, exist_ok=True)
    positive = np.zeros(len(names)+1, np.int64)
    hits = np.zeros_like(positive)
    selected_pixels = np.zeros_like(positive)
    tile_hits = class_hits = baseline_hits = baseline_global_hits = 0
    pooled_labels, pooled_pixel, patch_labels_all, pooled_patch = [], [], [], []
    baseline_folder = REPORTS / "patch_segmentation"
    test = eligible.loc[eligible.split == "test"]
    use_baseline = all((baseline_folder / f"risk_{end:%Y%m%d}.tif").is_file() for end in test.input_end)
    for row, frames in build_frames(test, raw, grid, previous, region, reference, {size: layouts[size]}, periods):
        frame = scale_frame(frames[size], norm)
        patch, pixel = predict(model, frame, torch, device, args.batch)
        selected, priority = shortlist(patch, pixel, inside)
        tile_hits += int((frame.patch[selected] == 1).sum())
        class_hits += int((frame.patch == 1).sum())
        priority_map = stitch(priority, active, grid.shape)
        truth = stitch(frame.pixel, active, grid.shape)
        fire = (truth == 1) & region
        risk = stitch(pixel, active, grid.shape)
        patch_risk = np.full(active.shape, -9999, dtype=np.float32)
        patch_risk[active] = patch
        positive += np.bincount(provinces[fire], minlength=len(positive))
        hits += np.bincount(provinces[priority_map & fire], minlength=len(hits))
        selected_pixels += np.bincount(provinces[priority_map], minlength=len(selected_pixels))
        valid = region & (truth != 255)
        patch_known = frame.patch >= 0
        pooled_labels.append(truth[valid])
        pooled_pixel.append(risk[valid])
        patch_labels_all.append(frame.patch[patch_known])
        pooled_patch.append(patch[patch_known])
        if use_baseline:
            old = grid.read(baseline_folder / f"risk_{row.input_end:%Y%m%d}.tif", 1)[0]
            tile_old = np.where(inside, tile_grid(old, size)[active], -1)
            _, priority_old = shortlist(tile_old.max(axis=(-2, -1)), tile_old, inside)
            baseline_hits += int((priority_old & (frame.pixel == 1)).sum())
            baseline_global_hits += int(fire[region][top_ids(old[region], PIXEL_BUDGET)].sum())
        stamp = row.input_end.strftime("%Y%m%d")
        tags = dict(input_end=str(row.input_end.date()), target_start_inclusive=str(row.target_start.date()),
                    target_end_exclusive=str(row.target_end.date()), patch_pixels=str(size),
                    nominal_patch_area_budget=str(AREA_BUDGET), pixel_budget=str(PIXEL_BUDGET))
        save_raster(folder / f"pixel_risk_{stamp}.tif", grid, grid.transform, np.where(region, risk, -9999), -9999, tags)
        save_raster(folder / f"patch_risk_{stamp}.tif", grid, grid.transform * Affine.scale(size), patch_risk, -9999, tags)
        save_raster(folder / f"priority_{stamp}.tif", grid, grid.transform,
                    np.where(region, priority_map, 255).astype(np.uint8), 255, tags)
        if row.date == args.sample:
            draw_maps(folder, grid, row, region, provinces, names, size, np.column_stack(np.nonzero(active))[selected],
                      priority_map, truth)
    report = dict(selected=name, candidates=trials, patch_size=size, test_windows=len(test),
                  nominal_patch_area_budget=AREA_BUDGET, pixel_budget=PIXEL_BUDGET,
                  test=dict(pixel_ap=average_precision_score(np.concatenate(pooled_labels), np.concatenate(pooled_pixel)),
                            patch_ap=average_precision_score(np.concatenate(patch_labels_all), np.concatenate(pooled_patch)),
                            hits=int(hits.sum()), positives=int(positive.sum()), recall=float(hits.sum()/positive.sum()),
                            selected_pixels=int(selected_pixels.sum()), patch_hits=tile_hits, positive_patches=class_hits,
                            unet_same_budget_hits=baseline_hits if use_baseline else None,
                            unet_pixels_only_hits=baseline_global_hits if use_baseline else None),
                  provinces={n: dict(hits=int(hits[i]), positives=int(positive[i]), selected_pixels=int(selected_pixels[i]))
                             for i, n in enumerate(names, 1)})
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=states[name], patch_size=size, recurrent=recurrent, context_size=context_size, sequence_size=seq_size,
                    norms=[[torch.from_numpy(v) for v in part] for part in norm]), models / "model.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
