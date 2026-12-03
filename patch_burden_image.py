"""Forecast 16-day fire detection burden from 32×32 GeoTIFF image patches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import array_bounds

from patch_burden import MIN_COVERAGE, VALIDATION_YEARS, deviance, evaluate, prepare, zone_layout
from patch_cnn import PATCH, RANGES, encode, model_input
from patch_hierarchy import normalization, save_raster, tile_grid
from patch_single import embedded_network, standardized
from wildfire import RAW, REPORTS, Grid, load_manifest

NAME = "patch_burden_image"
EPOCHS = 12
BUDGET = 0.10
BANDS = ("ndvi", "lst", "chirps", "soil_moisture", "vci", "tsi_heat", "evaporative_stress", "peatland",
         "burned_area", "previous_fire", "recent_fire")
RECIPES = {"cnn": (False, False), "cnn_multiscale": (True, False), "cnn_multiscale_lag": (True, True)}


def image_zones(data, region, rr, cc, inside):
    output = np.empty((len(rr), len(BANDS) + 2, PATCH, PATCH), dtype=np.uint8)
    scratch = np.zeros(region.shape, dtype=np.uint8)
    for i, band in enumerate(BANDS):
        scratch[region] = encode(data[band], *RANGES[band])
        output[:, i] = tile_grid(scratch, PATCH)[rr, cc]
    output[:, -2] = inside * np.uint8(255)
    land = data["land_cover"]
    scratch[region] = np.where((land >= 1) & (land <= 17), land, 0).astype(np.uint8)
    output[:, -1] = tile_grid(scratch, PATCH)[rr, cc]
    np.multiply(output, inside[:, None], out=output)
    return output


def network(torch, width, lag_offset):
    nn = torch.nn

    class CountCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = embedded_network(torch, width, "periodic", None)
            self.context.head = nn.Identity()
            self.image = nn.Sequential(
                nn.Conv2d(len(BANDS) + 18, 24, 4, stride=4, bias=False), nn.GroupNorm(4, 24), nn.SiLU(),
                nn.Conv2d(24, 32, 3, padding=1, bias=False), nn.GroupNorm(4, 32), nn.SiLU(),
            )
            self.output = nn.Sequential(nn.Linear(160, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
            nn.init.normal_(self.output[-1].weight, std=0.015)
            nn.init.constant_(self.output[-1].bias, -7.5)

        def forward(self, patch, context, area, lag):
            features = self.image(model_input(patch, torch))
            support = nn.functional.max_pool2d((patch[:, -2:-1] > 0).float(), 4) > 0
            avg = (features * support).sum((2, 3)) / support.sum((2, 3)).clamp_min(1)
            peak = features.masked_fill(~support, -torch.inf).amax((2, 3))
            x = torch.cat((self.context.encode(context), avg, peak), dim=1)
            logit = self.output(x).squeeze(1)
            if lag_offset:
                logit = logit + 0.50 * lag.log1p()
            return (area * logit.sigmoid()).clamp_min(1e-6)

    return CountCNN()


def poisson(mu, y):
    return mu - y * mu.clamp_min(1e-6).log()


def objective(mean, labels, coverage, province, multiscale):
    keep = (coverage >= MIN_COVERAGE).to(mean.dtype)
    mu = mean * coverage * keep
    actual = labels * keep
    loss = poisson(mu, actual).sum()
    if multiscale:
        loss = loss + 0.5 * poisson(mu @ province, actual @ province).sum()
        loss = loss + 0.25 * poisson(mu.sum(), actual.sum())
    return loss / keep.sum().clamp_min(1)


def monitoring_mask(count, area):
    """Rank zones by count per cell; never buy a partial zone or exceed the area budget."""
    remaining = int(BUDGET * area.sum())
    selected = np.zeros(len(area), dtype=bool)
    for j in np.argsort(-count / area, kind="stable"):
        if area[j] <= remaining:
            selected[j] = True
            remaining -= int(area[j])
        if remaining == 0:
            break
    return selected


def monitoring(y, pred, exposure, persistence, area):
    known = exposure >= MIN_COVERAGE
    selected = np.stack([monitoring_mask(p, area) for p in pred])
    hits = float(y[known & selected].sum())
    total = float(y[known].sum())
    # A zero persistence from the seasonal fallback does not establish observed non-fire.
    new = known & (persistence == 0)
    new_hits = float(y[new & selected].sum())
    new_total = float(y[new].sum())
    return dict(area_fraction=float((selected * area).sum() / (len(y) * area.sum())),
                captured=int(hits), observed_total=int(total), recall=hits / total if total else None,
                no_recent_fire_captured=int(new_hits), no_recent_fire_total=int(new_total),
                no_recent_fire_recall=new_hits / new_total if new_total else None)


def fit(recipe, data, images, area, codes, year, torch, device, stop=None):
    rows, x, y, exposure, prior, _ = data
    train = np.flatnonzero(rows.target_end.dt.year.to_numpy() < year)
    valid = np.flatnonzero(rows.input_start.dt.year.to_numpy() == year)
    train_usable = exposure[train] >= MIN_COVERAGE
    norm = normalization(x[train][train_usable])
    multiscale, lag_offset = RECIPES[recipe]
    def to_device(a):
        return torch.as_tensor(a, device=device)

    features, labels, coverage, lag, areas = map(to_device, (standardized(x, *norm), y, exposure, prior, area))
    province = to_device(np.eye(int(codes.max()), dtype=np.float32)[codes - 1])
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = network(torch, features.shape[-1], lag_offset).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0002)
    scores = []
    epochs = EPOCHS if stop is None else stop
    for epoch in range(1, epochs + 1):
        model.train()
        for i in rng.permutation(train):
            p = model(to_device(images[i]), features[i], areas, lag[i])
            loss = objective(p, labels[i], coverage[i], province, multiscale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        lr.step()
        if stop is not None and epoch != stop:
            continue
        model.eval()
        with torch.inference_mode():
            pred = np.stack([model(to_device(images[i]), features[i], areas, lag[i]).cpu().numpy() for i in valid])
        if stop is None:
            known = exposure[valid] >= MIN_COVERAGE
            truth = y[valid]
            error = np.abs(np.where(known, pred - truth, 0).sum(axis=1)).mean()
            scores.append((deviance(truth[known], pred[known]), float(error)))
    return np.asarray(scores), pred, model, norm


def draw_map(folder, grid, row, zones, province, area, truth, pred, exposure):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Patch

    known = exposure >= MIN_COVERAGE
    focus = monitoring_mask(pred, area)
    actual = np.where(known, truth * 1000 / area, np.nan)
    forecast = pred * 1000 / area
    vmax = max(2., np.nanmax(actual), forecast.max())
    left, bottom, right, top = array_bounds(*grid.shape, grid.transform)
    extent = (left, right, bottom, top)
    priority = np.r_[False, focus][zones]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.3), layout="constrained")
    for ax, values, title in zip(axes, (forecast, actual), ("CNN forecast", "MODIS observations"), strict=True):
        raster = np.r_[np.nan, values][zones]
        ax.imshow(np.ma.masked_where(zones == 0, zones), cmap=matplotlib.colors.ListedColormap(["#dedbd0"]),
                  vmin=0, vmax=1, extent=extent, interpolation="nearest")
        art = ax.imshow(np.ma.masked_invalid(np.where(raster > 0, raster, np.nan)), cmap="YlOrBr",
                        norm=LogNorm(0.5, vmax), extent=extent, interpolation="nearest")
        for code in range(1, int(province.max()) + 1):
            ax.contour(province == code, levels=[0.5], colors=["#64716c"], linewidths=0.45,
                       extent=extent, origin="upper")
        ax.set(title=title, xlabel="Longitude (°E)", facecolor="#e8f0f4")
    axes[0].contour(priority, levels=[0.5], colors=["#22766c"], linewidths=0.8, extent=extent, origin="upper")
    axes[0].legend(handles=[Patch(fc="none", ec="#22766c", label="Priority zones · ≤10% of land cells")],
                   loc="lower left", fontsize=8)
    axes[0].set_ylabel("Latitude (°)")
    fig.colorbar(art, ax=axes, orientation="horizontal", shrink=0.67,
                 label="MODIS detection pixels per 1,000 zone cells (not burned area)")
    fig.suptitle(f"Kalimantan · [{row.target_start:%Y-%m-%d}, {row.target_end:%Y-%m-%d})\n"
                 f"{int(truth[focus & known].sum()):,}/{int(truth[known].sum()):,} observed detections in priority zones")
    fig.savefig(folder / f"burden_{row.input_end:%Y%m%d}.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start date (YYYYMMDD) for the PNG")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Sample must match a test input start date")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    boundaries = json.loads((RAW / "boundary/kalimantan.geojson").read_text())["features"]
    names = [f["properties"]["shapeName"] for f in boundaries]
    provinces = rasterize([(f["geometry"], i) for i, f in enumerate(boundaries, 1)], out_shape=grid.shape,
                          transform=grid.transform, dtype="uint8")
    if not np.array_equal(provinces > 0, region):
        raise ValueError("Province boundaries do not match the study region")
    rr, cc, codes, inside, zones = zone_layout(provinces)
    area = inside.sum(axis=(-2, -1), dtype=np.float32)
    images = []
    data = prepare(rows, grid, region, rr, cc, codes, zones, area,
                   on_window=lambda d: images.append(image_zones(d, region, rr, cc, inside)))
    eligible, _, y, exposure, persistence, seasonal = data
    years = eligible.input_start.dt.year.to_numpy()
    denominator = []
    for year in VALIDATION_YEARS:
        use = years == year
        known = exposure[use] >= MIN_COVERAGE
        denominator.append((deviance(y[use][known], persistence[use][known]),
                            np.abs(np.where(known, y[use] - persistence[use], 0).sum(axis=1)).mean()))
    print(f"Device {device}; validation persistence [deviance, total MAE]: {denominator}", flush=True)
    trials = {}
    for recipe in RECIPES:
        scores = np.stack([fit(recipe, data, images, area, codes, year, torch, device)[0] for year in VALIDATION_YEARS])
        relative = scores / np.asarray(denominator)[:, None, :]
        selection = (relative @ [0.7, 0.3]).mean(axis=0)
        epoch = int(selection.argmin())
        trials[recipe] = dict(epoch=epoch + 1, objective=float(selection[epoch]), fold_metrics=scores[:, epoch].tolist())
        print(recipe, trials[recipe], flush=True)
    winner = min(trials, key=lambda name: trials[name]["objective"])
    _, pred, model, norm = fit(winner, data, images, area, codes, 2026, torch, device, stop=trials[winner]["epoch"])
    which = eligible.split.to_numpy() == "test"
    test = eligible.loc[which]
    target, coverage, prior = y[which], exposure[which], persistence[which]
    forecasts = {"image_model": pred, "persistence": prior, "seasonal": seasonal[which]}
    base_path = REPORTS / "patch_burden/zone_forecasts.csv"
    if base_path.is_file():
        base = pd.read_csv(base_path)
        if (np.array_equal(base.zone_id.to_numpy(), np.tile(np.arange(1, len(area) + 1), len(test)))
                and np.array_equal(base.input_end.to_numpy(), np.repeat(test.input_end.dt.date.astype(str), len(area)))
                and np.array_equal(base.observed_count.to_numpy(), target.ravel())
                and np.array_equal(base.zone_pixels.to_numpy(), np.tile(area, len(test)))):
            forecasts["summary_model"] = base.expected_count.to_numpy(dtype=np.float32).reshape(target.shape)
        else:
            raise ValueError("Summary-model export does not match this zone layout and test set")
    report = dict(selected=winner, validation_years=VALIDATION_YEARS, validation=trials, test_windows=len(test),
                  test={name: evaluate(target, p, coverage, codes, names) for name, p in forecasts.items()},
                  monitoring={name: monitoring(target, p, coverage, prior, area) for name, p in forecasts.items()})
    folder = REPORTS / NAME
    folder.mkdir(parents=True, exist_ok=True)
    save_raster(folder / "zones.tif", grid, grid.transform, zones, 0, {"patch_pixels": str(PATCH)})
    table = []
    for i, row in enumerate(test.itertuples(index=False)):
        tags = dict(input_end=row.input_end.date().isoformat(), target_start_inclusive=row.target_start.date().isoformat(),
                    target_end_exclusive=row.target_end.date().isoformat(), units="detection pixels per 1000 zone cells")
        density = np.r_[np.float32(-9999), pred[i] * 1000 / area][zones]
        save_raster(folder / f"density_{row.input_end:%Y%m%d}.tif", grid, grid.transform, density, -9999, tags)
        table.append(pd.DataFrame(dict(input_end=tags["input_end"], target_end_exclusive=tags["target_end_exclusive"],
                                       zone_id=np.arange(1, len(area) + 1), province=np.asarray(names)[codes - 1],
                                       zone_pixels=area.astype(int), target_coverage=coverage[i], observed_count=target[i].astype(int),
                                       priority=monitoring_mask(pred[i], area),
                                       **{f"{name}_count": p[i] for name, p in forecasts.items()})))
        if row.date == args.sample:
            draw_map(folder, grid, row, zones, provinces, area, target[i], pred[i], coverage[i])
    pd.concat(table, ignore_index=True).to_csv(folder / "zone_forecasts.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), width=2 * len(norm[0]), recipe=winner, bands=BANDS,
                    norm=[torch.from_numpy(a) for a in norm]), models / "model.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
