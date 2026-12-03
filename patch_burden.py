"""Forecast 16-day MODIS detection counts for 32-pixel sectors clipped to provinces."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from sklearn.metrics import mean_poisson_deviance

from patch_cnn import PATCH, RANGES
from patch_hierarchy import normalization, save_raster, tile_grid
from patch_single import embedded_network, standardized
from wildfire import HORIZON, RAW, REPORTS, Grid, fit_reference, load_manifest, make_features, period_index, slot

NAME = "patch_burden"
REFERENCE_END = pd.Timestamp("2018-01-01")
VALIDATION_YEARS = (2023, 2025)
MIN_COVERAGE = 0.8
EPOCHS = 18
RECIPES = {"direct_poisson": (False, 0), "residual_poisson": (True, 0),
           "residual_nb": (True, 2), "residual_nb_recent": (True, 2)}


def zone_layout(provinces):
    tiles = tile_grid(provinces, PATCH)
    rr, cc, codes = np.nonzero(np.stack([(tiles == c).any(axis=(-2, -1))
                                        for c in range(1, int(provinces.max()) + 1)], axis=-1))
    codes += 1
    inside = tiles[rr, cc] == codes[:, None, None]
    ids = np.zeros_like(tiles, dtype=np.int32)
    for i, (r, c, mask) in enumerate(zip(rr, cc, inside, strict=True), 1):
        ids[r, c][mask] = i
    h, w = provinces.shape
    return rr, cc, codes, inside, ids.swapaxes(1, 2).reshape(tiles.shape[0] * PATCH, -1)[:h, :w]


def zone_counts(mask, zones, n):
    return (np.bincount(zones[mask == 1], minlength=n + 1)[1:],
            np.bincount(zones[mask != 255], minlength=n + 1)[1:])


def summaries(data, order, offsets, area):
    columns = []
    for name in RANGES:
        values = data[name][order]
        finite = np.isfinite(values)
        n = np.add.reduceat(finite, offsets)
        total = np.add.reduceat(np.where(finite, values, 0), offsets)
        peak = np.maximum.reduceat(np.where(finite, values, -np.inf), offsets)
        mean = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
        columns.extend((mean, np.where(n > 0, peak, np.nan), n / area))
    # Land-cover class numbers are categorical; encode them as fractions.
    land = data["land_cover"][order]
    columns.extend(np.add.reduceat(land == c, offsets) / area for c in range(1, 18))
    return np.column_stack(columns).astype(np.float32)


def climate_mean(catalog, dates, start, n):
    ref = [catalog[date] for date in dates if abs(slot(date) - slot(start)) <= 1]
    if not ref:
        return np.full(n, 0.02, dtype=np.float32)
    total = np.stack(ref).sum(axis=0)
    return ((total[0] + 0.02) / (total[1] + 1)).astype(np.float32)


def prepare(rows, grid, region, rr, cc, codes, zones, area, *, on_window=None):
    n = len(area)
    catalog = {}
    reference_dates = []
    for row in rows.itertuples(index=False):
        counts, observed = zone_counts(grid.read(RAW / row.mask, 1, labels=True), zones, n)
        catalog[row.target_start] = counts, observed / area
        if row.target_end <= REFERENCE_END:
            reference_dates.append(row.target_start)
    reference = fit_reference(RAW, grid, rows[rows.target_end <= REFERENCE_END], region)
    previous = period_index(rows)
    order = np.argsort(zones[region], kind="stable")
    offsets = np.r_[0, np.cumsum(area[:-1], dtype=np.intp)]
    coordinates = np.column_stack((rr, cc, np.log1p(area), np.eye(int(codes.max()))[codes - 1]))
    eligible = rows.loc[rows.input_start >= REFERENCE_END].reset_index(drop=True)
    missing = np.full(n, np.nan, dtype=np.float32)
    features, target, exposure, priors, seasonal = [], [], [], [], []
    for row in eligible.itertuples(index=False):
        data = make_features(RAW, grid, row, previous, region, reference)
        if row.input_start.year < 2021:
            for name in ("et", "pet", "evaporative_stress", "water_balance"):
                data[name].fill(np.nan)
        if on_window is not None:
            on_window(data)
        values = summaries(data, order, offsets, area)
        normal = climate_mean(catalog, reference_dates, row.input_end, n)
        raw_lags = []
        for i in range(4):
            count, support = catalog.get(row.input_start - i * HORIZON, (missing, missing))
            raw_lags.append(np.divide(count, support, out=missing.copy(), where=support >= MIN_COVERAGE))
        lags = np.stack(raw_lags, axis=-1)
        last = np.where(np.isfinite(lags[:, 0]), lags[:, 0], normal)
        reg = np.stack([np.bincount(codes, weights=np.nan_to_num(a), minlength=int(codes.max()) + 1)[codes]
                        for a in lags.T], axis=-1)
        missing_reg = np.stack([np.bincount(codes, weights=np.isfinite(a), minlength=int(codes.max()) + 1)[codes] == 0
                                for a in lags.T], axis=-1)
        reg[missing_reg] = np.nan
        features.append(np.column_stack((values, coordinates, np.log1p(lags), np.log1p(reg), np.log1p(normal))))
        counts, support = catalog[row.target_start]
        target.append(counts)
        exposure.append(support)
        priors.append(last)
        seasonal.append(normal)
    print(f"Prepared {len(eligible)} windows × {n} province-clipped zones", flush=True)
    return eligible, *(np.asarray(v, dtype=np.float32) for v in (features, target, exposure, priors, seasonal))


def raw_prior(previous, seasonal, area):
    return np.clip((0.75 * previous + 0.25 * seasonal + 0.05) / area, 1e-6, 1 - 1e-6)


def network(torch, width, residual):
    nn = torch.nn

    class CountModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = embedded_network(torch, width, "periodic", None)
            nn.init.normal_(self.encoder.head.weight, std=0.015)
            nn.init.constant_(self.encoder.head.bias, 0 if residual else -7)

        def forward(self, x, area, prior):
            logits = self.encoder(x)
            if residual:
                logits = logits + torch.logit(prior)
            return (area * logits.sigmoid()).clamp_min(1e-6)

    return CountModel()


def count_loss(torch, mu, y, dispersion):
    if dispersion:
        return (y + dispersion) * torch.log1p(mu / dispersion) - y * mu.log()
    return mu - y * mu.log()


def deviance(y, pred):
    return float(mean_poisson_deviance(y, np.maximum(pred, 0.02)))


def fit(recipe, data, year, area, torch, device, stop=None):
    rows, x, y, exposure, prior, seasonal = data
    train = rows.target_end.dt.year.to_numpy() < year
    valid = rows.input_start.dt.year.to_numpy() == year
    observed = exposure >= MIN_COVERAGE
    residual, dispersion = RECIPES[recipe]
    recent = recipe.endswith("_recent")
    if recent:
        train &= rows.input_start.dt.year.to_numpy() >= 2021
    train_cells = observed & train[:, None]
    norm = normalization(x[train_cells])
    cells = np.broadcast_to(area, y.shape)

    def data_tensors(which):
        area_flat = cells[which].ravel()
        features = standardized(x[which], *norm)
        offset = raw_prior(prior[which], seasonal[which], cells[which]).ravel()
        return tuple(torch.as_tensor(v, device=device) for v in (features.reshape(-1, features.shape[-1]), area_flat, offset))

    a = data_tensors(train_cells)
    b = data_tensors(valid)
    yy = torch.as_tensor(y[train_cells], device=device)
    coverage = torch.as_tensor(exposure[train_cells], device=device)
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = network(torch, a[0].shape[-1], residual).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0002)
    scores = []
    epochs = EPOCHS if stop is None else stop
    valid_cells = observed[valid] if stop is None else None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(len(yy)), device=device)
        for ids in order.split(512):
            mu = model(*(v[ids] for v in a)) * coverage[ids]
            loss = count_loss(torch, mu.clamp_min(1e-6), yy[ids], dispersion).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        lr.step()
        if stop is not None and epoch < stop:
            continue
        model.eval()
        with torch.inference_mode():
            parts = zip(*(v.split(2048) for v in b), strict=True)
            p = torch.cat([model(*batch) for batch in parts]).cpu().numpy().reshape(y[valid].shape)
        if stop is None:
            scores.append(deviance(y[valid][valid_cells], p[valid_cells]))
    return np.array(scores), p, model, norm


def evaluate(y, pred, coverage, codes, names):
    known = coverage >= MIN_COVERAGE
    report = {}
    for i, name in enumerate(("Kalimantan", *names)):
        use = known if i == 0 else known & (codes == i)
        yt, yp = y[use], pred[use]
        actual = np.where(use, y, 0).sum(axis=1)
        totals = np.where(use, pred, 0).sum(axis=1)
        report[name] = dict(poisson_deviance=deviance(yt, yp), zone_mae=float(np.abs(yt - yp).mean()),
                            total_mae_per_window=float(np.abs(actual - totals).mean()),
                            wape=float(np.abs(yt - yp).sum() / yt.sum()),
                            actual_total=int(yt.sum()), predicted_total=float(yp.sum()), zones_periods=int(use.sum()))
    return report


def draw_map(folder, grid, row, zones, area, labels, prediction, coverage):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    known = coverage >= MIN_COVERAGE
    actual = np.where(known, labels * 1000 / area, np.nan)
    expected = prediction * 1000 / area
    max_rate = max(1., float(np.nanmax(actual)), float(expected.max()))
    west, south, east, north = array_bounds(*grid.shape, grid.transform)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, values, title in zip(axes, (expected, actual), ("Forecast: detections per 1,000 cells", "Observed: MODIS detections per 1,000 cells"), strict=True):
        rate = np.r_[np.nan, values][zones]
        ax.imshow(np.ma.masked_where(zones == 0, zones), cmap=matplotlib.colors.ListedColormap(["#dedbcc"]),
                  vmin=0, vmax=1, extent=(west, east, south, north), interpolation="nearest")
        img = ax.imshow(np.ma.masked_invalid(np.where(rate > 0, rate, np.nan)), cmap="YlOrBr", norm=LogNorm(0.5, max_rate),
                        extent=(west, east, south, north), interpolation="nearest")
        ax.set(title=title, xlabel="Longitude (°E)", facecolor="#e9f1f5")
    axes[0].set_ylabel("Latitude (°)")
    fig.colorbar(img, ax=axes, orientation="horizontal", shrink=0.55, label="Density across each zone, not fire perimeter")
    fig.suptitle(f"Kalimantan · target [{row.target_start:%Y-%m-%d}, {row.target_end:%Y-%m-%d})\n"
                 f"Same sufficiently observed zones: {prediction[known].sum():,.0f} forecast · {labels[known].sum():,.0f} detected")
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
    data = prepare(rows, grid, region, rr, cc, codes, zones, area)
    eligible, _, y, coverage, persistence, seasonal = data
    valid = [(eligible.input_start.dt.year.to_numpy() == year)[:, None] & (coverage >= MIN_COVERAGE)
             for year in VALIDATION_YEARS]
    base_dev = np.array([deviance(y[use], persistence[use]) for use in valid])
    trials = {}
    print(f"Device {device}; validation persistence deviance {base_dev.tolist()}", flush=True)
    for recipe in RECIPES:
        dev = np.stack([fit(recipe, data, year, area, torch, device)[0] for year in VALIDATION_YEARS])
        ratio = (dev / base_dev[:, None]).mean(axis=0)
        best = int(ratio.argmin())
        trials[recipe] = dict(epoch=best + 1, mean_relative_deviance=float(ratio[best]),
                              fold_deviance=dev[:, best].tolist())
        print(recipe, trials[recipe], flush=True)
    selected = min(trials, key=lambda name: trials[name]["mean_relative_deviance"])
    # Fit final model through 2025 only after choosing recipe and epoch by chronological validation.
    _, prediction, model, norm = fit(selected, data, 2026, area, torch, device, stop=trials[selected]["epoch"])
    which = eligible.split.to_numpy() == "test"
    folder = REPORTS / NAME
    folder.mkdir(parents=True, exist_ok=True)
    test = eligible.loc[which]
    outputs = {"model": prediction, "persistence": persistence[which], "seasonal": seasonal[which]}
    report = dict(selected=selected, epoch=trials[selected]["epoch"], validation_years=VALIDATION_YEARS,
                  validation=trials, test_windows=len(test), coverage_cutoff=MIN_COVERAGE,
                  test={k: evaluate(y[which], p, coverage[which], codes, names) for k, p in outputs.items()})
    save_raster(folder / "zones.tif", grid, grid.transform, zones, 0, {"patch_pixels": str(PATCH)})
    table = []
    for i, row in enumerate(test.itertuples(index=False)):
        supp = coverage[which][i]
        truth = y[which][i]
        tags = dict(input_end=row.input_end.date().isoformat(), target_end_exclusive=row.target_end.date().isoformat(),
                    units="expected detection pixels per 1000 zone cells", patch_pixels=str(PATCH))
        density = np.r_[np.float32(-9999), prediction[i] * 1000 / area][zones]
        save_raster(folder / f"density_{row.input_end:%Y%m%d}.tif", grid, grid.transform, density, -9999, tags)
        table.append(pd.DataFrame(dict(input_end=row.input_end.date(), target_end_exclusive=row.target_end.date(),
                                       zone_id=np.arange(1, len(area) + 1), grid_row=rr, grid_col=cc,
                                       province=np.asarray(names)[codes - 1], zone_pixels=area.astype(int),
                                       target_coverage=supp, observed_count=truth.astype(int),
                                       expected_count=prediction[i], persistence_count=persistence[which][i])))
        if row.date == args.sample:
            draw_map(folder, grid, row, zones, area, truth, prediction[i], supp)
    pd.concat(table, ignore_index=True).to_csv(folder / "zone_forecasts.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), width=2 * len(norm[0]), recipe=selected,
                    norm=[torch.from_numpy(a) for a in norm]), models / "model.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
