"""Explore and build pixel features from the Kalimantan wildfire GeoTIFFs."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
REPORTS = Path("artifacts/reports")
HORIZON = pd.Timedelta(days=16)
MAIN = ("ndvi", "lst", "et", "pet")
AUX = ("chirps", "soil_moisture", "land_cover", "peatland", "burned_area")
DATES = ("input_start", "input_end", "target_start", "target_end")
REFERENCE_END = pd.Timestamp("2021-01-01")
NEGATIVE_RATE = 0.02
FEATURES = (*MAIN, *AUX, "vci", "tsi_heat", "vhi", "evaporative_stress", "water_balance",
            "rain_32d", "soil_change", "history_fire", "previous_fire", "recent_fire",
            "season_sin", "season_cos")


def validate_windows(rows):
    dates = rows[list(DATES)]
    end_year = (rows.target_end - pd.Timedelta(days=1)).dt.year
    expected_split = np.select(
        [rows.input_start.dt.year <= 2024, rows.input_start.dt.year == 2025],
        ["train", "val"], default="test",
    )
    target_split = np.select([end_year <= 2024, end_year == 2025],
                             ["train", "val"], default="test")
    valid = (
        dates.notna().all(axis=1)
        & (rows.input_end - rows.input_start == HORIZON)
        & (rows.input_end == rows.target_start)
        & (rows.target_end - rows.target_start == HORIZON)
        & (rows.date == rows.input_start.dt.strftime("%Y%m%d"))
        & (target_split == expected_split)
        & (rows.split == expected_split)
    )
    if rows.date.duplicated().any() or not valid.all():
        raise ValueError(f"Duplicate date or invalid observation/target windows: {rows.loc[~valid, 'date'].tolist()}")


def load_manifest(raw):
    metadata = raw / "metadata"
    main = pd.concat([pd.read_csv(p, dtype={"date": str}, parse_dates=list(DATES))
                      for p in sorted(metadata.glob("main_*.csv"))], ignore_index=True)
    aux = pd.concat([pd.read_csv(p, dtype={"date": str}, parse_dates=[*DATES[:2], "burn_history_end"])
                     for p in sorted(metadata.glob("additional_*.csv"))], ignore_index=True)
    validate_windows(main)
    shared = ["date", *DATES[:2], "split"]
    rows = main.merge(aux[[*shared, "original_image", "original_mask", *AUX,
                          "land_cover_year", "burn_history_end"]], how="left", on=shared,
                      validate="one_to_one", indicator=True)
    valid = (
        (rows._merge == "both") & (rows.image == rows.original_image)
        & (rows["mask"] == rows.original_mask) & rows[list(AUX)].notna().all(axis=1)
        & (rows.land_cover_year < rows.input_start.dt.year)
        & (rows.burn_history_end <= rows.input_start.dt.to_period("M").dt.start_time - pd.DateOffset(months=1))
    )
    if not valid.all():
        raise ValueError(f"Missing, misaligned or nonhistorical auxiliary rows: {rows.loc[~valid, 'date'].tolist()}")
    return rows.sort_values("input_start").reset_index(drop=True)


@dataclass(frozen=True)
class Grid:
    shape: tuple
    crs: object
    transform: object

    @classmethod
    def from_image(cls, path):
        with rasterio.open(path) as src:
            if src.crs is None or src.crs.to_epsg() != 4326:
                raise ValueError(f"Expected EPSG:4326: {path}")
            return cls(src.shape, src.crs, src.transform)

    def region(self, raw):
        boundary = json.loads((raw / "boundary/kalimantan.geojson").read_text())
        return geometry_mask([part["geometry"] for part in boundary["features"]], self.shape,
                             self.transform, invert=True)

    @lru_cache(maxsize=12)
    def _read_static(self, path):
        return self.read(path, 1)[0]

    def read(self, path, count, *, labels=False):
        with rasterio.open(path) as src:
            if (src.shape, src.crs, src.transform, src.count) != (self.shape, self.crs, self.transform, count):
                raise ValueError(f"Unexpected raster registration or band count: {path}")
            if labels:
                values = src.read(1)
                if values.dtype != np.uint8 or src.nodata != 255 or np.any((values > 1) & (values != 255)):
                    raise ValueError(f"Expected uint8 fire labels 0, 1 or 255: {path}")
                return values
            values = src.read(out_dtype="float32", masked=True).filled(np.nan)
        values[~np.isfinite(values)] = np.nan
        return values


def inputs(raw, grid, row):
    bands = dict(zip(MAIN, grid.read(raw / row.image, len(MAIN)), strict=True))
    for name in AUX:
        path = raw / getattr(row, name)
        bands[name] = (grid.read(path, 1)[0] if name in ("chirps", "soil_moisture")
                       else grid._read_static(path))
    return bands


def run_eda(raw, reports, rows, grid):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    region = grid.region(raw)
    dates, distributions = [], []
    for row in rows.itertuples(index=False):
        bands = inputs(raw, grid, row)
        labels = grid.read(raw / row.mask, 1, labels=True)[region]
        counts = np.bincount(labels, minlength=256)
        dates.append(dict(date=row.date, split=row.split, input_start=row.input_start,
                          input_end=row.input_end, target_start=row.target_start, target_end=row.target_end,
                          positive=counts[1], negative=counts[0], unknown=counts[255]))
        for name, raster in bands.items():
            values = raster[region]
            observed = values[np.isfinite(values)]
            pct = np.percentile(observed, [0, 1, 50, 99, 100]) if observed.size else [np.nan] * 5
            distributions.append(dict(date=row.date, split=row.split, feature=name,
                                      missing=1 - observed.size / values.size,
                                      **dict(zip(("min", "p01", "p50", "p99", "max"), pct, strict=True))))
    labels = pd.DataFrame(dates)
    bands = pd.DataFrame(distributions)
    reports.mkdir(parents=True, exist_ok=True)
    labels.to_csv(reports / "eda_windows.csv", index=False)
    bands.to_csv(reports / "eda_bands.csv", index=False)
    summary = labels.groupby("split", sort=False).agg(windows=("date", "size"), positive=("positive", "sum"),
                                                       negative=("negative", "sum"), unknown=("unknown", "sum"))
    summary["prevalence"] = summary.positive / (summary.positive + summary.negative)
    summary["unknown_fraction"] = summary.unknown / (summary.positive + summary.negative + summary.unknown)
    print(f"Grid {grid.shape}, {grid.crs}, {region.sum():,} study-area cells")
    print(summary.to_string())
    print(bands.groupby("feature").agg(missing=("missing", "mean"), min=("min", "min"),
                                      median_window_p50=("p50", "median"), max=("max", "max")).to_string())
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(labels.target_start, labels.positive)
    axes[0].set(ylabel="Fire-positive cells", title="MOD14A1 positives by 16-day target window", yscale="symlog")
    missing = bands.pivot(index="date", columns="feature", values="missing").sort_index()
    image = axes[1].imshow(missing.T, aspect="auto", vmin=0, vmax=1, cmap="magma")
    axes[1].set_yticks(range(len(missing.columns)), missing.columns)
    years = np.flatnonzero(labels.date.str[:4].ne(labels.date.str[:4].shift()))
    axes[1].set_xticks(years, labels.date.str[:4].iloc[years], rotation=45)
    axes[1].set_title("Missing input fraction inside study area")
    fig.colorbar(image, ax=axes[1], label="Missing fraction")
    fig.savefig(reports / "eda.png", dpi=150)
    plt.close(fig)


def slot(start):
    return (start.day_of_year - 1) // 16


def neighborhood_rate(positive, observed):
    numerator = uniform_filter(positive.astype(np.float32), size=5, mode="constant")
    denominator = uniform_filter(observed.astype(np.float32), size=5, mode="constant")
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def fit_reference(raw, grid, rows, region):
    # Hold the reference fixed before the first model-training window.
    history = rows.loc[rows.target_end <= REFERENCE_END]
    if history.empty:
        raise ValueError("No pre-2021 windows for the climatology")
    stats = np.full((23, 2, 2, region.sum()), np.nan, dtype=np.float32)
    counts = np.zeros((23, 2, region.sum()), dtype=np.uint8)
    fires = np.zeros(grid.shape, dtype=np.uint16)
    observed = np.zeros_like(fires)
    for row in history.itertuples(index=False):
        bands = grid.read(raw / row.image, len(MAIN))[:2, region]
        valid = np.isfinite(bands)
        s = slot(row.input_start)
        for neighbor in range(max(0, s - 1), min(len(stats), s + 2)):
            low, high = stats[neighbor]
            np.fmin(low, bands, out=low)
            np.fmax(high, bands, out=high)
            counts[neighbor] += valid
        labels = grid.read(raw / row.mask, 1, labels=True)
        fires += (labels == 1) & region
        observed += (labels != 255) & region
    stats[:, 0][counts < 6] = np.nan
    return dict(stats=stats, history_fire=neighborhood_rate(fires, observed)[region])


def condition(values, low, high, minimum_range):
    spread = high - low
    ratio = np.divide(values - low, spread, out=np.full_like(values, np.nan), where=spread >= minimum_range)
    return np.clip(100 * ratio, 0, 100)


def period_index(rows):
    return {(row.target_start, row.target_end): row for row in rows.itertuples(index=False)}


def make_features(raw, grid, row, previous, region, reference):
    # Only the previous row's target can be a feature, and only if it is this row's input period.
    prior = previous.get((row.input_start, row.input_end))
    data = {name: a[region] for name, a in inputs(raw, grid, row).items()}
    low, high = reference["stats"][slot(row.input_start)]
    data["vci"] = condition(data["ndvi"], low[0], high[0], 0.02)
    data["tsi_heat"] = condition(data["lst"], low[1], high[1], 1)
    data["vhi"] = (data["vci"] + 100 - data["tsi_heat"]) / 2
    et, pet = data["et"], data["pet"]
    ratio = np.divide(et, pet, out=np.full_like(et, np.nan), where=pet > 0)
    data["evaporative_stress"] = 1 - np.clip(ratio, 0, 1)
    data["water_balance"] = data["chirps"] - pet
    data["history_fire"] = reference["history_fire"]
    for name in ("rain_32d", "soil_change", "previous_fire", "recent_fire"):
        data[name] = np.full_like(et, np.nan)
    if prior is not None:
        data["rain_32d"] = data["chirps"] + grid.read(raw / prior.chirps, 1)[0, region]
        data["soil_change"] = data["soil_moisture"] - grid.read(raw / prior.soil_moisture, 1)[0, region]
        labels = grid.read(raw / prior.mask, 1, labels=True)
        data["recent_fire"] = neighborhood_rate((labels == 1) & region, (labels != 255) & region)[region]
        observed = labels[region]
        data["previous_fire"] = np.where(observed == 255, np.float32(np.nan), observed)
    phase = 2 * np.pi * (row.input_end.day_of_year - 1) / 365.25
    data["season_sin"] = np.full_like(et, np.sin(phase))
    data["season_cos"] = np.full_like(et, np.cos(phase))
    return data


def preprocess(raw, output, rows, grid):
    region = grid.region(raw)
    output.mkdir(parents=True, exist_ok=True)
    reference = fit_reference(raw, grid, rows, region)
    np.savez(output / "reference.npz", **reference)
    by_period = period_index(rows)
    eligible = rows.loc[rows.input_start >= REFERENCE_END]
    for row in eligible.itertuples(index=False):
        data = make_features(raw, grid, row, by_period, region, reference)
        labels = grid.read(raw / row.mask, 1, labels=True)[region]
        keep = labels != 255
        if row.split == "train":
            keep &= (labels == 1) | (np.random.default_rng(int(row.date)).random(labels.size) < NEGATIVE_RATE)
        table = pd.DataFrame({name: data[name][keep] for name in FEATURES})
        table["fire"] = labels[keep]
        folder = output / row.split
        folder.mkdir(exist_ok=True)
        table.to_parquet(folder / f"{row.date}.parquet", index=False)
    print("Prepared windows:", eligible.groupby("split", sort=False).size().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("eda", "preprocess"))
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    args = parser.parse_args()
    rows = load_manifest(args.raw)
    grid = Grid.from_image(args.raw / rows.image.iloc[0])
    if args.command == "eda":
        run_eda(args.raw, args.reports, rows, grid)
    else:
        preprocess(args.raw, args.processed, rows, grid)


if __name__ == "__main__":
    main()
