"""Train, evaluate and map 16-day wildfire risk on the original Kalimantan grid."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from wildfire import (FEATURES, NEGATIVE_RATE, PROCESSED, RAW, REFERENCE_END, REPORTS,
                      Grid, load_manifest, make_features, period_index)

MODELS = Path("artifacts/models")
VAL_NEGATIVE_RATE = 0.05
CANDIDATES = {"full": FEATURES, "without_recent_fire": tuple(
    name for name in FEATURES if name not in ("previous_fire", "recent_fire")
)}
BASELINES = ("prevalence", "historical_fire", "recent_fire", "dry_soil")


def tables(processed, rows, split):
    dates = rows.loc[(rows.split == split) & (rows.input_start >= REFERENCE_END), "date"]
    for date in dates:
        yield date, pd.read_parquet(processed / split / f"{date}.parquet")


def fit(processed, rows, threads):
    train = pd.concat((frame for _, frame in tables(processed, rows, "train")), ignore_index=True)
    validation = []
    for date, frame in tables(processed, rows, "val"):
        keep = (frame.fire == 1) | (np.random.default_rng(int(date)).random(len(frame)) < VAL_NEGATIVE_RATE)
        validation.append(frame.loc[keep])
    val = pd.concat(validation, ignore_index=True)
    val_weight = np.where(val.fire == 1, 1, 1 / VAL_NEGATIVE_RATE)
    population_train_weight = np.where(train.fire == 1, 1, 1 / NEGATIVE_RATE)
    prevalence = float(np.average(train.fire, weights=population_train_weight))
    best = None
    candidates = {}
    for name, features in CANDIDATES.items():
        dtrain = lgb.Dataset(train[list(features)], label=train.fire, categorical_feature=["land_cover"])
        dval = lgb.Dataset(val[list(features)], label=val.fire, weight=val_weight, reference=dtrain)
        model = lgb.train(
            {"objective": "binary", "metric": "average_precision", "learning_rate": 0.06,
             "num_leaves": 31, "min_data_in_leaf": 150, "feature_fraction": 0.9,
             "num_threads": threads, "force_col_wise": True, "verbosity": -1, "seed": 917},
            dtrain, num_boost_round=500, valid_sets=[dval], callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        ap = model.best_score["valid_0"]["average_precision"]
        candidates[name] = {"validation_ap_weighted_sample": ap, "iterations": model.best_iteration}
        print(name, candidates[name], flush=True)
        if best is None or ap > best[0]:
            best = (ap, name, model)
    _, name, model = best
    raw = model.predict(val[model.feature_name()], raw_score=True, num_threads=threads)
    calibration = LogisticRegression(C=1e4).fit(raw.reshape(-1, 1), val.fire, sample_weight=val_weight)
    metadata = {"selected": name, "features": model.feature_name(), "candidates": candidates,
                "calibrated_through": rows.loc[rows.split == "val", "target_end"].max().isoformat(),
                "train_prevalence_estimate": prevalence, "calibration_slope": float(calibration.coef_[0, 0]),
                "calibration_intercept": float(calibration.intercept_[0])}
    return model, metadata


def probability(model, metadata, data, threads):
    raw = model.predict(data, raw_score=True, num_threads=threads)
    return expit(metadata["calibration_intercept"] + metadata["calibration_slope"] * raw)


def top_hits(y, score, fraction):
    count = max(1, int(np.ceil(fraction * len(y))))
    threshold = np.partition(score, len(y) - count)[len(y) - count]
    above = score > threshold
    tied = score == threshold
    return y[above].sum() + (count - above.sum()) * y[tied].mean()


def evaluate(processed, rows, split, model, metadata, threads):
    labels = []
    scores = {name: [] for name in (*BASELINES, "model")}
    hits = {name: np.zeros(2) for name in scores}
    by_window = []
    for date, frame in tables(processed, rows, split):
        y = frame.fire.to_numpy()
        if not y.size:
            continue
        prediction = probability(model, metadata, frame[metadata["features"]], threads).astype(np.float32)
        predictions = {"prevalence": np.full(len(y), metadata["train_prevalence_estimate"], dtype=np.float32),
                       "historical_fire": frame.history_fire.fillna(0).to_numpy(),
                       "recent_fire": frame.recent_fire.fillna(0).to_numpy(),
                       "dry_soil": -frame.soil_moisture.fillna(1).to_numpy(), "model": prediction}
        labels.append(y)
        window = dict(date=date, split=split, observed=len(y), positive=int(y.sum()))
        for name, score in predictions.items():
            scores[name].append(score)
            found = [top_hits(y, score, fraction) for fraction in (0.01, 0.05)]
            hits[name] += found
            if name == "model":
                window["ap"] = average_precision_score(y, score) if y.any() else np.nan
                window["recall_at_1pct"] = found[0] / y.sum() if y.any() else np.nan
        by_window.append(window)
    y = np.concatenate(labels)
    if not (0 < y.sum() < len(y)):
        raise ValueError(f"Expected observed fire and non-fire labels in {split}")
    summary = dict(windows=len(labels), observed=len(y), positive=int(y.sum()), prevalence=float(y.mean()), scores={})
    for name, parts in scores.items():
        p = np.concatenate(parts)
        stats = dict(ap=float(average_precision_score(y, p)), recall_at_1pct=float(hits[name][0] / y.sum()),
                     recall_at_5pct=float(hits[name][1] / y.sum()))
        if name in ("model", "prevalence"):
            stats["brier"] = float(np.mean((p - y) ** 2, dtype=np.float64))
            stats["mean_probability"] = float(p.mean(dtype=np.float64))
        summary["scores"][name] = stats
    print(f"{split}: {summary['positive']:,} fires / {len(y):,} observations", flush=True)
    print(pd.DataFrame(summary["scores"]).T.to_string(), flush=True)
    return summary, by_window


def forecast(raw, processed, reports, rows, row, model, metadata, threads):
    grid = Grid.from_image(raw / row.image)
    region = grid.region(raw)
    with np.load(processed / "reference.npz") as saved:
        reference = dict(saved)
    data = make_features(raw, grid, row, period_index(rows), region, reference)
    probabilities = probability(model, metadata, np.column_stack([data[name] for name in metadata["features"]]),
                                threads)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Forecast probabilities outside [0, 1]")
    risk = np.full(grid.shape, -9999, dtype=np.float32)
    risk[region] = probabilities
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"risk_{row.input_end:%Y%m%d}.tif"
    with rasterio.open(path, "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1,
                       crs=grid.crs, transform=grid.transform, dtype="float32", nodata=-9999,
                       compress="deflate", predictor=3, tiled=True) as dst:
        dst.write(risk, 1)
        dst.set_band_description(1, "probability_of_modis_fire_detection")
        dst.update_tags(input_start=str(row.input_start.date()), input_end=str(row.input_end.date()),
                        target_start_inclusive=str(row.target_start.date()), target_end_exclusive=str(row.target_end.date()))
    print(f"{path}: [{row.target_start.date()}, {row.target_end.date()})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "predict"))
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--input-end", help="Observation cutoff as YYYY-MM-DD; defaults to the latest manifest row")
    args = parser.parse_args()
    rows = load_manifest(args.raw)
    if args.command == "train":
        model, metadata = fit(args.processed, rows, args.threads)
        summaries, windows = {}, []
        for split in ("val", "test"):
            summaries[split], details = evaluate(args.processed, rows, split, model, metadata, args.threads)
            windows.extend(details)
        args.models.mkdir(parents=True, exist_ok=True)
        args.reports.mkdir(parents=True, exist_ok=True)
        model.save_model(args.models / "wildfire.txt")
        (args.models / "wildfire.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (args.reports / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n")
        pd.DataFrame(windows).to_csv(args.reports / "evaluation_windows.csv", index=False)
    else:
        selected = rows if args.input_end is None else rows.loc[rows.input_end == pd.Timestamp(args.input_end)]
        if selected.empty:
            parser.error("No eligible forecast window for that input end date")
        model = lgb.Booster(model_file=str(args.models / "wildfire.txt"))
        metadata = json.loads((args.models / "wildfire.json").read_text())
        if selected.iloc[-1].input_end < pd.Timestamp(metadata["calibrated_through"]):
            parser.error("Observation cutoff predates the last window used to calibrate this model")
        if metadata["features"] != model.feature_name():
            raise ValueError("Model and forecast metadata disagree on feature order")
        forecast(args.raw, args.processed, args.reports, rows, selected.iloc[-1], model, metadata, args.threads)


if __name__ == "__main__":
    main()
