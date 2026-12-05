"""Train logistic regression and LightGBM on the shared 32×32 wildfire patch benchmark."""

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from scipy.ndimage import convolve, maximum_filter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from patch_cnn import CHANNELS, PATCH, export_maps, f1_threshold, metrics, patch_labels, prepare, tiles
from wildfire import RAW, REFERENCE_END, REPORTS, Grid, load_manifest, slot

MODELS = ("logistic", "lightgbm")


def historical_rates(raw, grid, rows, inside, active):
    history = rows.loc[rows.target_end <= REFERENCE_END]
    positive = np.zeros((23, active.sum()), dtype=np.float32)
    observed = np.zeros_like(positive)
    for row in history.itertuples(index=False):
        mask = grid.read(raw / row.mask, 1, labels=True)
        labels = patch_labels(tiles(mask, 255)[active], inside)
        s = slot(row.input_start)
        positive[s] += labels == 1
        observed[s] += labels >= 0
    # Beta smoothing avoids confident zero rates for rare or incompletely observed patches.
    annual = (positive.sum(axis=0) + 1) / (observed.sum(axis=0) + 2)
    seasonal = (convolve(positive, np.ones((3, 1)), mode="constant") + 1) / (
        convolve(observed, np.ones((3, 1)), mode="constant") + 2)
    return annual, seasonal


def spatial_context(recent, active):
    grid = np.zeros(active.shape, dtype=np.float32)
    grid[active] = recent
    kernel = np.ones((3, 3), dtype=np.float32)
    count = convolve(active.astype(np.float32), kernel, mode="constant")[active]
    return (convolve(grid, kernel, mode="constant")[active] / count,
            maximum_filter(grid, size=3, mode="constant")[active])


def spatial_features(dataset, active, history):
    group, x, _, recent = dataset
    annual, seasonal = history
    rr, cc = np.nonzero(active)
    windows = []
    for i, row in enumerate(group.itertuples(index=False)):
        raster = x[i, :, :-2].reshape(len(rr), len(CHANNELS) - 2, -1)
        valid = np.count_nonzero(raster, axis=-1)
        n = np.maximum(valid, 1)
        mean = raster.sum(axis=-1, dtype=np.float32) / n
        pixels = raster.astype(np.float32)
        variance = np.square(pixels, out=pixels).sum(axis=-1) / n - mean**2
        land = x[i, :, -1]
        area = x[i, :, -2].sum(axis=(-2, -1), dtype=np.float32) / 255
        cover = np.column_stack([(land == j).sum(axis=(-2, -1)) / area for j in range(1, 18)])
        near, peak = spatial_context(recent[i], active)
        rate = np.full_like(annual, np.average(recent[i], weights=area))
        windows.append(np.column_stack((mean, np.sqrt(variance.clip(min=0)), raster.max(axis=-1),
                                        valid / area[:, None], cover, area, rr, cc, annual,
                                        seasonal[slot(row.input_start)], recent[i], near, peak, rate)))
    return np.asarray(windows, dtype=np.float32)


def fit_booster(x, y, xv, yv):
    use, check = y >= 0, yv >= 0
    train = lgb.Dataset(x[use], label=y[use])
    val = lgb.Dataset(xv[check], label=yv[check], reference=train)
    return lgb.train({"objective": "binary", "metric": "average_precision", "learning_rate": 0.035,
                      "num_leaves": 15, "min_data_in_leaf": 120, "feature_fraction": 0.7,
                      "lambda_l2": 2, "num_threads": 6, "verbosity": -1, "seed": 917},
                     train, num_boost_round=600, valid_sets=[val],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def predict_booster(model, x):
    return model.predict(x.reshape(-1, x.shape[-1]), num_threads=6).reshape(x.shape[:2])


def predict_logistic(model, x):
    return model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])


def macro_ap(y, scores):
    per_window = []
    for truth, prediction in zip(y, scores, strict=True):
        if (truth == 1).any():
            valid = truth >= 0
            per_window.append(average_precision_score(truth[valid], prediction[valid]))
    return float(np.mean(per_window))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Train only this model (default: both)")
    parser.add_argument("--sample", default="20260728", help="Test input start date for the example PNG")
    args = parser.parse_args()

    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Example date must be a test window input start in the dataset")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    inside = inside[active]
    datasets = prepare(RAW, rows, grid, region, inside, active)
    y = datasets["train"][2]
    yv, val_baseline = datasets["val"][2:]
    group = datasets["test"][0]
    test_y, baseline = datasets["test"][2:]
    history = historical_rates(RAW, grid, rows, inside, active)
    features = {}
    for split in ("train", "val", "test"):
        features[split] = spatial_features(datasets.pop(split), active, history)

    for name in (args.model,) if args.model else MODELS:
        print(f"Fitting {name}", flush=True)
        output = f"patch_{name}"
        models = Path("artifacts/models") / output
        models.mkdir(parents=True, exist_ok=True)
        summary = dict(model=name, patch_size=PATCH)
        if name == "logistic":
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(max_iter=1000))
            use = y >= 0
            model.fit(features["train"][use], y[use])
            joblib.dump(model, models / "model.joblib")
            predict = predict_logistic
        else:
            model = fit_booster(features["train"], y, features["val"], yv)
            model.save_model(models / "model.txt")
            summary["booster_iteration"] = model.best_iteration
            predict = predict_booster

        val_scores = predict(model, features["val"])
        threshold = f1_threshold(yv, val_scores)
        test_scores = predict(model, features["test"])
        summary["validation_f1_threshold"] = threshold
        for split, truth, scores, prior in (("val", yv, val_scores, val_baseline),
                                            ("test", test_y, test_scores, baseline)):
            result = metrics(truth, scores, prior, threshold)
            result["mean_window_ap_positive_windows"] = macro_ap(truth, scores)
            summary[split] = result
        folder = export_maps(REPORTS, grid, active, group, test_y, test_scores, threshold, args.sample,
                             name=output)
        (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        np.savez(models / "historical_rates.npz", annual=history[0], seasonal=history[1])
        (models / "threshold.json").write_text(json.dumps(dict(threshold=threshold), indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
