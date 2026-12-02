"""Compare patch CNNs, a spatial-feature booster, and blends using validation only."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.ndimage import convolve, maximum_filter
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from patch_cnn import (CHANNELS, PATCH, export_maps, f1_threshold, fit_cnn, metrics, patch_labels,
                       prepare, score, tiles)
from wildfire import RAW, REFERENCE_END, REPORTS, Grid, load_manifest, slot

NAME = "patch_experiment"
CNN_NAMES = ("cnn", "multiscale_cnn")
CANDIDATES = {
    "cnn": {"cnn": 1},
    "multiscale_cnn": {"multiscale_cnn": 1},
    "spatial_boost": {"spatial_boost": 1},
    "cnn_context_blend": {"cnn": 0.5, "spatial_boost": 0.5},
    "multiscale_context_blend": {"multiscale_cnn": 0.5, "spatial_boost": 0.5},
    "all_blend": {"cnn": 0.25, "multiscale_cnn": 0.25, "spatial_boost": 0.5},
}


def multiscale_cnn(nn, torch):
    def conv(source, dest, stride=1):
        return nn.Sequential(nn.Conv2d(source, dest, 3, stride=stride, padding=1, bias=False),
                             nn.BatchNorm2d(dest), nn.SiLU())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = conv(len(CHANNELS) + 16, 24, 2)
            self.local = conv(24, 24)
            self.middle = nn.Sequential(conv(24, 40, 2), conv(40, 40))
            self.deep = conv(40, 64, 2)
            self.head = nn.Sequential(nn.Linear(2 * (24 + 40 + 64), 64), nn.LayerNorm(64),
                                      nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))

        def forward(self, x):
            a = self.stem(x)
            a = a + self.local(a)
            b = self.middle(a)
            c = self.deep(b)
            summaries = [p for t in (a, b, c) for p in (t.mean(dim=(2, 3)), t.amax(dim=(2, 3)))]
            return self.head(torch.cat(summaries, dim=1)).squeeze(1)

    return Model()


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


def blend(predictions, weights):
    if len(weights) == 1:
        return predictions[next(iter(weights))]
    return expit(sum(w * logit(np.clip(predictions[name], 1e-6, 1 - 1e-6)) for name, w in weights.items()))


def macro_ap(y, scores):
    per_window = []
    for truth, prediction in zip(y, scores, strict=True):
        if (truth == 1).any():
            valid = truth >= 0
            per_window.append(average_precision_score(truth[valid], prediction[valid]))
    return float(np.mean(per_window))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start date for the example PNG")
    args = parser.parse_args()
    import torch

    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Example date must be a test window input start in the dataset")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    datasets = prepare(RAW, rows, grid, region, inside[active], active)
    y, yv = datasets["train"][2], datasets["val"][2]
    history = historical_rates(RAW, grid, rows, inside[active], active)
    features = {s: spatial_features(datasets[s], active, history) for s in ("train", "val")}
    booster = fit_booster(features["train"], y, features["val"], yv)
    print(f"spatial_boost selected iteration {booster.best_iteration}", flush=True)
    validation = {"spatial_boost": predict_booster(booster, features["val"])}
    del features
    cnns, epochs = {}, {}
    for name, n_epochs, architecture in zip(CNN_NAMES, (12, 20), (None, multiscale_cnn), strict=True):
        print(f"Fitting {name}", flush=True)
        model, epoch, device = fit_cnn(datasets, n_epochs, 128, torch, architecture=architecture)
        cnns[name], epochs[name] = model, epoch
        validation[name] = score(model, datasets["val"][1], torch, device, 128)
    valid = yv >= 0
    ap = {name: float(average_precision_score(yv[valid], blend(validation, w)[valid]))
          for name, w in CANDIDATES.items()}
    selected = max(ap, key=ap.get)
    weights = CANDIDATES[selected]
    val_scores = blend(validation, weights)
    threshold = f1_threshold(yv, val_scores)
    print(f"Validation AP: {ap}; selected {selected}; threshold {threshold:.5f}", flush=True)

    group, test_x, test_y, baseline = datasets["test"]
    test = {n: score(cnns[n], test_x, torch, device, 128) for n in weights if n in cnns}
    if "spatial_boost" in weights:
        test["spatial_boost"] = predict_booster(booster, spatial_features(datasets["test"], active, history))
    test_scores = blend(test, weights)
    val_metrics = metrics(yv, val_scores, datasets["val"][3], threshold)
    test_metrics = metrics(test_y, test_scores, baseline, threshold)
    val_metrics["mean_window_ap_positive_windows"] = macro_ap(yv, val_scores)
    test_metrics["mean_window_ap_positive_windows"] = macro_ap(test_y, test_scores)
    summary = dict(selected=selected, blend_weights=weights, validation_candidate_ap=ap, cnn_epochs=epochs,
                   booster_iteration=booster.best_iteration, validation_f1_threshold=threshold,
                   patch_size=PATCH, val=val_metrics, test=test_metrics)
    folder = export_maps(REPORTS, grid, active, group, test_y, test_scores, threshold, args.sample, name=NAME)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    for n in weights:
        if n in cnns:
            torch.save(cnns[n].state_dict(), models / f"{n}.pt")
        else:
            booster.save_model(models / f"{n}.txt")
            np.savez(models / "historical_rates.npz", annual=history[0], seasonal=history[1])
    (models / "selection.json").write_text(json.dumps(dict(selected=selected, weights=weights,
                                                          threshold=threshold), indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
