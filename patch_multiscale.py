"""Compare local and neighborhood CNN fusion on the original 16-day patch benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from patch_cnn import CHANNELS, PATCH, export_maps, f1_threshold, metrics, prepare, tiles
from patch_experiment import macro_ap
from patch_single import context_builder, embedded_network, standardized
from wildfire import RAW, REPORTS, Grid, load_manifest

NAME = "patch_multiscale"
BANDS = tuple(CHANNELS.index(name) for name in (
    "ndvi", "lst", "chirps", "soil_moisture", "vci", "tsi_heat", "evaporative_stress",
    "peatland", "burned_area", "history_fire", "previous_fire", "recent_fire",
))
IMAGE_WIDTH = 2 * len(BANDS) + 18
RECIPES = ("local", "neighborhood", "neighborhood_rank")


def subcells(image):
    """Pool each 4×4 subcell, retaining valid fraction separately from conditional mean."""
    def pool(values):
        return F.avg_pool2d(values.float(), 4, stride=4)

    values = image[:, BANDS]
    cover = pool(values != 0)
    mean = pool(values) / cover.clamp_min(1 / 16) / 255
    land = image[:, -1:]
    classes = torch.arange(1, 18, device=image.device).view(1, -1, 1, 1)
    return torch.cat((mean, cover, pool(image[:, -2:-1] != 0), pool(land == classes)), dim=1)


class PatchModel(nn.Module):
    def __init__(self, context_width, active, recipe):
        super().__init__()
        self.context = embedded_network(torch, context_width, "periodic", None)
        self.image = nn.Sequential(nn.Conv2d(IMAGE_WIDTH, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(96 + 48, 96), nn.LayerNorm(96), nn.SiLU(),
                                    nn.Dropout(0.15), nn.Linear(96, 96))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        if recipe != "local":
            self.register_buffer("active", torch.as_tensor(active))
            self.neighborhood = nn.Sequential(nn.Conv2d(97, 24, 1), nn.SiLU(),
                                              nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                              nn.Conv2d(24, 16, 3, padding=2, dilation=2), nn.SiLU(),
                                              nn.Conv2d(16, 1, 1))
            nn.init.zeros_(self.neighborhood[-1].weight)
            nn.init.zeros_(self.neighborhood[-1].bias)
        else:
            self.neighborhood = None

    def forward(self, context, image):
        windows, patches = context.shape[:2]
        local = self.image(image.flatten(0, 1))
        context = self.context.encode(context.flatten(0, 1))
        image_features = torch.cat((local.mean((-2, -1)), local.amax((-2, -1))), dim=-1)
        fused = context + self.fusion(torch.cat((context, image_features), dim=-1))
        logits = self.context.head(fused).view(windows, patches)
        if self.neighborhood is not None:
            dense = fused.new_zeros((windows, 97, *self.active.shape))
            dense[:, :96, self.active] = fused.view(windows, patches, 96).transpose(1, 2)
            dense[:, 96, self.active] = 1
            logits = logits + self.neighborhood(dense)[:, 0, self.active]
        return logits


def image_features(raster, device):
    result = torch.empty((*raster.shape[:2], IMAGE_WIDTH, PATCH // 4, PATCH // 4), dtype=torch.float16)
    for i, image in enumerate(raster):
        result[i] = subcells(torch.from_numpy(image).to(device)).cpu()
    return result.to(device)


def window_rank(logits, labels):
    """Penalize ranking a known negative above a positive in the same forecast window."""
    pairs = (labels[:, :, None] == 1) & (labels[:, None, :] == 0)
    return (F.softplus(logits[:, None, :] - logits[:, :, None]) * pairs).sum() / pairs.sum().clamp_min(1)


@torch.inference_mode()
def predict(model, features, images):
    model.eval()
    return torch.cat([model(x, z.float()).sigmoid()
                      for x, z in zip(features.split(2), images.split(2), strict=True)]).cpu().numpy()


def fit(recipe, active, features, images, y, recent, fit_rows, val_rows):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = PatchModel(features.shape[-1], active, recipe).to(features.device)
    train_y = y[fit_rows]
    weight = torch.tensor(np.sqrt((train_y == 0).sum() / (train_y == 1).sum()),
                          device=features.device, dtype=torch.float32)
    targets = torch.from_numpy(y).to(features.device)
    xf, zf = features[val_rows], images[val_rows]
    val_y = y[val_rows]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = None
    for epoch in range(1, 17):
        model.train()
        order = rng.permutation(fit_rows)
        for ids in np.array_split(order, (len(order) + 1) // 2):
            labels = targets[ids]
            known = labels >= 0
            logits = model(features[ids], images[ids].float())
            loss = F.binary_cross_entropy_with_logits(logits[known], labels[known].float(), pos_weight=weight)
            if recipe == "neighborhood_rank":
                loss = loss + 0.2 * window_rank(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        scores = predict(model, xf, zf)
        threshold = f1_threshold(val_y, scores)
        result = metrics(val_y, scores, recent[val_rows], threshold)
        objective = (result["average_precision"] + result["f1"]) / 2
        print(f"{recipe} epoch={epoch:02d} AP={result['average_precision']:.5f} F1={result['f1']:.5f}", flush=True)
        if best is None or objective > best["objective"]:
            best = dict(epoch=epoch, objective=objective, threshold=threshold, metrics=result,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if epoch - best["epoch"] >= 5:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start for the example PNG")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Example date must be a test input start in the dataset")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    datasets = prepare(RAW, rows, grid, region, inside[active], active)
    context = context_builder(RAW, rows, grid, inside[active], active, datasets)
    train, val, test = (datasets[split] for split in ("train", "val", "test"))
    values = np.concatenate((context("train"), context("val")))
    images = torch.cat((image_features(train[1], device), image_features(val[1], device)))
    y, recent = np.concatenate((train[2], val[2])), np.concatenate((train[3], val[3]))
    years = np.concatenate((train[0].input_start.dt.year, val[0].input_start.dt.year))
    trials = {recipe: {} for recipe in RECIPES}
    target_ends = np.concatenate((train[0].target_end.to_numpy(), val[0].target_end.to_numpy()))
    for year in (2024, 2025):
        cutoff = np.datetime64(pd.Timestamp(year=year, month=1, day=1))
        next_year = np.datetime64(pd.Timestamp(year=year + 1, month=1, day=1))
        fit_rows = np.flatnonzero((years < year) & (target_ends <= cutoff))
        val_rows = np.flatnonzero((years == year) & (target_ends <= next_year))
        mean = np.nanmean(values[fit_rows], axis=(0, 1))
        scale = np.maximum(np.nanstd(values[fit_rows], axis=(0, 1)), 1e-5)
        features = torch.from_numpy(standardized(values, mean, scale)).to(device)
        print(f"Validation {year}: {len(fit_rows)} training, {len(val_rows)} validation windows", flush=True)
        for recipe in RECIPES:
            trials[recipe][year] = fit(recipe, active, features, images, y, recent, fit_rows, val_rows)
    selected = max(trials, key=lambda name: np.mean([fold["objective"] for fold in trials[name].values()]))
    final = trials[selected][2025]
    threshold = final["threshold"]
    print(f"Selected {selected} epoch={final['epoch']} threshold={threshold:.6f}", flush=True)
    model = PatchModel(features.shape[-1], active, selected).to(device)
    model.load_state_dict(final["state"])
    group, raster, test_y, baseline = test
    test_features = torch.from_numpy(standardized(context("test"), mean, scale)).to(device)
    scores = predict(model, test_features, image_features(raster, device))
    assert scores.shape == test_y.shape and np.isfinite(scores).all()
    report = dict(selected=selected, patch_size=PATCH, validation_f1_threshold=threshold,
                  trials={name: {year: {k: v for k, v in fold.items() if k != "state"}
                                 for year, fold in folds.items()} for name, folds in trials.items()},
                  test=metrics(test_y, scores, baseline, threshold))
    report["test"]["mean_window_ap_positive_windows"] = macro_ap(test_y, scores)
    folder = export_maps(REPORTS, grid, active, group, test_y, scores, threshold, args.sample, name=NAME)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=final["state"], recipe=selected, context_size=features.shape[-1], threshold=threshold,
                    active=torch.from_numpy(active), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)),
               models / "model.pt")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
