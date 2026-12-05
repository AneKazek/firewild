"""Train a context MLP on 32×32 wildfire patches and cutoff-safe antecedent conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from patch_cnn import PATCH, export_maps, f1_threshold, metrics, prepare, tiles
from patch_experiment import historical_rates, macro_ap, spatial_context, spatial_features
from wildfire import HORIZON, RAW, REFERENCE_END, REPORTS, Grid, load_manifest, slot

NAME = "patch_single"
ARCHITECTURE = "context_mlp"


def trailing(values, start, windows):
    """Return exactly contiguous input periods, with missing periods represented by NaN."""
    missing = np.full_like(values[start], np.nan)
    return np.stack([values.get(start - i * HORIZON, missing) for i in range(windows)])


def patch_mean(values, inside, active):
    values = tiles(values, np.nan)[active]
    known = np.isfinite(values) & inside
    count = known.sum(axis=(-2, -1))
    total = values.sum(axis=(-2, -1), where=known, dtype=np.float32)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count >= inside.sum(axis=(-2, -1)) / 2)


def climate(raw, grid, rows, inside, active, *, reference_end=REFERENCE_END):
    weather = {}
    historical = [[] for _ in range(23)]
    for row in rows.itertuples(index=False):
        current = np.stack([patch_mean(grid.read(raw / getattr(row, name), 1)[0], inside, active)
                            for name in ("chirps", "soil_moisture")])
        weather[row.input_start] = current
        if row.input_end <= reference_end:
            historical[slot(row.input_start)].append(current)
    normal = {}
    for s in range(23):
        sample = [v for group in historical[max(0, s - 1):s + 2] for v in group]
        if sample:
            values = np.stack(sample)
            values[:, 0] = np.log1p(values[:, 0])
            known = np.isfinite(values)
            n = known.sum(axis=0)
            mean = np.divide(np.nansum(values, axis=0), n,
                             out=np.full_like(values[0], np.nan), where=n >= 4)
            variance = np.divide(np.nansum((values - mean)**2, axis=0), n,
                                 out=np.full_like(mean, np.nan), where=n >= 4)
            normal[s] = mean, np.sqrt(variance)
    return weather, normal


def extra_context(group, weather, normal, fires, active):
    context = []
    for row in group.itertuples(index=False):
        start = row.input_start
        rain, soil = trailing(weather, start, 4).transpose(1, 0, 2)
        mean, sd = normal[slot(start)]
        z_rain = (np.log1p(rain[0]) - mean[0]) / np.maximum(sd[0], 0.2)
        z_soil = (soil[0] - mean[1]) / np.maximum(sd[1], 0.015)
        count = trailing(fires, start, 4)
        # A missing period is not evidence of a quiet period.
        carry = np.max(count[1:], axis=0)
        near, peak = spatial_context(np.nan_to_num(carry), active)
        if not np.isfinite(carry).any():
            near.fill(np.nan)
            peak.fill(np.nan)
        context.append(np.column_stack((z_rain, z_soil, np.log1p(rain[:2].sum(axis=0)),
                                        np.log1p(rain.sum(axis=0)), soil.mean(axis=0), soil.min(axis=0),
                                        np.sqrt(count).T, np.sqrt(near), np.sqrt(peak),
                                        np.full_like(z_rain, np.nanmedian(z_rain)),
                                        np.full_like(z_soil, np.nanmedian(z_soil)))))
    return np.asarray(context, dtype=np.float32)


def standardized(features, mean, scale):
    finite = np.isfinite(features) & np.isfinite(mean) & np.isfinite(scale)
    z = np.divide(features - mean, scale, out=np.zeros_like(features), where=finite)
    return np.concatenate((z.clip(-8, 8), finite), axis=-1)


def network(torch, context_size):
    nn = torch.nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = nn.Sequential(nn.Linear(context_size, 96), nn.LayerNorm(96), nn.SiLU(),
                                         nn.Dropout(0.15), nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(64, 64), nn.SiLU(),
                                      nn.Dropout(0.15), nn.Linear(64, 1))

        def forward(self, context):
            return self.head(self.context(context)).squeeze(1)

    return Model()


def embedded_network(torch, context_size):
    nn = torch.nn
    count = context_size // 2

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.frequency = nn.Parameter(torch.randn(count, 4) * 0.12)
            self.embedding = nn.Parameter(torch.randn(count, 8, 4) * 0.25)
            self.input = nn.Sequential(nn.Linear(count * 6, 96), nn.LayerNorm(96), nn.SiLU())
            self.residual = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Dropout(0.25),
                                          nn.Linear(128, 96), nn.Dropout(0.15))
            self.head = nn.Linear(96, 1)

        def encode(self, context):
            values, known = context.chunk(2, dim=-1)
            phase = (2 * np.pi) * values[..., None] * self.frequency
            basis = torch.cat((phase.cos(), phase.sin()), dim=-1)
            encoded = torch.einsum("bfd,fde->bfe", basis, self.embedding)
            x = self.input(torch.cat((context, (encoded * known[..., None]).flatten(1)), dim=-1))
            return x + self.residual(x)

        def forward(self, context):
            return self.head(self.encode(context)).squeeze(1)

    return Model()


def predict(model, features, torch, device):
    model.eval()
    context = features.reshape(-1, features.shape[-1])
    with torch.inference_mode():
        predictions = [model(torch.from_numpy(batch).to(device)).sigmoid().cpu().numpy()
                       for batch in np.array_split(context, (len(context) + 255) // 256)]
    return np.concatenate(predictions).reshape(features.shape[:2])


def fit(datasets, features, torch, device):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    y = datasets["train"][2]
    yv = datasets["val"][2]
    context = features["train"].reshape(-1, features["train"].shape[-1])
    labels = y.ravel()
    seen = np.flatnonzero(labels >= 0)
    valid = yv >= 0
    model = network(torch, context.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs = 24
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    weight = torch.tensor(np.sqrt((labels == 0).sum() / (labels == 1).sum()), device=device, dtype=torch.float32)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    best_ap = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(seen)
        for ids in np.array_split(order, (len(order) + 255) // 256):
            target = torch.from_numpy(labels[ids]).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(context[ids]).to(device))
            loss(logits, target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        p = predict(model, features["val"], torch, device)
        ap = average_precision_score(yv[valid], p[valid])
        print(f"{ARCHITECTURE} epoch={epoch:02d} validation AP={ap:.5f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch, best_p = ap, epoch, p
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return float(best_ap), best_epoch, best_p, weights


def context_builder(raw, rows, grid, inside, active, datasets, *, reference_end=REFERENCE_END):
    history = historical_rates(raw, grid, rows[rows.target_end <= reference_end], inside, active)
    weather, normal = climate(raw, grid, rows, inside, active, reference_end=reference_end)
    fire_periods = set(zip(rows.target_start, rows.target_end, strict=True))
    fires = {row.input_start: fraction if (row.input_start, row.input_end) in fire_periods
             else np.full_like(fraction, np.nan)
             for group, _, _, recent in datasets.values()
             for row, fraction in zip(group.itertuples(index=False), recent, strict=True)}

    def context(split):
        d = datasets[split]
        return np.concatenate((spatial_features(d, active, history),
                               extra_context(d[0], weather, normal, fires, active)), axis=-1)

    return context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start date for the example PNG")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Example date must be a test window input start in the dataset")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    datasets = prepare(RAW, rows, grid, region, inside[active], active)
    context = context_builder(RAW, rows, grid, inside[active], active, datasets)

    train = context("train")
    mean = np.nanmean(train, axis=(0, 1))
    scale = np.maximum(np.nanstd(train, axis=(0, 1)), 1e-5)
    features = {"train": standardized(train, mean, scale), "val": standardized(context("val"), mean, scale)}
    ap, epoch, val_scores, state = fit(datasets, features, torch, device)
    size = features["train"].shape[-1]
    model = network(torch, size).to(device)
    model.load_state_dict(state)
    yv = datasets["val"][2]
    threshold = f1_threshold(yv, val_scores)
    print(f"Selected {ARCHITECTURE} epoch {epoch} threshold {threshold:.6f}", flush=True)
    group, _, test_y, baseline = datasets["test"]
    test_features = standardized(context("test"), mean, scale)
    test_scores = predict(model, test_features, torch, device)
    result = dict(selected=ARCHITECTURE, epoch=epoch, candidate_validation_ap={ARCHITECTURE: ap},
                  patch_size=PATCH, validation_f1_threshold=threshold,
                  val=metrics(yv, val_scores, datasets["val"][3], threshold),
                  test=metrics(test_y, test_scores, baseline, threshold))
    result["val"]["mean_window_ap_positive_windows"] = macro_ap(yv, val_scores)
    result["test"]["mean_window_ap_positive_windows"] = macro_ap(test_y, test_scores)
    folder = export_maps(REPORTS, grid, active, group, test_y, test_scores, threshold, args.sample, name=NAME)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, architecture=ARCHITECTURE, context_size=size,
                    remask=False, threshold=threshold, mark_missing_stats=False, training_variant=ARCHITECTURE,
                    mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)), models / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
