"""Train one model on 32×32 wildfire patches and cutoff-safe antecedent conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from patch_cnn import CHANNELS, PATCH, export_maps, f1_threshold, metrics, model_input, prepare, tiles
from patch_experiment import historical_rates, macro_ap, spatial_context, spatial_features
from patch_robust import GROUPS, MASK_PROBABILITY, coverage_report, focal_loss, hide_groups, mark_missing_stats
from wildfire import HORIZON, RAW, REFERENCE_END, REPORTS, Grid, load_manifest, slot

NAME = "patch_single"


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


def network(torch, context_size, with_raster):
    nn = torch.nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = nn.Sequential(nn.Linear(context_size, 96), nn.LayerNorm(96), nn.SiLU(),
                                         nn.Dropout(0.15), nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU())
            if with_raster:
                layers = []
                for source, dest in zip((len(CHANNELS) + 16, 24, 40), (24, 40, 64), strict=True):
                    layers.extend((nn.Conv2d(source, dest, 3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(dest), nn.SiLU()))
                self.raster = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Linear(192 if with_raster else 64, 64), nn.SiLU(),
                                      nn.Dropout(0.15), nn.Linear(64, 1))

        def forward(self, context, raster=None):
            features = self.context(context)
            if with_raster:
                r = self.raster(raster)
                features = torch.cat((features, r.mean(dim=(2, 3)), r.amax(dim=(2, 3))), dim=1)
            return self.head(features).squeeze(1)

    return Model()


def numerical_knots(train):
    values, known = np.split(train.reshape(-1, train.shape[-1]), 2, axis=1)
    quantiles = (0, 0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 1)
    knots = np.zeros((values.shape[-1], len(quantiles)), dtype=np.float32)
    for i, column in enumerate(values.T):
        observed = column[known[:, i] != 0]
        if observed.size:
            knots[i] = np.quantile(observed, quantiles)
    return knots


def piecewise_values(values, knots):
    left = knots[:, :-1]
    width = knots[:, 1:] - left
    encoded = ((values[..., None] - left) / width.clamp_min(1e-6)).clamp(0, 1)
    return encoded * (width > 0)


def embedded_network(torch, context_size, method, knots, *, remask=False):
    nn = torch.nn
    count = context_size // 2

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if method == "ple":
                self.register_buffer("knots", torch.as_tensor(knots))
                self.embedding = nn.Parameter(torch.randn(count, knots.shape[-1] - 1, 4) * 0.2)
            else:
                self.frequency = nn.Parameter(torch.randn(count, 4) * 0.12)
                self.embedding = nn.Parameter(torch.randn(count, 8, 4) * 0.25)
            self.input = nn.Sequential(nn.Linear(count * 6, 96), nn.LayerNorm(96), nn.SiLU())
            self.residual = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Dropout(0.25),
                                          nn.Linear(128, 96), nn.Dropout(0.15))
            self.head = nn.Linear(96, 1)
            if remask:
                self.reconstruction = nn.Linear(96, count)

        def encode(self, context):
            values, known = context.chunk(2, dim=-1)
            if method == "ple":
                basis = piecewise_values(values, self.knots)
            else:
                phase = (2 * np.pi) * values[..., None] * self.frequency
                basis = torch.cat((phase.cos(), phase.sin()), dim=-1)
            encoded = torch.einsum("bfd,fde->bfe", basis, self.embedding)
            x = self.input(torch.cat((context, (encoded * known[..., None]).flatten(1)), dim=-1))
            return x + self.residual(x)

        def forward(self, context, raster=None, *, reconstruct=False):
            hidden = self.encode(context)
            logits = self.head(hidden).squeeze(1)
            return (logits, self.reconstruction(hidden)) if reconstruct else logits

    return Model()


def batch_scores(model, context, x, ids, torch, device):
    values = torch.from_numpy(context[ids]).to(device)
    raster = None if x is None else model_input(torch.from_numpy(x[ids]).to(device), torch)
    return model(values, raster)


def predict(model, features, x, torch, device):
    model.eval()
    context = features.reshape(-1, features.shape[-1])
    raster = None if x is None else x.reshape(-1, *x.shape[2:])
    with torch.inference_mode():
        predictions = [batch_scores(model, context, raster, ids, torch, device).sigmoid().cpu().numpy()
                       for ids in np.array_split(np.arange(len(context)), (len(context) + 255) // 256)]
    return np.concatenate(predictions).reshape(features.shape[:2])


def fit(datasets, features, with_raster, torch, device, *, embedding=None, knots=None,
        gamma=0, coverage_zero=None):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    _, x, y, _ = datasets["train"]
    _, xv, yv, _ = datasets["val"]
    context = features["train"].reshape(-1, features["train"].shape[-1])
    raster = x.reshape(-1, *x.shape[2:]) if with_raster else None
    labels = y.ravel()
    seen = np.flatnonzero(labels >= 0)
    valid = yv >= 0
    remask = coverage_zero is not None
    model = (network(torch, context.shape[-1], with_raster) if embedding is None
             else embedded_network(torch, context.shape[-1], embedding, knots, remask=remask)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs = 24
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    weight = torch.tensor(np.sqrt((labels == 0).sum() / (labels == 1).sum()), device=device, dtype=torch.float32)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    augmentation = np.random.default_rng(224)
    best_ap = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(seen)
        for ids in np.array_split(order, (len(order) + 255) // 256):
            target = torch.from_numpy(labels[ids]).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            auxiliary = 0
            if remask:
                sample = context[ids]
                original = torch.from_numpy(sample[:, :sample.shape[-1] // 2].copy()).to(device)
                drops = augmentation.random((len(ids), len(GROUPS))) < MASK_PROBABILITY
                hidden = torch.from_numpy(hide_groups(sample, drops, coverage_zero)).to(device)
                logits, recovered = model(torch.from_numpy(sample).to(device), reconstruct=True)
                error = torch.nn.functional.smooth_l1_loss(recovered, original, reduction="none")
                auxiliary = 0.15 * (error * hidden).sum() / hidden.sum().clamp_min(1)
            else:
                logits = batch_scores(model, context, raster, ids, torch, device)
            classification = focal_loss(logits, target, weight, torch, gamma) if gamma else loss(logits, target)
            (classification + auxiliary).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        p = predict(model, features["val"], xv if with_raster else None, torch, device)
        ap = average_precision_score(yv[valid], p[valid])
        print(f"model={embedding or ('context_cnn' if with_raster else 'context_mlp')} "
              f"remask={remask} gamma={gamma} epoch={epoch:02d} validation AP={ap:.5f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch, best_p = ap, epoch, p
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return float(best_ap), best_epoch, best_p, weights


def grid_tensor(features, active, torch, device):
    dense = np.zeros((len(features), *active.shape, features.shape[-1] + 1), dtype=np.float32)
    dense[:, active, :-1] = features
    dense[:, active, -1] = 1
    return torch.from_numpy(dense).permute(0, 3, 1, 2).to(device)


def grid_network(torch, context_size):
    nn = torch.nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Sequential(nn.Dropout2d(0.12), nn.Conv2d(context_size + 1, 40, 1),
                                       nn.GroupNorm(5, 40), nn.SiLU())
            self.neighbor = nn.Sequential(nn.Conv2d(40, 40, 3, padding=1), nn.GroupNorm(5, 40), nn.SiLU())
            self.wide = nn.Sequential(nn.Conv2d(40, 24, 3, padding=2, dilation=2),
                                      nn.GroupNorm(4, 24), nn.SiLU())
            self.head = nn.Sequential(nn.Conv2d(104, 32, 1), nn.SiLU(), nn.Dropout2d(0.2), nn.Conv2d(32, 1, 1))

        def forward(self, x):
            inside = x[:, -1:]
            a = self.local(x) * inside
            b = self.neighbor(a) * inside
            return self.head(torch.cat((a, b, self.wide(b)), dim=1)).squeeze(1)

    return Model()


def fit_grid(features, y, yv, active, torch, device):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    train, val = (grid_tensor(features[s], active, torch, device) for s in ("train", "val"))
    cells = torch.as_tensor(active, device=device)
    target = torch.as_tensor(y, device=device, dtype=torch.float32)
    model = grid_network(torch, features["train"].shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    epochs = 60
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=target.new_tensor(np.sqrt((y == 0).sum() / (y == 1).sum())))
    best_ap = -1
    valid = yv >= 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in np.array_split(rng.permutation(len(train)), (len(train) + 3) // 4):
            truth = target[ids]
            keep = truth >= 0
            optimizer.zero_grad(set_to_none=True)
            loss(model(train[ids])[:, cells][keep], truth[keep]).backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.inference_mode():
            p = model(val)[:, cells].sigmoid().cpu().numpy()
        ap = average_precision_score(yv[valid], p[valid])
        if ap > best_ap:
            best_ap, best_epoch, best_p = ap, epoch, p
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"grid_cnn epoch={epoch:02d} validation AP={ap:.5f}", flush=True)
        if epoch - best_epoch >= 15:
            break
    return float(best_ap), best_epoch, best_p, weights


def outage_features(features, zero):
    corrupted = features.copy()
    hide_groups(corrupted, np.ones(features.shape[:-1] + (len(GROUPS),), dtype=bool), zero)
    return corrupted


ROBUST_TRIALS = {"weighted_bce": (0, False), "focal": (2, False),
                 "masked_bce": (0, True), "masked_focal": (2, True)}


def robustness_trials(datasets, features, zero, torch, device):
    trials, candidate_metrics = {}, {}
    xv = outage_features(features["val"], zero)
    yv = datasets["val"][2]
    known = yv >= 0
    for name, (gamma, remask) in ROBUST_TRIALS.items():
        trial = fit(datasets, features, False, torch, device, embedding="periodic",
                    gamma=gamma, coverage_zero=zero if remask else None)
        ap, _, _, state = trial
        model = embedded_network(torch, xv.shape[-1], "periodic", None, remask=remask).to(device)
        model.load_state_dict(state)
        p = predict(model, xv, None, torch, device)
        outage_ap = float(average_precision_score(yv[known], p[known]))
        candidate_metrics[name] = dict(natural_ap=ap, outage_ap=outage_ap, objective=0.8 * ap + 0.2 * outage_ap)
        print(f"{name}: {candidate_metrics[name]}", flush=True)
        trials[name] = trial
    return trials, candidate_metrics


def context_builder(raw, rows, grid, inside, active, datasets, *, fix_missing=False, reference_end=REFERENCE_END):
    history = historical_rates(raw, grid, rows[rows.target_end <= reference_end], inside, active)
    weather, normal = climate(raw, grid, rows, inside, active, reference_end=reference_end)
    fire_periods = set(zip(rows.target_start, rows.target_end, strict=True))
    fires = {row.input_start: fraction if (row.input_start, row.input_end) in fire_periods
             else np.full_like(fraction, np.nan)
             for group, _, _, recent in datasets.values()
             for row, fraction in zip(group.itertuples(index=False), recent, strict=True)}

    def context(split):
        d = datasets[split]
        values = np.concatenate((spatial_features(d, active, history),
                                 extra_context(d[0], weather, normal, fires, active)), axis=-1)
        return mark_missing_stats(values) if fix_missing else values

    return context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start date for the example PNG")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper", action="store_true", help="Compare paper-inspired numerical encoders without ensembling")
    mode.add_argument("--robust", action="store_true", help="Compare remasking and focal loss on the periodic network")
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
    context = context_builder(RAW, rows, grid, inside[active], active, datasets, fix_missing=args.robust)

    train = context("train")
    mean = np.nanmean(train, axis=(0, 1))
    scale = np.maximum(np.nanstd(train, axis=(0, 1)), 1e-5)
    features = {"train": standardized(train, mean, scale), "val": standardized(context("val"), mean, scale)}
    if args.robust:
        zero = standardized(np.zeros_like(mean), mean, scale)[:len(mean)]
        trials, robust_metrics = robustness_trials(datasets, features, zero, torch, device)
    elif args.paper:
        candidates = (("context_mlp", None), ("ple", "ple"), ("periodic", "periodic"))
        knots = numerical_knots(features["train"])
        trials = {name: fit(datasets, features, False, torch, device, embedding=embedding, knots=knots)
                  for name, embedding in candidates}
    else:
        trials = {name: fit(datasets, features, use_raster, torch, device)
                  for name, use_raster in (("context_mlp", False), ("context_cnn", True))}
        trials["grid_cnn"] = fit_grid(features, datasets["train"][2], datasets["val"][2], active, torch, device)
    name = (max(robust_metrics, key=lambda key: robust_metrics[key]["objective"]) if args.robust
            else max(trials, key=lambda key: trials[key][0]))
    _, epoch, val_scores, state = trials[name]
    use_raster = name == "context_cnn"
    size = features["train"].shape[-1]
    if args.robust:
        model = embedded_network(torch, size, "periodic", None, remask=ROBUST_TRIALS[name][1])
    elif name in ("ple", "periodic"):
        model = embedded_network(torch, size, name, knots)
    elif name == "grid_cnn":
        model = grid_network(torch, size)
    else:
        model = network(torch, size, use_raster)
    model.to(device)
    model.load_state_dict(state)
    yv = datasets["val"][2]
    threshold = f1_threshold(yv, val_scores)
    print(f"Selected {name} epoch {epoch} threshold {threshold:.6f}", flush=True)
    group, test_x, test_y, baseline = datasets["test"]
    test_context = context("test")
    test_features = standardized(test_context, mean, scale)
    if name == "grid_cnn":
        model.eval()
        with torch.inference_mode():
            cells = torch.as_tensor(active, device=device)
            test_scores = model(grid_tensor(test_features, active, torch, device))[:, cells].sigmoid().cpu().numpy()
    else:
        test_scores = predict(model, test_features, test_x if use_raster else None, torch, device)
    result = dict(selected=name, epoch=epoch, candidate_validation_ap={n: r[0] for n, r in trials.items()},
                  patch_size=PATCH, validation_f1_threshold=threshold,
                  val=metrics(yv, val_scores, datasets["val"][3], threshold),
                  test=metrics(test_y, test_scores, baseline, threshold))
    result["val"]["mean_window_ap_positive_windows"] = macro_ap(yv, val_scores)
    result["test"]["mean_window_ap_positive_windows"] = macro_ap(test_y, test_scores)
    if args.robust:
        control = embedded_network(torch, size, "periodic", None).to(device)
        control.load_state_dict(trials["weighted_bce"][3])
        clean_control = predict(control, test_features, None, torch, device)
        outage = outage_features(test_features, zero)
        result["robustness"] = dict(
            candidate_validation=robust_metrics,
            selected_test=coverage_report(test_context, test_y, test_scores, predict(model, outage, None, torch, device)),
            control_test=coverage_report(test_context, test_y, clean_control, predict(control, outage, None, torch, device)),
        )
    output_name = "patch_robust" if args.robust else "patch_paper" if args.paper else NAME
    folder = export_maps(REPORTS, grid, active, group, test_y, test_scores, threshold, args.sample, name=output_name)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    models = Path("artifacts/models") / output_name
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, architecture="periodic" if args.robust else name, context_size=size,
                    remask=args.robust and ROBUST_TRIALS[name][1], threshold=threshold,
                    mark_missing_stats=args.robust, training_variant=name,
                    mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)), models / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
