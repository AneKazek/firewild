"""Compare longer training, fire-front features and a ranking loss for patch risk."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.metrics import average_precision_score

from patch_cnn import CHANNELS, PATCH, export_maps, f1_threshold, metrics, prepare, tiles
from patch_experiment import macro_ap
from patch_robust import BAND_INDEX
from patch_single import context_builder, embedded_network, standardized, trailing
from wildfire import RAW, REFERENCE_END, REPORTS, Grid, load_manifest

NAME = "patch_front"
HISTORICAL_END = pd.Timestamp("2018-01-01")
CANDIDATES = ("recent_bce", "extended_bce", "extended_rank", "extended_recency")
RECENT_CANDIDATES = ("periodic_bce", "periodic_rank", "front_rank", "regional_rank")
DRY_BANDS = (("vci", 0.35, False), ("tsi_heat", 0.65, True),
             ("evaporative_stress", 0.6, True), ("water_balance", 150 / 650, False))


def fire_front(fraction, observed, area, active):
    count = fraction * area
    if not observed.any():
        return np.full((area.size, 8), np.nan, dtype=np.float32)
    at = np.zeros(active.shape, dtype=np.float32)
    coverage = np.zeros_like(at)
    at[active] = count
    coverage[active] = observed
    features = [np.log1p(count), observed / area]
    for cutoff in (0.5, 2.5):
        fire = at > cutoff
        distance = distance_transform_edt(~fire)[active] if fire.any() else np.full_like(area, np.hypot(*active.shape))
        features.append(np.log1p(distance))
    for radius in (0.75, 1.5, 3.):
        signal = gaussian_filter(at, radius, mode="constant")[active]
        support = gaussian_filter(coverage, radius, mode="constant")[active]
        density = np.divide(signal, support, out=np.full_like(signal, np.nan), where=support > 0)
        features.append(np.log1p(1000 * density))
    features.append(np.full_like(area, np.log1p(1000 * count.sum() / observed.sum())))
    return np.column_stack(features).astype(np.float32)


def spatial_inputs(dataset, area, active):
    group, x, _, recent = dataset
    previous = x[:, :, CHANNELS.index("previous_fire")]
    observed = np.count_nonzero(previous, axis=(-2, -1)).astype(np.float32)
    fronts = {start: fire_front(f, o, area, active)
              for start, f, o in zip(group.input_start, recent, observed, strict=True)}
    dry = []
    for name, threshold, higher in DRY_BANDS:
        band = x[:, :, BAND_INDEX[name]]
        present = band != 0
        value = 1 + threshold * 254
        bad = (band >= value) if higher else (band <= value)
        n = present.sum(axis=(-2, -1))
        dry.append(np.divide((bad & present).sum(axis=(-2, -1)), n,
                             out=np.full(n.shape, np.nan, dtype=np.float32), where=n > 0))
    return fronts, np.stack(dry, axis=-1)


def rank_loss(logits, positive, torch):
    # Smooth-AP: for every positive, approximate its total rank and its rank among positives.
    # The self-comparison contributes 0.5; add 0.5 to count itself as one item.
    query = logits[positive]
    if not query.numel():
        return logits.sum() * 0
    comparison = ((logits[None, :] - query[:, None]) / 0.25).sigmoid()
    precision = (0.5 + comparison[:, positive].sum(dim=1)) / (0.5 + comparison.sum(dim=1))
    return 1 - precision.mean()


def regional_inputs(tabular):
    bands = [BAND_INDEX[name] for name in ("chirps", "soil_moisture", "ndvi", "lst", "vci", "previous_fire")]
    values = tabular[..., bands]
    # Summarize the observed landscape at the cutoff as context for each patch.
    quantiles = np.nanquantile(values, (0.1, 0.5, 0.9), axis=1).transpose(1, 0, 2)
    regional = quantiles.reshape(len(tabular), -1).astype(np.float32)
    return np.broadcast_to(regional[:, None], (*tabular.shape[:2], regional.shape[-1]))


def predict(model, features, torch, shape):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x).sigmoid() for x in features.split(1024)]).cpu().numpy().reshape(shape)


def fit(name, x, xv, y, yv, recent, torch, device):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    use = y >= 0
    if name == "recent_bce":
        use &= recent[:, None]
    ids = np.flatnonzero(use.ravel())
    target = torch.as_tensor(y.ravel(), device=device, dtype=torch.float32)
    recent_patch = torch.as_tensor(np.broadcast_to(recent[:, None], y.shape).ravel().copy(), device=device)
    model = embedded_network(torch, x.shape[-1], "periodic", None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs, batch_size = (24, 256) if name in RECENT_CANDIDATES else (30, 512)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    weight = target.new_tensor(np.sqrt((y[use] == 0).sum() / (y[use] == 1).sum()))
    valid = yv >= 0
    best_ap = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(ids), device=device)
        for batch in order.tensor_split((len(order) + batch_size - 1) // batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[batch])
            labels = target[batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight, reduction="none")
            if name == "extended_recency":
                loss = loss * torch.where(recent_patch[batch], 1., 0.45)
            objective = loss.mean()
            if name.endswith("_rank"):
                objective = objective + 0.35 * rank_loss(logits, labels > 0, torch)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        scores = predict(model, xv, torch, yv.shape)
        ap = float(average_precision_score(yv[valid], scores[valid]))
        if ap > best_ap:
            best_ap, best_epoch, best_scores = ap, epoch, scores
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"{name} epoch={epoch:02d} val AP={ap:.5f}", flush=True)
        if name not in RECENT_CANDIDATES and epoch - best_epoch >= 10:
            break
    return best_ap, best_epoch, best_scores, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="20260728", help="Test input start date for the example PNG")
    parser.add_argument("--recent-reference", action="store_true",
                        help="Keep the original 2015–2020 reference and isolate ranking/feature changes")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    rows = load_manifest(RAW)
    if args.sample not in set(rows.loc[rows.split == "test", "date"]):
        parser.error("Example date must match a test window input start")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    inside = inside[active]
    area = inside.sum(axis=(-2, -1), dtype=np.float32)
    cutoff = REFERENCE_END if args.recent_reference else HISTORICAL_END
    datasets = prepare(RAW, rows, grid, region, inside, active, start=cutoff)
    base_context = context_builder(RAW, rows, grid, inside, active, datasets,
                                   fix_missing=not args.recent_reference, reference_end=cutoff)
    fronts = {}

    def context(split):
        tabular = base_context(split)
        period, dry = spatial_inputs(datasets[split], area, active)
        fronts.update(period)
        lag = np.stack([trailing(fronts, date, 4).transpose(1, 0, 2).reshape(len(area), -1) for date in period])
        return tabular, np.concatenate((tabular, dry, lag), axis=-1)

    train, train_front = context("train")
    val, val_front = context("val")
    recipes = CANDIDATES
    if args.recent_reference:
        inputs = {
            "periodic_bce": (train, val),
            "periodic_rank": (train, val),
            "front_rank": (train_front, val_front),
            "regional_rank": (np.concatenate((train, regional_inputs(train)), axis=-1),
                              np.concatenate((val, regional_inputs(val)), axis=-1)),
        }
        recipes = RECENT_CANDIDATES
    else:
        inputs = dict.fromkeys(recipes, (train_front, val_front))

    def tensor(values, mean, scale):
        z = standardized(values, mean, scale)
        return torch.as_tensor(z.reshape(-1, z.shape[-1]), device=device)
    group_train, _, y, _ = datasets["train"]
    yv = datasets["val"][2]
    recent = (group_train.input_start >= REFERENCE_END).to_numpy()
    trials, normalizers = {}, {}
    for name in recipes:
        a, b = inputs[name]
        mean = np.nanmean(a, axis=(0, 1))
        scale = np.nanstd(a, axis=(0, 1)).clip(min=1e-5)
        normalizers[name] = mean, scale
        trials[name] = fit(name, tensor(a, mean, scale), tensor(b, mean, scale), y, yv, recent, torch, device)
    name = max(trials, key=lambda key: trials[key][0])
    _, epoch, val_scores, state = trials[name]
    threshold = f1_threshold(yv, val_scores)
    print(f"Selected {name} epoch {epoch} threshold {threshold:.6f}", flush=True)
    mean, scale = normalizers[name]
    size = 2 * len(mean)
    model = embedded_network(torch, size, "periodic", None).to(device)
    model.load_state_dict(state)
    group, _, truth, prior = datasets["test"]
    test, test_front = context("test")
    if name == "regional_rank":
        test = np.concatenate((test, regional_inputs(test)), axis=-1)
    elif name not in ("periodic_bce", "periodic_rank"):
        test = test_front
    scores = predict(model, tensor(test, mean, scale), torch, truth.shape)
    result = dict(selected=name, epoch=epoch, patch_size=PATCH, reference_end=str(cutoff.date()),
                  validation_f1_threshold=threshold, candidate_validation_ap={n: t[0] for n, t in trials.items()},
                  val=metrics(yv, val_scores, datasets["val"][3], threshold), test=metrics(truth, scores, prior, threshold))
    result["test"]["mean_window_ap_positive_windows"] = macro_ap(truth, scores)
    output = "patch_front_recent" if args.recent_reference else NAME
    folder = export_maps(REPORTS, grid, active, group, truth, scores, threshold, args.sample, name=output)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    models = Path("artifacts/models") / output
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, architecture="periodic", training_variant=name, context_size=size,
                    reference_end=str(cutoff.date()), threshold=threshold,
                    mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)), models / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
