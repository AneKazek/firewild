"""Fit or replay the single CNN + temporal Transformer patch classifier."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

from patch_cnn import export_maps, f1_threshold, metrics, tiles
from patch_experiment import macro_ap
from patch_fire_field import FireField
from patch_fire_history import BANDS, calibration_covariates, extract
from patch_single import standardized
from wildfire import RAW, REPORTS, Grid, load_manifest

NAME = "patch_fire_sweep"
YEARS = (2019, 2023, 2024, 2025)
LAG_START = 3 * len(BANDS) + 17 + 6
LAG_WIDTH = 12
LAGS = 4
HEAD = "encoder"


class TemporalProject(nn.Module):
    """Encode the four exposure lags without changing the patch embedding width."""

    def __init__(self, project):
        super().__init__()
        self.project = project
        self.tokens = nn.Linear(2 * LAG_WIDTH, 24)
        self.positions = nn.Parameter(torch.randn(1, LAGS + 1, 24) * 0.02)
        self.query = nn.Linear(32, 24)
        self.encoder = nn.TransformerEncoderLayer(24, 4, 48, dropout=0.1, batch_first=True, norm_first=True)
        self.fusion = nn.Linear(24, 32)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, x):
        base = self.project(x)
        values, known = x.chunk(2, dim=-1)
        section = slice(LAG_START, LAG_START + LAGS * LAG_WIDTH)
        shape = (-1, LAGS, LAG_WIDTH)
        seq = torch.cat((values[..., section].reshape(shape), known[..., section].reshape(shape)), dim=-1).flip((1,))
        query = self.query(base.flatten(0, 1)).unsqueeze(1)
        summary = self.encoder(torch.cat((query, self.tokens(seq)), dim=1) + self.positions)[:, 0]
        return base + self.fusion(summary).reshape_as(base)


def network(width, active):
    model = FireField(width, active)
    model.project = TemporalProject(model.project)
    return model


def calibrated(scores, weight, activity, slope):
    return expit(logit(scores.clip(1e-6, 1 - 1e-6)) - np.log(weight) + slope * activity)


def select_threshold(predictions, targets, activity):
    """Fit each alert threshold on the other validation seasons."""
    best = None
    for slope in (-0.5, 0., 0.5, 1.):
        scores = [calibrated(p, weight, a, slope) for (p, weight), a in zip(predictions, activity, strict=True)]
        totals = np.zeros(3, dtype=np.int64)
        for i, (p, y) in enumerate(zip(scores, targets, strict=True)):
            mask = [j for j in range(len(scores)) if j != i]
            threshold = f1_threshold(np.concatenate([targets[j] for j in mask]),
                                     np.concatenate([scores[j] for j in mask]))
            pos = p >= threshold
            totals += [(pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum()]
        tp, fp, fn = totals
        f1 = float(2 * tp / max(1, 2 * tp + fp + fn))
        if best is None or f1 > best[0]:
            best = f1, slope, f1_threshold(np.concatenate(targets), np.concatenate(scores))
    return best


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(chunk).sigmoid() for chunk in x.split(8)]).cpu().numpy()


def fit(active, x, y, prior, train, valid):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = network(x.shape[-1], active).to(x.device)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 32, eta_min=0.0001)
    targets = torch.as_tensor(y, device=x.device)
    use = np.flatnonzero(train)
    actual = y[train]
    weight = float(np.sqrt((actual == 0).sum() / (actual == 1).sum()))
    importance = np.zeros(len(y), dtype=np.float32)
    importance[train] = 1 + 4 * np.sqrt((prior[train] > 0).mean(axis=1))
    importance = torch.from_numpy(importance).to(x.device)
    xv, yv, pv = x[valid], y[valid], prior[valid]
    best = None
    for epoch in range(1, 33):
        model.train()
        for ids in np.array_split(rng.permutation(use), (len(use) + 3) // 4):
            labels = targets[ids]
            logits = model(x[ids])
            loss = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0).float(),
                                                      pos_weight=x.new_tensor(weight), reduction="none")
            weights = importance[ids, None] * (labels >= 0)
            optimizer.zero_grad(set_to_none=True)
            ((loss * weights).sum() / weights.sum().clamp_min(1)).backward()
            nn.utils.clip_grad_norm_(parameters, 5)
            optimizer.step()
        schedule.step()
        scores = predict(model, xv)
        result = metrics(yv, scores, pv, f1_threshold(yv, scores))
        ap = result["average_precision"]
        objective = 0.75 * result["f1"] + 0.25 * ap
        if best is None or objective > best["objective"]:
            best = dict(epoch=epoch, objective=objective, f1=result["f1"], ap=ap, scores=scores,
                        weight=weight, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if epoch - best["epoch"] >= 9:
            break
    return best


def normalize(raw, train, device):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice|Degrees of freedom", category=RuntimeWarning)
        historical = raw[train]
        mean = np.nanmean(historical, axis=(0, 1))
        scale = np.nanstd(historical, axis=(0, 1)).clip(min=1e-5)
    return torch.from_numpy(standardized(raw, mean, scale)).to(device), mean, scale


def evaluate_checkpoint(checkpoint, rows, raw, y, prior, active):
    test = rows.split.to_numpy() == "test"
    slope = checkpoint["slope"]
    activity = calibration_covariates(prior, rows.target_end.to_numpy())
    x = torch.from_numpy(standardized(raw[test], checkpoint["mean"].numpy(), checkpoint["scale"].numpy()))
    model = network(checkpoint["width"], active)
    model.load_state_dict(checkpoint["state"])
    # GPU training; one FP32 CPU inference path for comparisons across accelerators.
    with torch.backends.mkldnn.flags(enabled=False):
        p = calibrated(predict(model, x), checkpoint["weight"], activity[test], slope)
    assert p.shape == y[test].shape and np.isfinite(p).all()
    result = metrics(y[test], p, prior[test], checkpoint["threshold"])
    result["mean_window_ap_positive_windows"] = macro_ap(y[test], p)
    return p, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--sample", default="20260728")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--head", choices=(HEAD,), help="Train the retained encoder")
    variants.add_argument("--replay", type=Path, help="Evaluate a saved encoder checkpoint on CPU")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_manifest(args.raw)
    test = rows.split.to_numpy() == "test"
    assert args.sample in set(rows.date[test])
    grid = Grid.from_image(args.raw / rows.image.iloc[0])
    inside = tiles(grid.region(args.raw))
    active = inside.any(axis=(-2, -1))
    checkpoint = torch.load(args.replay, map_location="cpu", weights_only=True) if args.replay else None
    if checkpoint is not None and checkpoint["head"] != HEAD:
        parser.error("Only the retained encoder checkpoint is supported")
    raw, y, prior, _, _ = extract(rows, grid, active, inside[active], analog=True, raw_path=args.raw)
    if checkpoint is not None:
        p, result = evaluate_checkpoint(checkpoint, rows, raw, y, prior, active)
        folder = export_maps(REPORTS, grid, active, rows.loc[test], y[test], p, checkpoint["threshold"], args.sample,
                             name=f"{NAME}_{checkpoint['head']}_replay")
        (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    ends = rows.target_end.to_numpy()
    activity = calibration_covariates(prior, ends)
    scores, labels, activities = [], [], []
    for j, year in enumerate(YEARS):
        lower, upper = np.datetime64(str(year)), np.datetime64(str(year + 1))
        train, valid = ends <= lower, (ends > lower) & (ends <= upper)
        assert not (test & (train | valid)).any()
        labels.append(y[valid])
        activities.append(activity[valid])
        x, mean, scale = normalize(raw, train, device)
        trial = fit(active, x, y, prior, train, valid)
        if j == len(YEARS) - 1:
            trial.update(mean=mean, scale=scale)
        else:
            del trial["state"]
        scores.append(trial)
        print(f"{year} {HEAD}: epoch {trial['epoch']} F1={trial['f1']:.4f} AP={trial['ap']:.4f}", flush=True)
    del x
    validation_f1, slope, threshold = select_threshold([(r["scores"], r["weight"]) for r in scores],
                                                        labels, activities)
    selected = scores[-1]
    checkpoint = dict(state=selected["state"], width=2 * raw.shape[-1], head=HEAD,
                      threshold=threshold, slope=slope, weight=selected["weight"],
                      mean=torch.from_numpy(selected["mean"]), scale=torch.from_numpy(selected["scale"]))
    p, result = evaluate_checkpoint(checkpoint, rows, raw, y, prior, active)
    report = dict(winner=HEAD, epoch=selected["epoch"], threshold=threshold, slope=slope,
                  validation_f1=validation_f1,
                  trials={HEAD: {str(year): {key: trial[key] for key in ("epoch", "f1", "ap")}
                                 for year, trial in zip(YEARS, scores, strict=True)}},
                  test=result, training_device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    report["torch_version"] = str(torch.__version__)
    name = f"{NAME}_{HEAD}"
    folder = export_maps(REPORTS, grid, active, rows.loc[test], y[test], p, threshold, args.sample, name=name)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    directory = Path("artifacts/models") / name
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, directory / "model.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
