"""Compare compact recurrent and mixer networks on ordered 16-day patch histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from patch_cnn import PATCH, export_maps, f1_threshold, metrics, prepare, tiles
from patch_experiment import macro_ap
from patch_robust import BAND_COUNT, BAND_INDEX
from patch_single import context_builder, embedded_network, standardized, trailing
from wildfire import RAW, REPORTS, Grid, load_manifest

NAME = "patch_temporal"
STEPS = 8
SEQUENCE_BANDS = ("ndvi", "lst", "chirps", "soil_moisture", "vci", "tsi_heat", "evaporative_stress",
                  "water_balance", "previous_fire", "recent_fire")
CANDIDATES = ("periodic_control", "slstm", "tsmixer", "dense_lags")


def period_features(context):
    bands = [BAND_INDEX[name] for name in SEQUENCE_BANDS]
    coverage = context[..., [3 * BAND_COUNT + b for b in bands]]
    means = np.where(coverage > 0, context[..., bands], np.nan)
    # Log-transform sparse fire features so small changes around zero remain visible.
    means[..., -2:] = np.log1p(np.maximum(0, means[..., -2:] - 1))
    return np.concatenate((means, coverage), axis=-1)


def sequences(periods, starts, mean, scale):
    history = np.stack([trailing(periods, start, STEPS)[::-1] for start in starts]).transpose(0, 2, 1, 3)
    return standardized(history, mean, scale)


def scalar_recurrence(x, x_gates, h_gates, torch):
    h, memory, normalizer, stabilizer = (x.new_zeros((len(x), x.shape[-1])) for _ in range(4))
    for proposed in x_gates(x).unbind(dim=1):
        z, log_in, forget, out = (proposed + h_gates(h)).chunk(4, dim=-1)
        log_forget = torch.nn.functional.logsigmoid(forget) + stabilizer
        stabilizer = torch.maximum(log_forget, log_in)
        f = (log_forget - stabilizer).exp()
        i = (log_in - stabilizer).exp()
        memory = f * memory + i * z.tanh()
        normalizer = f * normalizer + i
        h = out.sigmoid() * memory / normalizer.clamp_min(1e-6)
    return h


def network(torch, context_size, sequence_size, kind):
    nn = torch.nn
    context = embedded_network(torch, context_size, "periodic", None)
    if kind == "periodic_control":
        return context
    width = 32

    class TemporalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = context
            self.input = nn.Linear(sequence_size, width)
            if kind == "slstm":
                self.x_gates = nn.Linear(width, width * 4)
                self.h_gates = nn.Linear(width, width * 4, bias=False)
            elif kind == "tsmixer":
                self.time = nn.Sequential(nn.Linear(STEPS, 16), nn.SiLU(), nn.Linear(16, STEPS))
                self.channels = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48),
                                              nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, width))
            else:
                self.dense = nn.Sequential(nn.Linear(STEPS * width, 64), nn.SiLU(),
                                           nn.Dropout(0.2), nn.Linear(64, width))
            self.fusion = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, 96))
            nn.init.normal_(self.fusion[-1].weight, std=0.005)
            nn.init.zeros_(self.fusion[-1].bias)

        def forward(self, values, sequence):
            x = self.input(sequence)
            if kind == "slstm":
                h = scalar_recurrence(x, self.x_gates, self.h_gates, torch)
            elif kind == "tsmixer":
                x = x + self.time(x.transpose(1, 2)).transpose(1, 2)
                h = (x + self.channels(x))[:, -1]
            else:
                h = self.dense(x.flatten(1))
            return self.context.head(self.context.encode(values) + self.fusion(h)).squeeze(1)

    return TemporalModel()


def predict(model, data, torch, shape):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x, sequence).sigmoid()
                          for x, sequence in zip(*(t.split(1024) for t in data), strict=True)]).cpu().numpy().reshape(shape)


def fit(kind, train, validation, y, yv, torch, device):
    torch.manual_seed(917)
    rng = np.random.default_rng(917)
    model = network(torch, train[0].shape[-1], train[1].shape[-1], kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 24, eta_min=0.0001)
    known = np.flatnonzero(y.ravel() >= 0)
    valid = yv >= 0
    target = torch.as_tensor(y.ravel(), device=device, dtype=torch.float32)
    weight = target.new_tensor(np.sqrt((y == 0).sum() / (y == 1).sum()))
    objective = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    best_ap = -1
    for epoch in range(1, 25):
        model.train()
        order = torch.as_tensor(rng.permutation(known), device=device)
        for ids in order.tensor_split((len(order) + 255) // 256):
            optimizer.zero_grad(set_to_none=True)
            objective(model(train[0][ids], train[1][ids]), target[ids]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        scores = predict(model, validation, torch, yv.shape)
        ap = float(average_precision_score(yv[valid], scores[valid]))
        if ap > best_ap:
            best_ap, best_epoch, best_scores = ap, epoch, scores
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"{kind} epoch={epoch:02d} val AP={ap:.5f}", flush=True)
    return best_ap, best_epoch, best_scores, state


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
        parser.error("Example date must match a test window input start")
    grid = Grid.from_image(RAW / rows.image.iloc[0])
    region = grid.region(RAW)
    inside = tiles(region)
    active = inside.any(axis=(-2, -1))
    datasets = prepare(RAW, rows, grid, region, inside[active], active)
    context = context_builder(RAW, rows, grid, inside[active], active, datasets)
    raw_train = context("train")
    mean = np.nanmean(raw_train, axis=(0, 1))
    scale = np.nanstd(raw_train, axis=(0, 1)).clip(min=1e-5)
    raw_sequence = period_features(raw_train)
    seq_mean = np.nanmean(raw_sequence, axis=(0, 1))
    seq_scale = np.nanstd(raw_sequence, axis=(0, 1)).clip(min=1e-5)
    periods = {}

    def inputs(split, tabular):
        starts = datasets[split][0].input_start
        periods.update(zip(starts, period_features(tabular), strict=True))
        current = standardized(tabular, mean, scale)
        series = sequences(periods, starts, seq_mean, seq_scale)
        return (torch.as_tensor(current.reshape(-1, current.shape[-1]), device=device),
                torch.as_tensor(series.reshape(-1, STEPS, series.shape[-1]), device=device))

    train = inputs("train", raw_train)
    validation = inputs("val", context("val"))
    y, yv = datasets["train"][2], datasets["val"][2]
    trials = {name: fit(name, train, validation, y, yv, torch, device) for name in CANDIDATES}
    name = max(trials, key=lambda key: trials[key][0])
    _, epoch, val_scores, state = trials[name]
    threshold = f1_threshold(yv, val_scores)
    print(f"Selected {name} epoch {epoch} threshold {threshold:.6f}", flush=True)
    model = network(torch, train[0].shape[-1], train[1].shape[-1], name).to(device)
    model.load_state_dict(state)
    group, _, truth, recent = datasets["test"]
    scores = predict(model, inputs("test", context("test")), torch, truth.shape)
    result = dict(selected=name, epoch=epoch, patch_size=PATCH, history_steps=STEPS, sequence_bands=SEQUENCE_BANDS,
                  validation_f1_threshold=threshold, candidate_validation_ap={n: t[0] for n, t in trials.items()},
                  val=metrics(yv, val_scores, datasets["val"][3], threshold), test=metrics(truth, scores, recent, threshold))
    result["test"]["mean_window_ap_positive_windows"] = macro_ap(truth, scores)
    folder = export_maps(REPORTS, grid, active, group, truth, scores, threshold, args.sample, name=NAME)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    models = Path("artifacts/models") / NAME
    models.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, architecture=name, context_size=train[0].shape[-1], sequence_size=train[1].shape[-1],
                    threshold=threshold, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                    seq_mean=torch.from_numpy(seq_mean), seq_scale=torch.from_numpy(seq_scale)), models / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
