"""Measure inference-time reliance on components of the frozen Patch Fire Sweep Encoder."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from patch_cnn import metrics, tiles
from patch_experiment import macro_ap
from patch_fire_history import BANDS, calibration_covariates, extract
from patch_fire_sweep import HEAD, LAGS, LAG_START, LAG_WIDTH, calibrated, evaluate_checkpoint, network, predict
from patch_single import standardized
from wildfire import RAW, REPORTS, Grid, load_manifest


def feature_groups():
    # Order matches patch_fire_history.extract(), histories(), and analog_risk().
    land = 3 * len(BANDS)
    history = LAG_START + LAGS * LAG_WIDTH
    groups = {name: tuple(range(3 * i, 3 * i + 3)) for i, name in enumerate(BANDS)}
    groups.update(land_cover=tuple(range(land, land + 17)),
                  coordinates_area=tuple(range(land + 17, land + 20)),
                  season=(land + 20, land + 21), island_fire_severity=(LAG_START - 1,))
    for i in range(LAGS):
        start = LAG_START + i * LAG_WIDTH
        groups[f'lag_{i}'] = tuple(range(start, start + LAG_WIDTH))
    groups.update(climate_history=tuple(range(history, history + 11)),
                  historical_fire_rates=tuple(range(history + 11, history + 17)),
                  hydroclimate_analogs=tuple(range(history + 17, history + 21)))
    return groups


def missing_features(x, columns):
    """Match standardized()'s representation of missing data: value and known bit both zero."""
    width = x.shape[-1] // 2
    result = x.clone()
    result[..., [*columns, *(width + j for j in columns)]] = 0
    return result


def zero_output(_module, _args, output):
    if isinstance(output, tuple):  # MultiheadAttention returns (activation, weights).
        return torch.zeros_like(output[0]), output[1]
    return torch.zeros_like(output)


def intervene(model, x, name):
    temporal = model.project
    modules = {
        'no_temporal': (temporal.fusion,), 'no_attention': (temporal.encoder.self_attn,),
        'no_temporal_ffn': (temporal.encoder.linear2,), 'no_patch_query': (temporal.query,),
        'no_local_cnn': (model.local,), 'no_coarse_cnn': (model.coarse,),
        'no_spatial_context': (model.local, model.coarse),
    }
    if name == 'checkpoint':
        return predict(model, x)
    if name == 'no_position':
        handles = [temporal.encoder.register_forward_pre_hook(lambda _, args: (args[0] - temporal.positions,))]
    elif name == 'no_direct_spatial_path':
        def zero_direct(_, args):
            z = args[0].clone()
            z[:, :32] = 0
            return (z,)
        handles = [model.output.register_forward_pre_hook(zero_direct)]
    else:
        handles = [module.register_forward_hook(zero_output) for module in modules[name]]
    try:
        return predict(model, x)
    finally:
        for handle in handles:
            handle.remove()


def window_scores(y, scores, selected, threshold):
    y, scores = y[selected], scores[selected]
    positive, alarm = y == 1, scores >= threshold
    tp = int((positive & alarm).sum())
    fp = int((~positive & alarm).sum())
    fn = int((positive & ~alarm).sum())
    return dict(patches=len(y), positives=int(positive.sum()), tp=tp, fp=fp, fn=fn,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                ap=float(average_precision_score(y, scores)) if positive.any() else None)


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/models/patch_fire_sweep_encoder/model.pt'))
    parser.add_argument('--out', type=Path, default=REPORTS / 'patch_fire_sweep_encoder_ablation')
    args = parser.parse_args()
    torch.set_num_threads(4)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ck['head'] != HEAD or ck.get('pattern_context', False) or not np.isscalar(ck['slope']):
        parser.error('Expected the retained Patch Fire Sweep Encoder checkpoint')
    rows = load_manifest(args.raw)
    test = rows.split.to_numpy() == 'test'
    grid = Grid.from_image(args.raw / rows.image.iloc[0])
    inside = tiles(grid.region(args.raw))
    active = inside.any(axis=(-2, -1))
    raw, truth, prior, _, _ = extract(rows, grid, active, inside[active], analog=True, raw_path=args.raw)
    activity = calibration_covariates(prior, rows.target_end.to_numpy())[test]
    x = torch.from_numpy(standardized(raw[test], ck['mean'].numpy(), ck['scale'].numpy()))
    y, recent = truth[test], prior[test]
    prior_known = np.isfinite(raw[test, :, LAG_START])
    groups = feature_groups()
    width = raw.shape[-1]
    assert sorted(i for columns in groups.values() for i in columns) == list(range(width))
    model = network(ck['width'], active).eval()
    model.load_state_dict(ck['state'])
    threshold = ck['threshold']
    results, windows, slices = [], [], []
    dates = rows.loc[test, 'target_start'].dt.strftime('%Y-%m-%d').tolist()
    known = y >= 0
    # Paired moving-block bootstrap over adjacent benchmark windows, not over individual patches.
    rng = np.random.default_rng(917)
    block = min(3, len(dates))
    starts = rng.integers(len(dates) - block + 1, size=(300, (len(dates) + block - 1) // block))
    resamples = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :len(dates)]

    def bootstrap(scores):
        sampled = np.empty((len(resamples), 2))
        for i, ids in enumerate(resamples):
            m = window_scores(y[ids], scores[ids], known[ids], threshold)
            sampled[i] = [m['ap'], m['f1']]
        return sampled

    def record(name, category, scores):
        assert scores.shape == y.shape and np.isfinite(scores).all(), name
        value = metrics(y, scores, recent, threshold)
        value['mean_window_ap'] = macro_ap(y, scores)
        reference = results[0] if results else value
        delta = bootstrap(scores) - reference_bootstrap
        interval = np.nanpercentile(delta, [2.5, 97.5], axis=0)
        results.append(dict(variant=name, category=category, **value,
                            delta_ap=value['average_precision'] - reference['average_precision'],
                            delta_f1=value['f1'] - reference['f1'],
                            delta_ap_p025=interval[0, 0], delta_ap_p975=interval[1, 0],
                            delta_f1_p025=interval[0, 1], delta_f1_p975=interval[1, 1]))
        for i, date in enumerate(dates):
            windows.append(dict(variant=name, target_start=date,
                                **window_scores(y[i], scores[i], known[i], threshold)))
        for label, mask in [('previous_detection', prior_known & (recent > 0)),
                            ('no_previous_detection', prior_known & (recent == 0)),
                            ('previous_observation_missing', ~prior_known)]:
            slices.append(dict(variant=name, slice=label, **window_scores(y, scores, known & mask, threshold)))
        print(f"{name}: AP={value['average_precision']:.6f} F1={value['f1']:.6f}", flush=True)

    def calibrate(p, *, weight=ck['weight'], slope=ck['slope']):
        return calibrated(p, weight, activity, slope)

    with torch.backends.mkldnn.flags(enabled=False):
        p = predict(model, x)
        reference = calibrate(p)
        replay, _ = evaluate_checkpoint(ck, rows, raw, truth, prior, active)
        np.testing.assert_array_equal(reference, replay)
        reference_bootstrap = bootstrap(reference)
        record('checkpoint', 'baseline', reference)
        for name in ('no_temporal', 'no_attention', 'no_temporal_ffn', 'no_patch_query', 'no_position',
                     'no_local_cnn', 'no_coarse_cnn', 'no_direct_spatial_path', 'no_spatial_context'):
            record(name, 'architecture', calibrate(intervene(model, x, name)))
        for name, columns in groups.items():
            record(f'no_{name}', 'features', calibrate(predict(model, missing_features(x, columns))))
        lag_columns = tuple(j for i in range(LAGS) for j in groups[f'lag_{i}'])
        record('no_all_fire_lags', 'features', calibrate(predict(model, missing_features(x, lag_columns))))
        without_flags = x.clone()
        without_flags[..., width:] = 0
        record('no_availability_indicators', 'features', calibrate(predict(model, without_flags)))
        record('no_activity_shift', 'calibration', calibrate(p, slope=0.))
        record('no_class_weight_correction', 'calibration', calibrate(p, weight=1.))
        record('raw_sigmoid', 'calibration', p)
        all_fire = (*lag_columns, *groups['island_fire_severity'], *groups['historical_fire_rates'],
                    *groups['hydroclimate_analogs'], *groups['burned_area'])
        record('no_fire_history_and_activity', 'combined',
               calibrate(predict(model, missing_features(x, all_fire)), slope=0.))

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'metrics.csv', results)
    write_csv(args.out / 'windows.csv', windows)
    write_csv(args.out / 'slices.csv', slices)
    summary = dict(checkpoint=str(args.checkpoint), sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   torch_version=str(torch.__version__), device='cpu', threshold=threshold,
                   epochs_trained=0, validation_retuned=False, test_windows=dates,
                   missing_feature_encoding='standardized value 0; known indicator 0',
                   bootstrap=dict(seed=917, resamples=len(resamples), adjacent_windows_per_block=block),
                   variants=results)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Reports: {args.out}', flush=True)


if __name__ == '__main__':
    main()
