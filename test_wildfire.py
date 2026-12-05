import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from patch_cnn import CHANNELS, PATCH, encode, patch_labels, tiles
from patch_experiment import macro_ap, spatial_context
from patch_front import fire_front
from patch_single import patch_mean, standardized, trailing
from patch_temporal import STEPS, network as temporal_network, sequences
from wildfire import AUX, Grid, condition, make_features, period_index, validate_windows


def periods():
    starts = pd.date_range("2025-08-01", periods=3, freq="16D")
    return pd.DataFrame(dict(date=starts.strftime("%Y%m%d"), input_start=starts,
                             input_end=starts + pd.Timedelta(days=16), target_start=starts + pd.Timedelta(days=16),
                             target_end=starts + pd.Timedelta(days=32), split="val"))


class ForecastContract(unittest.TestCase):
    def test_rejects_shifted_or_shortened_horizon(self):
        validate_windows(periods())
        for column in ("target_start", "target_end"):
            rows = periods()
            rows.loc[1, column] -= pd.Timedelta(days=1)
            with self.assertRaises(ValueError):
                validate_windows(rows)

    def test_features_need_only_the_previous_mask_and_do_not_bridge_a_gap(self):
        rows = periods().assign(image="input.tif", **dict.fromkeys(AUX, "aux.tif"))
        rows["mask"] = ["known.tif", "unavailable_at_forecast.tif", "also_future.tif"]
        row = SimpleNamespace(**rows.iloc[1].to_dict())
        shape = (2, 2)
        reference = {"stats": np.zeros((23, 2, 2, 4), dtype=np.float32), "history_fire": np.zeros(4)}
        region = np.ones(shape, dtype=bool)
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            transform = from_origin(110, 1, 0.01, 0.01)
            for name, array, nodata in (
                ("input.tif", np.ones((4, *shape), dtype=np.float32), -9999),
                ("aux.tif", np.ones((1, *shape), dtype=np.float32), -9999),
                ("known.tif", np.array([[[1, 255], [0, 0]]], dtype=np.uint8), 255),
            ):
                with rasterio.open(raw / name, "w", driver="GTiff", width=shape[1], height=shape[0],
                                   count=len(array), crs="EPSG:4326", transform=transform,
                                   dtype=array.dtype, nodata=nodata) as dst:
                    dst.write(array)
            grid = Grid.from_image(raw / row.image)
            features = make_features(raw, grid, row, period_index(rows), region, reference)
            np.testing.assert_allclose(features["previous_fire"], [1, np.nan, 0, 0], equal_nan=True)
            np.testing.assert_allclose(features["recent_fire"], 1 / 3)
            np.testing.assert_allclose(features["rain_32d"], 2)
            gap = make_features(raw, grid, row, period_index(rows.iloc[1:]), region, reference)
            self.assertTrue(np.isnan(gap["previous_fire"]).all())
            self.assertTrue(np.isnan(gap["rain_32d"]).all())

    def test_condition_clips_extremes_and_preserves_missing_values(self):
        x = np.array([0, 1.5, 3, np.nan, 1])
        np.testing.assert_allclose(condition(x, np.ones(5), np.array([2, 2, 2, 2, 1]), 0.02),
                                   [0, 50, 100, np.nan, np.nan], equal_nan=True)


class PatchContract(unittest.TestCase):
    def test_nonoverlapping_tiles_keep_partial_edges_and_ignore_unknown(self):
        area = np.ones((PATCH + 1, 2 * PATCH), dtype=bool)
        area[-1, :PATCH] = False
        labels = np.zeros(area.shape, dtype=np.uint8)
        labels[0, PATCH - 1] = 1
        labels[-1, :PATCH] = 1  # Fire outside the study area does not count.
        labels[0:7, PATCH:] = 255  # 7/32 unknown: not eligible as a negative.
        np.testing.assert_array_equal(patch_labels(tiles(labels, 255), tiles(area)), [[1, -1], [-1, 0]])
        labels[0, PATCH] = 1  # A known positive takes precedence over poor coverage.
        np.testing.assert_array_equal(patch_labels(tiles(labels, 255), tiles(area)), [[1, 1], [-1, 0]])

    def test_input_nodata_is_distinct_from_valid_values_and_clipping(self):
        np.testing.assert_array_equal(encode(np.array([np.nan, -1, 0, 0.5, 1, 2]), 0, 1),
                                      [0, 1, 1, 128, 255, 255])


class PatchExperimentContract(unittest.TestCase):
    def test_neighbor_summary_ignores_padding_and_does_not_wrap(self):
        active = np.array([[True, True, False, False, True]])
        mean, peak = spatial_context(np.array([0.2, 0.6, 1.0]), active)
        np.testing.assert_allclose(mean, [0.4, 0.4, 1.0])
        np.testing.assert_allclose(peak, [0.6, 0.6, 1.0])

    def test_macro_ap_excludes_unknowns(self):
        truth = [[-1, 1, 0], [0, 1, 0], [0, 0, -1]]
        self.assertAlmostEqual(macro_ap(np.array(truth), np.array([[1, 0.9, 0.2], [0.8, 0.7, 0.3], [0, 0, 1]])), 0.75)


class ClimateContextContract(unittest.TestCase):
    def test_antecedent_window_cannot_read_future_or_bridge_missing_dates(self):
        end = pd.Timestamp("2025-08-17")
        lag = pd.Timedelta(days=16)
        x = {end - 2 * lag: np.array([3.0]), end: np.array([5.0]), end + lag: np.array([99.0])}
        np.testing.assert_allclose(trailing(x, end, 3).ravel(), [5, np.nan, 3], equal_nan=True)

    def test_patch_weather_and_missing_indicator_exclude_outside_region(self):
        r = np.array([[2.0, np.nan, 100.0]])
        inside = tiles(np.array([[True, True, False]]))
        active = inside.any(axis=(-2, -1))
        np.testing.assert_array_equal(patch_mean(r, inside[active], active), [2])
        x = np.array([[np.nan, 8, 2]], dtype=np.float32)
        np.testing.assert_array_equal(standardized(x, [1, 4, np.nan], [1, 2, 1]), [[0, 2, 0, 0, 1, 0]])



class TemporalContract(unittest.TestCase):
    def test_sequences_preserve_gaps_and_exclude_future(self):
        start = pd.Timestamp("2025-08-17")
        lag = pd.Timedelta(days=16)
        periods = {start - 2 * lag: np.array([[3.0]], dtype=np.float32),
                   start: np.array([[5.0]], dtype=np.float32),
                   start + lag: np.array([[99.0]], dtype=np.float32)}
        encoded = sequences(periods, [start], [0], [1])
        self.assertEqual(encoded.shape, (1, 1, STEPS, 2))
        np.testing.assert_array_equal(encoded[0, 0, -3:], [[3, 1], [0, 0], [5, 1]])
        self.assertFalse(encoded[0, 0, :-3].any())

    def test_scalar_recurrence_keeps_large_gates_finite(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check recurrence")
        model = temporal_network(torch, 4, 2, "slstm")
        with torch.no_grad():
            model.x_gates.bias.fill_(500)
        sequence = torch.zeros((2, STEPS, 2), requires_grad=True)
        scores = model(torch.zeros((2, 4)), sequence)
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        self.assertTrue(torch.isfinite(sequence.grad).all())


class FireFrontContract(unittest.TestCase):
    def test_front_distance_distinguishes_no_detection_from_no_observation(self):
        active = np.array([[True, True, False, True]])
        area = np.full(3, 100, dtype=np.float32)
        counts = np.array([3, 0, 0], dtype=np.float32)
        np.testing.assert_allclose(fire_front(counts / area, area, area, active)[:, 2], np.log1p([0, 1, 3]))
        self.assertTrue(np.isfinite(fire_front(np.zeros(3), area, area, active)).all())
        self.assertTrue(np.isnan(fire_front(np.zeros(3), np.zeros(3), area, active)).all())

class CausalArchiveContract(unittest.TestCase):
    def test_history_excludes_targets_that_have_not_ended(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required by the archive pipeline")
        from patch_fire_history import histories

        starts = np.arange(np.datetime64("2023-07-01"), np.datetime64("2023-08-20"), np.timedelta64(16, "D"))
        ends = starts + np.timedelta64(32, "D")
        means = np.broadcast_to(np.arange(len(starts), dtype=np.float32)[:, None, None], (len(starts), 1, 4))
        target = np.zeros((len(starts), 1), dtype=np.int8)
        target[1:] = 1
        features = histories(means, target, ends, starts, np.arange(len(starts)), np.ones((1, 1), bool))
        self.assertTrue(np.isnan(features[1, 0, -6]))
        self.assertEqual(features[2, 0, -6], 0)
        self.assertEqual(features[3, 0, -6], 0.5)

    def test_analogs_exclude_recent_and_unknown_targets(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required by the archive pipeline")
        from patch_fire_history import analog_risk

        starts = np.array(["2021-07-01", "2022-07-01", "2023-06-24", "2023-07-10"], dtype="datetime64[D]")
        labels = np.array([[1], [-1], [0], [0]])
        state = np.zeros((len(starts), 1, 6), dtype=np.float32)
        risks = analog_risk(state, labels, starts, starts + np.timedelta64(32, "D"), np.zeros(4))
        self.assertTrue(np.isnan(risks[0]).all())
        np.testing.assert_array_equal(risks[-1, 0], [1, 1, 1, 0])


    def test_subpatch_fire_density_preserves_quadrant_and_missing_support(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required by the archive pipeline")
        from patch_fire_history import subpatch_features

        bands = {key: np.zeros((32, 32), dtype=np.float32)
                 for key in ("ndvi", "lst", "soil_moisture", "peatland", "burned_area")}
        previous = np.ones((1, 32, 32), dtype=np.uint8)
        previous[:, :16, 16:] = 255
        previous[:, 16:, :16] = 0
        result = subpatch_features(bands, previous, np.ones_like(previous, bool), np.ones((1, 1), bool))
        np.testing.assert_allclose(result[0, -4:], [0, np.log1p(1000), np.nan, 0], equal_nan=True)


    def test_pixel_transitions_require_both_observations(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required by the archive pipeline")
        from patch_fire_history import observed_transitions

        current = np.array([[[255, 255], [1, 255]]], dtype=np.uint8)
        earlier = np.array([[[1, 255], [255, 0]]], dtype=np.uint8)
        active = np.ones((1, 1), dtype=bool)
        np.testing.assert_allclose(observed_transitions(current, earlier, active),
                                   np.full((1, 6), np.log1p(1000 / 3)), rtol=1e-6)
        self.assertTrue(np.isnan(observed_transitions(current, None, active)).all())

    def test_hotspot_proximity_crosses_patch_edges_without_wrap(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required by the archive pipeline")
        from patch_fire_history import hotspot_proximity

        prior = np.ones((3, 32, 32), dtype=np.uint8)
        prior[0, 16, -1] = 255
        distances = hotspot_proximity(prior, np.ones_like(prior, bool), np.ones((1, 3), bool))
        self.assertGreater(distances[1, 0], 0)
        self.assertEqual(distances[2, 0], 0)
        self.assertGreater(distances[2, -1], 0)


class EncoderContract(unittest.TestCase):
    def test_no_lag_observations_still_produce_one_finite_score_per_land_patch(self):
        import torch
        from patch_fire_sweep import LAGS, LAG_START, LAG_WIDTH, network

        active = np.array([[True, False, True], [True, True, False]])
        width = 2 * (LAG_START + LAGS * LAG_WIDTH)
        model = network(width, active).eval()
        x = torch.zeros(2, active.sum(), width)
        scores = model(x)
        self.assertEqual(scores.shape, (2, 4))
        self.assertTrue(torch.isfinite(scores).all())
        torch.testing.assert_close(scores[:1], model(x[:1]))


class AblationContract(unittest.TestCase):
    def test_feature_intervention_preserves_unselected_values_and_original_input(self):
        import torch
        from patch_fire_ablation import feature_groups, missing_features

        groups = feature_groups()
        self.assertEqual(sorted(i for group in groups.values() for i in group), list(range(119)))
        x = torch.arange(1., 239.).reshape(1, 1, 238)
        original = x.clone()
        a = missing_features(x, groups["lag_0"])
        expected = [*groups["lag_0"], *(i + 119 for i in groups["lag_0"])]
        self.assertEqual((a != original).flatten().nonzero().flatten().tolist(), expected)
        self.assertEqual(torch.count_nonzero(a[..., expected]).item(), 0)
        torch.testing.assert_close(x, original)

    def test_temporary_interventions_use_the_intended_paths(self):
        import torch
        from patch_fire_ablation import intervene
        from patch_fire_field import FireField
        from patch_fire_sweep import network, predict

        torch.manual_seed(917)
        active = np.ones((2, 3), dtype=bool)
        model = network(238, active).eval()
        with torch.no_grad():
            model.project.fusion.weight.fill_(0.1)
        x = torch.randn(2, active.sum(), 238)
        base = FireField(238, active)
        base.project = model.project.project
        base.local, base.coarse, base.output = model.local, model.coarse, model.output
        original = predict(model, x)
        np.testing.assert_array_equal(intervene(model, x, "no_temporal"), predict(base, x))
        for variant in ("no_attention", "no_temporal_ffn", "no_patch_query", "no_position", "no_local_cnn",
                        "no_coarse_cnn", "no_direct_spatial_path", "no_spatial_context"):
            with self.subTest(variant=variant):
                self.assertFalse(np.array_equal(intervene(model, x, variant), original))
                np.testing.assert_array_equal(predict(model, x), original)


if __name__ == "__main__":
    unittest.main()
