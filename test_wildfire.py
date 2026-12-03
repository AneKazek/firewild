import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from patch_burden import climate_mean, zone_counts, zone_layout
from patch_burden_image import BANDS, image_zones, monitoring, network as image_count_network, objective
from patch_cnn import CHANNELS, PATCH, encode, patch_labels, tiles
from patch_experiment import blend, macro_ap, spatial_context
from patch_front import fire_front, rank_loss
from patch_hierarchy import shortlist, stitch as stitch_hierarchy, tile_grid
from patch_robust import BAND_COUNT, BAND_INDEX, focal_loss, hide_groups, mark_missing_stats
from patch_segmentation import CORE, HALO, stitch, target_windows, windows
from patch_single import numerical_knots, patch_mean, piecewise_values, standardized, trailing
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

    def test_blend_uses_log_odds_and_macro_ap_excludes_unknowns(self):
        scores = blend({"a": np.array([0.1, 0.5]), "b": np.array([0.9, 0.5])}, {"a": 0.5, "b": 0.5})
        np.testing.assert_allclose(scores, [0.5, 0.5])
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

    def test_quantile_encoding_ignores_missing_and_constant_intervals(self):
        train = np.array([[0, 5, 0, 1], [2, 5, 1, 1], [6, 5, 1, 1]], dtype=np.float32)
        knots = numerical_knots(train)
        np.testing.assert_array_equal(knots[:, [0, -1]], [[2, 6], [5, 5]])
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check the numerical encoder")
        boundaries = torch.tensor([[2., 2., 6.], [5., 5., 5.]])
        x = torch.tensor([[4., 5.], [8., 5.]])
        torch.testing.assert_close(piecewise_values(x, boundaries),
                                   torch.tensor([[[0., 0.5], [0., 0.]], [[0., 1.], [0., 0.]]]))


class RobustnessContract(unittest.TestCase):
    def test_modis_outage_masks_dependent_indices_but_not_weather(self):
        n = BAND_COUNT
        ndvi, vhi, soil = [BAND_INDEX[b] for b in ("ndvi", "vhi", "soil_moisture")]
        raw = np.ones((2, 4 * n), dtype=np.float32)
        raw[0, 3 * n + ndvi] = 0
        mark_missing_stats(raw)
        self.assertTrue(np.isnan(raw[0, [ndvi, n + ndvi, 2 * n + ndvi]]).all())
        self.assertEqual(raw[0, soil], 1)
        x = standardized(raw, np.zeros(4 * n), np.ones(4 * n))
        hidden = hide_groups(x, np.array([[True, False, False], [False, False, False]]), np.zeros(4 * n))
        self.assertFalse(hidden[0, ndvi])  # Natural NoData must never be a reconstruction target.
        self.assertTrue(hidden[0, vhi])
        self.assertEqual(x[0, 4 * n + vhi], 0)
        self.assertEqual(x[0, 3 * n + vhi], 0)
        self.assertEqual(x[0, 4 * n + 3 * n + vhi], 1)  # Coverage of zero is known, not missing.
        self.assertEqual(x[0, soil], 1)
        np.testing.assert_array_equal(x[1], np.ones(8 * n))

    def test_focal_loss_preserves_class_weight_and_emphasizes_hard_examples(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check focal loss")
        target = torch.tensor([0., 1.])
        logits = torch.tensor([-4., -4.], requires_grad=True)
        weight = torch.tensor(5.)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
        torch.testing.assert_close(focal_loss(logits, target, weight, torch, gamma=0), bce)
        focal_loss(logits, target, weight, torch, gamma=2).backward()
        self.assertLess(abs(logits.grad[0]), 0.001)
        self.assertLess(logits.grad[1], -1)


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

    def test_smooth_ap_prefers_positive_above_negatives(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check the ranking objective")
        positive = torch.tensor([True, False, False])
        correct = rank_loss(torch.tensor([10., 0., -10.]), positive, torch)
        inverted = rank_loss(torch.tensor([-10., 0., 10.]), positive, torch)
        self.assertLess(float(correct), 1e-4)
        self.assertAlmostEqual(float(inverted), 2 / 3, places=6)


class SegmentationContract(unittest.TestCase):
    def test_stitch_retains_pixel_coordinates_with_halo_and_partial_edges(self):
        shape = (CORE + 9, 2 * CORE - 1)
        raster = np.arange(np.prod(shape)).reshape(shape)
        patches = windows(raster, -1)
        self.assertEqual(patches.shape, (2, 2, PATCH, PATCH))
        self.assertEqual(patches[0, 1, HALO, 0], raster[0, CORE - HALO])
        core = patches[..., HALO:-HALO, HALO:-HALO]
        active = np.ones((2, 2), dtype=bool)
        np.testing.assert_array_equal(stitch(core[active], active, shape), raster)

    def test_target_keeps_ignores_at_boundaries_and_pixel_labels_inside(self):
        labels = np.zeros((CORE + 1, CORE + 1), dtype=np.uint8)
        labels[1, 1] = labels[1, CORE] = 1
        labels[2, 2] = 255
        region = np.ones_like(labels, dtype=bool)
        region[1, CORE] = False
        target = target_windows(labels, region)
        self.assertEqual(target[0, 0, 1, 1], 1)
        self.assertEqual(target[0, 0, 2, 2], 255)
        self.assertEqual(target[0, 1, 1, 0], 255)
        self.assertEqual(target[1, 1, 1, 1], 255)


class HierarchyContract(unittest.TestCase):
    def test_budget_respects_patch_priority_and_excludes_outside_pixels(self):
        patch = np.array([0.8, 0.9, 0.2])
        pixel = np.array([[[1., 1.], [1., 1.]], [[0.8, 0.7], [0.7, 0.99]], [[1., 1.], [1., 1.]]])
        inside = np.ones(pixel.shape, dtype=bool)
        inside[1, 1, 1] = False
        chosen, mask = shortlist(patch, pixel, inside, area_budget=4, pixel_budget=2)
        np.testing.assert_array_equal(chosen, [1])
        np.testing.assert_array_equal(np.argwhere(mask), [[1, 0, 0], [1, 0, 1]])

    def test_16_and_32_grid_round_trip_with_partial_tiles(self):
        raster = np.arange(41 * 53, dtype=np.float32).reshape(41, 53)
        for size in (16, 32):
            tiled = tile_grid(raster, size)
            active = np.ones(tiled.shape[:2], dtype=bool)
            np.testing.assert_array_equal(stitch_hierarchy(tiled[active], active, raster.shape), raster)


class BurdenContract(unittest.TestCase):
    def test_border_zones_partition_pixels_and_ignore_unknown_labels(self):
        provinces = np.array([[1, 1, 2], [1, 2, 0]], dtype=np.uint8)
        _, _, codes, inside, zones = zone_layout(provinces)
        np.testing.assert_array_equal(codes, [1, 2])
        np.testing.assert_array_equal(inside.sum(axis=(-2, -1)), [3, 2])
        np.testing.assert_array_equal(zones, provinces)
        labels = np.array([[1, 255, 1], [0, 255, 1]], dtype=np.uint8)
        fire, observed = zone_counts(labels, zones, len(codes))
        np.testing.assert_array_equal(fire, [1, 1])
        np.testing.assert_array_equal(observed, [2, 1])

    def test_seasonal_prior_only_uses_provided_completed_reference_dates(self):
        start = pd.Timestamp("2026-08-13")
        historic = pd.Timestamp("2016-08-13")
        index = {historic: ([4], [1.0]), start: ([999], [1.0])}
        np.testing.assert_allclose(climate_mean(index, [historic], start, 1), [2.01])


class ImageBurdenContract(unittest.TestCase):
    def test_image_keeps_positions_and_masks_other_provinces(self):
        provinces = np.array([[1, 1, 2], [1, 2, 0]], dtype=np.uint8)
        region = provinces > 0
        rr, cc, _, inside, _ = zone_layout(provinces)
        data = {b: np.ones(region.sum(), dtype=np.float32) for b in BANDS}
        data["ndvi"] = np.array([0.1, 0.9, 0.8, np.nan, 0.6], dtype=np.float32)
        data["land_cover"] = np.array([1, 2, 3, 4, 5])
        x = image_zones(data, region, rr, cc, inside)
        self.assertGreater(x[0, 0, 0, 1], x[0, 0, 0, 0])
        self.assertEqual(x[0, 0, 1, 0], 0)  # NDVI NoData inside the first province.
        self.assertEqual(x[0, -2, 1, 0], 255)
        self.assertTrue((x[0, :, 0, 2] == 0).all())  # Second province, same patch.
        self.assertEqual(x[1, -1, 0, 2], 3)

    def test_monitoring_uses_area_and_does_not_peek_at_target_coverage(self):
        area = np.array([5, 5, 90])
        y = np.array([[99, 4, 7]])
        pred = np.array([[9, 8, 1]])
        support = np.array([[0.5, 1, 1]])
        result = monitoring(y, pred, support, np.array([[1, 0, 1]]), area)
        self.assertAlmostEqual(result["area_fraction"], 0.10)
        self.assertEqual(result["captured"], 4)
        self.assertEqual(result["observed_total"], 11)
        self.assertEqual(result["no_recent_fire_recall"], 1)

    def test_aggregate_training_ignores_low_coverage_targets(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check spatial training")

        x = torch.zeros((3, len(BANDS) + 2, PATCH, PATCH), dtype=torch.uint8)
        x[:, -2] = 255
        area = torch.full((3,), float(PATCH**2))
        model = image_count_network(torch, 8, True)
        p = model(x, torch.zeros(3, 8), area, torch.tensor([0.0, 5.0, 1.0]))
        self.assertTrue(((p > 0) & (p <= area)).all())
        coverage = torch.tensor([1., 1., 0.5])
        province = torch.tensor([[1., 0.], [0., 1.], [0., 1.]])
        loss = objective(p, torch.tensor([1., 2., 0.]), coverage, province, True)
        torch.testing.assert_close(loss, objective(p, torch.tensor([1., 2., 999.]), coverage, province, True))
        loss.backward()
        self.assertTrue(torch.isfinite(model.image[0].weight.grad).all())


class MultiscalePatchContract(unittest.TestCase):
    def test_subcell_distinguishes_missing_from_low_values(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to pool image patches")
        from patch_multiscale import BANDS as IMAGE_BANDS, subcells

        image = torch.zeros((1, len(CHANNELS), PATCH, PATCH), dtype=torch.uint8)
        image[:, IMAGE_BANDS[0], 5, 9] = 128
        image[:, -2, 4:8, 8:12] = 255
        image[:, -1, 4:8, 8:12] = 3
        pooled = subcells(image)
        self.assertAlmostEqual(pooled[0, 0, 1, 2].item(), 128 / 255)
        self.assertEqual(pooled[0, len(IMAGE_BANDS), 1, 2].item(), 1 / 16)
        self.assertEqual(pooled[0, -15, 1, 2].item(), 1)
        self.assertEqual(pooled[0, :, 2, 1].count_nonzero().item(), 0)

    def test_rank_loss_ignores_unknown_and_cross_window_pairs(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required to check ranking")
        from patch_multiscale import window_rank

        labels = torch.tensor([[1, 0, -1], [1, -1, -1]])
        logits = torch.tensor([[1.0, 0.0, 100.0], [-100.0, 0.0, 0.0]], requires_grad=True)
        loss = window_rank(logits, labels)
        self.assertAlmostEqual(loss.item(), torch.nn.functional.softplus(torch.tensor(-1.)).item())
        loss.backward()
        torch.testing.assert_close(logits.grad[:, 2], torch.zeros(2))
        torch.testing.assert_close(logits.grad[1], torch.zeros(3))


if __name__ == "__main__":
    unittest.main()
