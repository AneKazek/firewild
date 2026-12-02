import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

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


if __name__ == "__main__":
    unittest.main()
