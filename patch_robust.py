"""Channel indices for the recurrent baseline."""

from patch_cnn import RANGES

BAND_COUNT = len(RANGES)
BAND_INDEX = {name: i for i, name in enumerate(RANGES)}
