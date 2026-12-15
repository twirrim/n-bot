import numpy as np

from training.envs import shaping_potential


def _blstats(depth: int, xp: int) -> np.ndarray:
    stats = np.zeros(27, dtype=np.int64)
    stats[12] = depth
    stats[18] = xp
    return stats


def test_progress_only_potential_is_unchanged():
    assert shaping_potential(0.0154, _blstats(2, 3), dense=False) == 0.0154


def test_dense_potential_grows_before_the_first_milestone():
    start = shaping_potential(0.0, _blstats(1, 1), dense=True)
    more_xp = shaping_potential(0.0, _blstats(1, 3), dense=True)
    deeper = shaping_potential(0.0, _blstats(2, 1), dense=True)
    assert start == 0.0
    assert more_xp > start
    assert deeper > start
