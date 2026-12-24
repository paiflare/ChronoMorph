from __future__ import annotations

import math

import numpy as np
import pytest

from chronomorph.metrics import psnr, structure


def test_psnr_identical_is_large() -> None:
    a = np.zeros((8, 8), dtype=np.float32)
    value = psnr(a, a)

    assert math.isinf(value) or value >= 100.0


def test_psnr_different_is_finite_and_smaller() -> None:
    a = np.zeros((8, 8), dtype=np.float32)
    b = np.full((8, 8), 255.0, dtype=np.float32)

    value = psnr(a, b)

    assert math.isfinite(value)
    assert value < 100.0


def test_psnr_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        psnr(np.zeros((4, 4), dtype=np.float32), np.zeros((5, 4), dtype=np.float32))


def test_structure_identical_beats_different() -> None:
    original = [np.full((8, 8, 3), 50, dtype=np.uint8) for _ in range(3)]
    same = [frame.copy() for frame in original]
    different = [np.full((8, 8, 3), 200, dtype=np.uint8) for _ in original]

    high = structure(original, same)["psnr"]
    low = structure(original, different)["psnr"]

    assert high >= 50.0
    assert low < high
