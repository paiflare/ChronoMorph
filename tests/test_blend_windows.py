from __future__ import annotations

import numpy as np
import pytest

from chronomorph.windows import (
    blend_windows,
    crossfade_weights,
    plan_windows,
)


def _stack(value: int, n: int = 4) -> list[np.ndarray]:
    return [np.full((2, 2, 3), value, dtype=np.uint8) for _ in range(n)]


def test_crossfade_weights() -> None:
    weights = crossfade_weights(4)

    assert weights.shape == (4,)
    assert weights.dtype == np.float32
    assert np.all((weights > 0.0) & (weights < 1.0))
    assert np.all(np.diff(weights) > 0)


def test_blend_windows_length_and_edges() -> None:
    windows = [(0, 4), (2, 6)]
    frames = [_stack(0, 4), _stack(200, 4)]

    out = blend_windows(windows, frames, overlap=2)

    assert len(out) == 6
    assert np.array_equal(out[0], frames[0][0])
    assert np.array_equal(out[1], frames[0][1])
    assert np.array_equal(out[4], frames[1][2])
    assert np.array_equal(out[5], frames[1][3])
    for index in (2, 3):
        assert 0 < float(out[index].mean()) < 200


def test_blend_windows_matches_plan_windows() -> None:
    windows = plan_windows(10, window=4, overlap=2)
    frames = [_stack(i * 10, 4) for i in range(len(windows))]

    out = blend_windows(windows, frames, overlap=2)

    assert len(out) == 10


def test_blend_windows_empty() -> None:
    assert blend_windows([], [], 2) == []


def test_blend_windows_small_overlap() -> None:
    windows = [(0, 4), (3, 7)]
    frames = [_stack(0, 4), _stack(100, 4)]

    out = blend_windows(windows, frames, overlap=1)

    assert len(out) == 7


def test_blend_windows_validates_frame_count() -> None:
    with pytest.raises(ValueError):
        blend_windows([(0, 4)], [_stack(0, 3)], overlap=2)
