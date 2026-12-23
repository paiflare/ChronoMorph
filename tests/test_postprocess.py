from __future__ import annotations

import numpy as np

from chronomorph.config import PostprocessConfig
from chronomorph.postprocess import apply, interpolate_linear, match_color


def test_apply_noop_when_disabled() -> None:
    frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (10, 20, 30)]

    out = apply(frames, PostprocessConfig())

    assert len(out) == len(frames)
    assert all(np.array_equal(a, b) for a, b in zip(out, frames))


def test_match_color_pulls_b_toward_a() -> None:
    a = np.full((8, 8, 3), (100, 50, 200), dtype=np.uint8)
    b = np.full((8, 8, 3), (10, 20, 30), dtype=np.uint8)

    out = match_color(a, b)

    assert out.shape == b.shape
    assert out.dtype == np.uint8
    assert np.allclose(out.mean(axis=(0, 1)), a.mean(axis=(0, 1)), atol=5)


def test_interpolate_linear_doubles_frames() -> None:
    frames = [np.full((4, 4, 3), value, dtype=np.uint8) for value in (0, 100, 200)]

    out = interpolate_linear(frames, factor=2)

    assert len(out) == 5
    assert np.array_equal(out[0], frames[0])
    assert np.array_equal(out[-1], frames[-1])
    assert abs(float(out[1].mean()) - 50.0) <= 2.0


def test_apply_color_keeps_count() -> None:
    frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (100, 10, 200)]

    out = apply(frames, PostprocessConfig(color=True))

    assert len(out) == 3
    assert all(frame.dtype == np.uint8 for frame in out)


def test_apply_upscale_doubles_size() -> None:
    frames = [np.full((8, 8, 3), 120, dtype=np.uint8)]

    out = apply(frames, PostprocessConfig(upscale=True))

    assert len(out) == 1
    assert out[0].shape == (16, 16, 3)
    assert out[0].dtype == np.uint8


def test_apply_rife_doubles_frame_count() -> None:
    frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (0, 100, 200)]

    out = apply(frames, PostprocessConfig(rife=True))

    assert len(out) == 5
    assert np.array_equal(out[0], frames[0])
    assert np.array_equal(out[-1], frames[-1])


def test_match_color_shape_mismatch_raises() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.zeros((5, 4, 3), dtype=np.uint8)

    import pytest

    with pytest.raises(ValueError):
        match_color(a, b)
