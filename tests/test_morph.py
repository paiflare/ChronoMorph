from __future__ import annotations

import math

import numpy as np
import pytest

from chronomorph.backends.mock import MockRenderer
from chronomorph.config import AppConfig
from chronomorph.morph import blend_frames, slerp
from chronomorph.types import Clip, FramePlan, StyleSpec, TimelinePoint


def test_blend_boundaries() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 200, dtype=np.uint8)

    assert np.array_equal(blend_frames(a, b, 0.0), a)
    assert np.array_equal(blend_frames(a, b, 1.0), b)
    assert np.array_equal(blend_frames(a, b, -1.0), a)
    assert np.array_equal(blend_frames(a, b, 2.0), b)


def test_blend_midpoint() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 200, dtype=np.uint8)

    mid = blend_frames(a, b, 0.5)

    assert mid.shape == a.shape
    assert mid.dtype == np.uint8
    assert abs(float(mid.mean()) - 100.0) <= 2.0


def test_blend_shape_mismatch() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.zeros((5, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        blend_frames(a, b, 0.5)


def test_slerp_unit_vectors() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    mid = slerp(a, b, 0.5)

    assert math.isclose(float(np.linalg.norm(mid)), 1.0, abs_tol=1e-6)
    assert np.allclose(mid, [math.sqrt(0.5), math.sqrt(0.5)], atol=1e-6)
    assert np.allclose(slerp(a, b, 0.0), a, atol=1e-6)
    assert np.allclose(slerp(a, b, 1.0), b, atol=1e-6)


def test_slerp_collinear_falls_back_to_lerp() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([2.0, 0.0])

    assert np.allclose(slerp(a, b, 0.5), [1.5, 0.0], atol=1e-6)


def test_mock_blends_transition(tmp_path) -> None:
    frame = np.full((8, 8, 3), 100, dtype=np.uint8)
    clip = Clip(frames=[frame], fps=8.0)
    plan = [
        FramePlan(
            index=0,
            time=0.0,
            s=0.5,
            prompt="style a",
            prompt_b="style b",
        )
    ]
    cfg = AppConfig(
        input=tmp_path / "in.mp4",
        output=tmp_path / "out.mp4",
        styles={
            "a": StyleSpec(name="a", prompt="style a"),
            "b": StyleSpec(name="b", prompt="style b"),
        },
        timeline=[TimelinePoint(t=0.0, style="a")],
        backend="mock",
    )

    out = MockRenderer(cfg).render(clip, plan, cfg)

    first = MockRenderer._stylize(frame, "style a")
    second = MockRenderer._stylize(frame, "style b")
    expected = blend_frames(first, second, 0.5)
    assert np.array_equal(out[0], expected)
