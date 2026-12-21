from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from chronomorph.backends.mock import MockRenderer
from chronomorph.config import AppConfig, MorphConfig
from chronomorph.morph import (
    blend_frames,
    blend_weights,
    make_transition_mask,
    slerp,
)
from chronomorph.types import Clip, FramePlan, StyleSpec, TimelinePoint


def _cfg(tmp_path, transition: str = "crossfade") -> AppConfig:
    return AppConfig(
        input=tmp_path / "in.mp4",
        output=tmp_path / "out.mp4",
        styles={
            "a": StyleSpec(name="a", prompt="style a"),
            "b": StyleSpec(name="b", prompt="style b"),
        },
        timeline=[TimelinePoint(t=0.0, style="a")],
        backend="mock",
        morph=MorphConfig(transition=transition),
    )


def test_blend_boundaries() -> None:
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 200, dtype=np.uint8)

    assert np.array_equal(blend_frames(a, b, 0.0), a)
    assert np.array_equal(blend_frames(a, b, 1.0), b)
    assert np.array_equal(blend_frames(a, b, -1.0), a)
    assert np.array_equal(blend_frames(a, b, 2.0), b)
    assert blend_frames(a, b, 0.0) is not a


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


def test_blend_with_mask() -> None:
    a = np.zeros((2, 2, 3), dtype=np.uint8)
    b = np.full((2, 2, 3), 200, dtype=np.uint8)
    mask = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)

    out = blend_frames(a, b, 0.3, mask=mask)

    assert out.shape == a.shape
    assert out.dtype == np.uint8
    expected = np.round(mask[..., None] * 200.0).astype(np.uint8)
    assert np.array_equal(out, np.broadcast_to(expected, a.shape))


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


def test_slerp_zero_vector_falls_back_to_lerp() -> None:
    a = np.array([0.0, 0.0])
    b = np.array([2.0, 0.0])

    assert np.allclose(slerp(a, b, 0.5), [1.0, 0.0], atol=1e-6)


def test_blend_weights() -> None:
    out = blend_weights({"a": 1.0, "c": 0.5}, {"b": 1.0, "c": 0.5}, 0.25)

    assert out == pytest.approx({"a": 0.75, "b": 0.25, "c": 0.5})


def test_blend_weights_boundaries_and_zeroes() -> None:
    assert blend_weights({"a": 1.0}, {"b": 1.0}, -1.0) == {"a": 1.0}
    assert blend_weights({"a": 1.0}, {"b": 1.0}, 2.0) == {"b": 1.0}
    assert blend_weights({"a": 0.0}, {}, 0.5) == {}


def test_make_transition_mask_wipe() -> None:
    start = make_transition_mask(12, 20, 0.0, transition="wipe")
    end = make_transition_mask(12, 20, 1.0, transition="wipe")
    mid = make_transition_mask(12, 20, 0.5, transition="wipe")

    assert start.shape == (12, 20)
    assert mid.dtype == np.float32
    assert np.all(start == 0)
    assert np.all(end == 1)
    assert 0.0 <= float(mid.min()) <= float(mid.max()) <= 1.0
    assert float(mid[:, 0].mean()) > float(mid[:, -1].mean())


def test_make_transition_mask_radial() -> None:
    mid = make_transition_mask(21, 21, 0.5, transition="radial")

    assert mid.shape == (21, 21)
    assert float(mid[10, 10]) > float(mid[0, 0])
    assert 0.0 <= float(mid.min()) <= float(mid.max()) <= 1.0


def test_make_transition_mask_errors_and_zero_softness() -> None:
    with pytest.raises(ValueError):
        make_transition_mask(4, 4, 0.5, transition="unknown")
    mask = make_transition_mask(4, 4, 0.5, transition="wipe", softness=0.0)
    assert np.isfinite(mask).all()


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
    cfg = _cfg(tmp_path)

    out = MockRenderer(cfg).render(clip, plan, cfg)

    first = MockRenderer._stylize(frame, "style a")
    second = MockRenderer._stylize(frame, "style b")
    expected = blend_frames(first, second, 0.5)
    assert np.array_equal(out[0], expected)


def test_mock_blends_transition_with_wipe(tmp_path) -> None:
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
    cfg = _cfg(tmp_path, transition="wipe")

    out = MockRenderer(cfg).render(clip, plan, cfg)

    first = MockRenderer._stylize(frame, "style a")
    second = MockRenderer._stylize(frame, "style b")
    mask = make_transition_mask(8, 8, 0.5, transition="wipe")
    expected = blend_frames(first, second, 0.5, mask=mask)
    assert np.array_equal(out[0], expected)
