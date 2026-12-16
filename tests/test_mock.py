from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chronomorph.backends.mock import MockRenderer
from chronomorph.config import AppConfig
from chronomorph.types import Clip, FramePlan, StyleSpec, TimelinePoint


def _config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        input=tmp_path / "in.mp4",
        output=tmp_path / "out.mp4",
        styles={"a": StyleSpec(name="a", prompt="anime style")},
        timeline=[TimelinePoint(t=0.0, style="a")],
        backend="mock",
        resolution=32,
        fps=8.0,
    )


def _clip_and_plan(prompt: str, frames: int = 3) -> tuple[Clip, list[FramePlan]]:
    rng = np.random.default_rng(0)
    images = [
        rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(frames)
    ]
    clip = Clip(frames=images, fps=8.0)
    plan = [
        FramePlan(index=index, time=index / 8.0, prompt=prompt)
        for index in range(frames)
    ]
    return clip, plan


def test_render_keeps_count_shape_and_dtype(tmp_path: Path) -> None:
    clip, plan = _clip_and_plan("anime style")
    frames = MockRenderer(_config(tmp_path)).render(clip, plan, _config(tmp_path))

    assert len(frames) == clip.n_frames
    for frame in frames:
        assert frame.shape == (32, 32, 3)
        assert frame.dtype == np.uint8


def test_render_is_deterministic(tmp_path: Path) -> None:
    clip, plan = _clip_and_plan("anime style")
    renderer = MockRenderer(_config(tmp_path))

    first = renderer.render(clip, plan, _config(tmp_path))
    second = renderer.render(clip, plan, _config(tmp_path))

    for a, b in zip(first, second):
        assert np.array_equal(a, b)


def test_render_depends_on_prompt(tmp_path: Path) -> None:
    clip, plan_a = _clip_and_plan("anime style")
    _, plan_b = _clip_and_plan("neon cyberpunk")

    renderer = MockRenderer(_config(tmp_path))
    frames_a = renderer.render(clip, plan_a, _config(tmp_path))
    frames_b = renderer.render(clip, plan_b, _config(tmp_path))

    diff = np.abs(
        frames_a[0].astype(np.float32) - frames_b[0].astype(np.float32)
    ).mean()
    assert diff > 0.5


def test_render_reports_progress(tmp_path: Path) -> None:
    clip, plan = _clip_and_plan("anime style")
    calls: list[tuple[int, int, float]] = []

    MockRenderer(_config(tmp_path)).render(
        clip, plan, _config(tmp_path), progress=lambda *args: calls.append(args)
    )

    assert len(calls) == clip.n_frames
    assert calls[-1][1] == clip.n_frames


def test_render_rejects_mismatched_plan(tmp_path: Path) -> None:
    clip, plan = _clip_and_plan("anime style", frames=3)
    with pytest.raises(ValueError):
        MockRenderer(_config(tmp_path)).render(clip, plan[:2], _config(tmp_path))
