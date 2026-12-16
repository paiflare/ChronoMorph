from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chronomorph.config import load_config
from chronomorph.schedule import build_plan, ease_smoothstep
from chronomorph.types import StyleSpec, TimelinePoint


def test_single_style_plan(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    plan = build_plan(7, cfg)
    assert len(plan) == 7
    assert plan[0].index == 0
    assert plan[-1].index == 6
    assert all(frame.prompt for frame in plan)
    assert all(frame.s == 0.0 for frame in plan)


def test_multiple_styles_not_implemented(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    cfg = replace(
        cfg,
        styles={
            **cfg.styles,
            "cyber": StyleSpec(name="cyber", prompt="neon cyberpunk"),
        },
        timeline=[
            TimelinePoint(t=0.0, style="anime"),
            TimelinePoint(t=1.0, style="cyber"),
        ],
    )
    with pytest.raises(NotImplementedError, match="день 4"):
        build_plan(7, cfg)


def test_smoothstep_edges() -> None:
    assert ease_smoothstep(0.0) == 0.0
    assert ease_smoothstep(1.0) == 1.0
    assert ease_smoothstep(0.5) == pytest.approx(0.5)
    assert ease_smoothstep(-1.0) == 0.0
    assert ease_smoothstep(2.0) == 1.0
