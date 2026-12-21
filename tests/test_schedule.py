from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chronomorph.config import load_config
from chronomorph.schedule import (
    build_plan,
    ease_cosine,
    ease_in_cubic,
    ease_in_out_cubic,
    ease_out_cubic,
    ease_smoothstep,
)
from chronomorph.types import StyleSpec, TimelinePoint


def test_single_style_plan(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    plan = build_plan(7, cfg)
    assert len(plan) == 7
    assert plan[0].index == 0
    assert plan[-1].index == 6
    assert all(frame.prompt for frame in plan)
    assert all(frame.s == 0.0 for frame in plan)


def test_multiple_styles_transition(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    cfg = replace(
        cfg,
        fps=8.0,
        styles={
            **cfg.styles,
            "cyber": StyleSpec(name="cyber", prompt="neon cyberpunk"),
        },
        timeline=[
            TimelinePoint(t=0.0, style="anime"),
            TimelinePoint(t=1.0, style="cyber"),
        ],
    )

    plan = build_plan(9, cfg)

    assert len(plan) == 9
    assert plan[0].prompt == cfg.styles["anime"].prompt
    assert plan[0].s == 0.0
    assert plan[4].prompt == cfg.styles["anime"].prompt
    assert plan[4].prompt_b == cfg.styles["cyber"].prompt
    assert plan[4].s == pytest.approx(0.5, abs=0.05)
    s_values = [frame.s for frame in plan[1:8]]
    assert all(a <= b + 1e-9 for a, b in zip(s_values, s_values[1:]))
    assert plan[8].prompt == cfg.styles["cyber"].prompt
    assert plan[8].prompt_b == ""


def test_three_styles_and_edges(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    cfg = replace(
        cfg,
        fps=8.0,
        morph=replace(cfg.morph, easing="linear"),
        styles={
            **cfg.styles,
            "gta": StyleSpec(name="gta", prompt="gtav style"),
            "arcane": StyleSpec(name="arcane", prompt="arcane style"),
            "pixel": StyleSpec(name="pixel", prompt="pixel_art"),
        },
        timeline=[
            TimelinePoint(t=0.0, style="gta"),
            TimelinePoint(t=2.0, style="arcane"),
            TimelinePoint(t=4.0, style="pixel"),
        ],
    )

    plan = build_plan(33, cfg)

    assert plan[0].prompt == "gtav style"
    assert plan[0].prompt_b == ""
    assert plan[8].prompt == "gtav style"
    assert plan[8].prompt_b == "arcane style"
    assert plan[8].s == pytest.approx(0.5, abs=0.05)
    assert plan[16].prompt == "arcane style"
    assert plan[16].prompt_b == "pixel_art"
    assert plan[16].s == pytest.approx(0.0, abs=1e-6)
    assert plan[32].prompt == "pixel_art"
    assert plan[32].prompt_b == ""
    assert plan[32].s == 0.0


def test_linear_easing(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    cfg = replace(
        cfg,
        fps=4.0,
        morph=replace(cfg.morph, easing="linear"),
        timeline=[
            TimelinePoint(t=0.0, style="anime"),
            TimelinePoint(t=2.0, style="arcane"),
        ],
    )

    plan = build_plan(9, cfg)

    assert plan[2].s == pytest.approx(0.25, abs=0.05)


def test_new_easing_functions() -> None:
    for func in (ease_in_cubic, ease_out_cubic, ease_in_out_cubic, ease_cosine):
        assert func(0.0) == pytest.approx(0.0)
        assert func(1.0) == pytest.approx(1.0)
        assert func(-1.0) == pytest.approx(0.0)
        assert func(2.0) == pytest.approx(1.0)
        assert 0.0 <= func(0.25) <= 1.0

    assert ease_in_cubic(0.5) == pytest.approx(0.125)
    assert ease_out_cubic(0.5) == pytest.approx(0.875)
    assert ease_in_out_cubic(0.5) == pytest.approx(0.5)
    assert ease_cosine(0.5) == pytest.approx(0.5)


def test_build_plan_lora_mode_populates_loras(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    cfg = replace(
        cfg,
        fps=8.0,
        morph=replace(cfg.morph, mode="lora", easing="linear"),
    )

    plan = build_plan(33, cfg)

    assert plan[0].loras == {}
    assert plan[8].loras == pytest.approx({"gta": 0.5, "arcane": 0.5})
    assert plan[16].loras == {}
    assert plan[32].loras == {}


def test_smoothstep_edges() -> None:
    assert ease_smoothstep(0.0) == 0.0
    assert ease_smoothstep(1.0) == 1.0
    assert ease_smoothstep(0.5) == pytest.approx(0.5)
    assert ease_smoothstep(-1.0) == 0.0
    assert ease_smoothstep(2.0) == 1.0
