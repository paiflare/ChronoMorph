from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from chronomorph.backends.animatediff import (
    FrameRecipe,
    StylePass,
    plan_window_styles,
)
from chronomorph.config import load_config
from chronomorph.schedule import build_plan
from chronomorph.types import FramePlan, StyleSpec, TimelinePoint


def test_plan_window_styles_empty() -> None:
    assert plan_window_styles([]) == ([], [])


def test_plan_window_styles_single_style() -> None:
    plan = [FramePlan(index=i, time=i / 8, prompt="gta") for i in range(4)]

    styles, recipes = plan_window_styles(plan)

    assert styles == [StylePass("gta", "")]
    assert all(recipe.style_b is None for recipe in recipes)
    assert all(recipe.style_a == styles[0] for recipe in recipes)


def test_plan_window_styles_transition_recipe() -> None:
    plan = [
        FramePlan(
            index=0, time=0.0, prompt="gta", negative="bad_gta", s=0.0
        ),
        FramePlan(
            index=1,
            time=0.25,
            prompt="gta",
            prompt_b="arcane",
            negative="bad_gta",
            negative_b="bad_arcane",
            s=0.5,
        ),
        FramePlan(
            index=2, time=0.5, prompt="arcane", negative="bad_arcane", s=0.0
        ),
    ]

    styles, recipes = plan_window_styles(plan)

    assert styles == [
        StylePass("gta", "bad_gta"),
        StylePass("arcane", "bad_arcane"),
    ]
    assert recipes[0].style_b is None
    assert recipes[0].style_a.prompt == "gta"
    assert recipes[1] == FrameRecipe(
        style_a=StylePass("gta", "bad_gta"),
        style_b=StylePass("arcane", "bad_arcane"),
        s=0.5,
    )
    assert recipes[2].style_b is None
    assert recipes[2].style_a.prompt == "arcane"


def test_plan_window_styles_three_styles_two_transitions(
    repo_root: Path,
) -> None:
    cfg = load_config(repo_root / "configs" / "day5.yaml")
    cfg = replace(
        cfg,
        fps=8.0,
        styles={
            "gta": StyleSpec(name="gta", prompt="gtav style"),
            "arcane": StyleSpec(name="arcane", prompt="arcane style"),
            "pixel": StyleSpec(name="pixel", prompt="pixel_art"),
        },
        timeline=[
            TimelinePoint(t=0.0, style="gta"),
            TimelinePoint(t=1.0, style="arcane"),
            TimelinePoint(t=2.0, style="pixel"),
        ],
    )
    window_plan = build_plan(16, cfg)

    styles, recipes = plan_window_styles(window_plan)

    assert [style.prompt for style in styles] == [
        "gtav style",
        "arcane style",
        "pixel_art",
    ]
    assert recipes[8].style_b is None
    assert recipes[8].style_a.prompt == "arcane style"
    assert recipes[4].style_a.prompt == "gtav style"
    assert recipes[4].style_b.prompt == "arcane style"
    assert recipes[12].style_a.prompt == "arcane style"
    assert recipes[12].style_b.prompt == "pixel_art"


def test_plan_window_styles_s_at_one_chooses_style_b() -> None:
    plan = [
        FramePlan(
            index=0,
            time=0.0,
            prompt="gta",
            prompt_b="arcane",
            s=1.0,
        )
    ]

    styles, recipes = plan_window_styles(plan)

    assert styles == [StylePass("arcane")]
    assert recipes[0].style_a == StylePass("arcane")
    assert recipes[0].style_b is None

def test_renderer_renders_each_unique_style_once(
    repo_root: Path, monkeypatch
) -> None:
    import numpy as np

    from chronomorph.backends.animatediff import AnimateDiffRenderer
    from chronomorph.types import Clip

    cfg = load_config(repo_root / "configs" / "day5.yaml")
    cfg = replace(
        cfg,
        fps=8.0,
        animatediff=replace(cfg.animatediff, window=4, overlap=0),
    )
    p_gta = cfg.styles["gta"].prompt
    p_arcane = cfg.styles["arcane"].prompt
    p_pixel = cfg.styles["pixel"].prompt
    plan = [
        FramePlan(index=0, time=0.0, prompt=p_gta),
        FramePlan(
            index=1,
            time=0.25,
            prompt=p_gta,
            prompt_b=p_arcane,
            s=0.5,
        ),
        FramePlan(index=2, time=0.5, prompt=p_arcane),
        FramePlan(
            index=3,
            time=0.75,
            prompt=p_arcane,
            prompt_b=p_pixel,
            s=0.5,
        ),
    ]
    clip = Clip(
        frames=[np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(4)],
        fps=8.0,
    )

    adapter_calls: list[str] = []
    window_calls: list[tuple[str, int]] = []
    values = {p_gta: 10, p_arcane: 20, p_pixel: 30}

    def fake_set_adapters(self, frame_plan, config):
        adapter_calls.append(frame_plan.prompt)

    def fake_run_window(self, config, frames, prompt, negative, seed):
        window_calls.append((prompt, seed))
        frame = np.full((2, 2, 3), values[prompt], dtype=np.uint8)
        return [frame.copy() for _ in frames]

    monkeypatch.setattr(
        AnimateDiffRenderer, "_set_adapters", fake_set_adapters
    )
    monkeypatch.setattr(AnimateDiffRenderer, "_run_window", fake_run_window)

    renderer = AnimateDiffRenderer(cfg)
    renderer._pipe = object()
    out = renderer.render(clip, plan, cfg)

    expected_prompts = [p_gta, p_arcane, p_pixel]
    assert adapter_calls == expected_prompts
    assert [prompt for prompt, _ in window_calls] == expected_prompts
    assert [seed for _, seed in window_calls] == [
        cfg.seed,
        cfg.seed + 1000,
        cfg.seed + 2000,
    ]
    assert [float(frame.mean()) for frame in out] == [10.0, 15.0, 20.0, 25.0]
