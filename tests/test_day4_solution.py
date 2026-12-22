from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from chronomorph.backends.mock import MockRenderer
from chronomorph.backends.sd15 import SD15Renderer
from chronomorph.cli import main
from chronomorph.config import load_config
from chronomorph.morph import (
    blend_frames,
    blend_weights,
    make_transition_mask,
    slerp,
)
from chronomorph.schedule import build_plan
from chronomorph.types import Clip, FramePlan, StyleSpec, TimelinePoint


class _FakeGenerator:
    def __init__(self, device: str) -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> "_FakeGenerator":
        self.seed = seed
        return self


class _FakeTorch:
    @staticmethod
    def Generator(device: str = "cpu") -> _FakeGenerator:
        return _FakeGenerator(device)


class _FakePipe:
    def __init__(self, values: dict[str, int]) -> None:
        self.values = values
        self.calls: list[dict] = []
        self.adapter_calls: list[tuple[list[str], list[float]]] = []

    def set_adapters(self, names, weights) -> None:
        self.adapter_calls.append((list(names), [float(w) for w in weights]))

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        value = self.values[kwargs["prompt"]]
        image = Image.fromarray(
            np.full((8, 8, 3), value, dtype=np.uint8), mode="RGB"
        )
        return SimpleNamespace(images=[image])


def _pipeline_setup(repo_root: Path):
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    cfg = replace(
        cfg,
        resolution=8,
        controlnet=replace(cfg.controlnet, enabled=False),
    )
    prompt_a = cfg.styles["gta"].prompt
    prompt_b = cfg.styles["arcane"].prompt
    pipe = _FakePipe({prompt_a: 20, prompt_b: 220})
    renderer = SD15Renderer(cfg)
    renderer._pipe = pipe
    renderer._torch = _FakeTorch()
    renderer._device = "cpu"
    frame = np.full((8, 8, 3), 100, dtype=np.uint8)
    clip = Clip(frames=[frame], fps=8.0)
    return cfg, renderer, pipe, clip, prompt_a, prompt_b


def _transition_plan(cfg, prompt_a: str, prompt_b: str) -> list[FramePlan]:
    return [
        FramePlan(
            index=0,
            time=0.0,
            s=0.5,
            prompt=prompt_a,
            negative=cfg.styles["gta"].negative,
            prompt_b=prompt_b,
            negative_b=cfg.styles["arcane"].negative,
        )
    ]


def test_sd15_pixel_transition_uses_two_prompts_and_loras(
    repo_root: Path,
) -> None:
    cfg, renderer, pipe, clip, prompt_a, prompt_b = _pipeline_setup(repo_root)
    plan = _transition_plan(cfg, prompt_a, prompt_b)

    out = renderer.render(clip, plan, cfg)

    assert len(pipe.calls) == 2
    assert pipe.calls[0]["prompt"] == prompt_a
    assert pipe.calls[1]["prompt"] == prompt_b
    assert pipe.calls[1]["negative_prompt"] == cfg.styles["arcane"].negative
    assert pipe.adapter_calls[0] == (["gta"], [1.0])
    assert pipe.adapter_calls[1] == (["arcane"], [1.0])
    expected = blend_frames(
        np.full((8, 8, 3), 20, dtype=np.uint8),
        np.full((8, 8, 3), 220, dtype=np.uint8),
        0.5,
    )
    assert np.array_equal(out[0], expected)


def test_sd15_pixel_transition_applies_wipe_mask(repo_root: Path) -> None:
    cfg, renderer, pipe, clip, prompt_a, prompt_b = _pipeline_setup(repo_root)
    cfg = replace(cfg, morph=replace(cfg.morph, transition="wipe"))
    plan = _transition_plan(cfg, prompt_a, prompt_b)

    out = renderer.render(clip, plan, cfg)

    mask = make_transition_mask(8, 8, 0.5, transition="wipe")
    expected = blend_frames(
        np.full((8, 8, 3), 20, dtype=np.uint8),
        np.full((8, 8, 3), 220, dtype=np.uint8),
        0.5,
        mask=mask,
    )
    assert np.array_equal(out[0], expected)


def test_sd15_lora_transition_uses_single_pass(repo_root: Path) -> None:
    cfg, renderer, pipe, clip, prompt_a, prompt_b = _pipeline_setup(repo_root)
    cfg = replace(cfg, morph=replace(cfg.morph, mode="lora"))
    plan = [
        FramePlan(
            index=0,
            time=0.0,
            s=0.5,
            prompt=prompt_a,
            prompt_b=prompt_b,
            loras={"gta": 0.4, "arcane": 0.6},
        )
    ]

    out = renderer.render(clip, plan, cfg)

    assert len(pipe.calls) == 1
    assert pipe.calls[0]["prompt"] == prompt_a
    names, weights = pipe.adapter_calls[0]
    assert dict(zip(names, weights)) == pytest.approx({"gta": 0.4, "arcane": 0.6})
    assert np.all(out[0] == 20)


def test_sd15_lora_falls_back_to_pixel_without_loras(repo_root: Path) -> None:
    cfg, renderer, pipe, clip, prompt_a, prompt_b = _pipeline_setup(repo_root)
    cfg = replace(cfg, morph=replace(cfg.morph, mode="lora"))
    plan = _transition_plan(cfg, prompt_a, prompt_b)

    out = renderer.render(clip, plan, cfg)

    assert len(pipe.calls) == 2
    expected = blend_frames(
        np.full((8, 8, 3), 20, dtype=np.uint8),
        np.full((8, 8, 3), 220, dtype=np.uint8),
        0.5,
    )
    assert np.array_equal(out[0], expected)


def test_sd15_passes_control_maps_to_both_passes(repo_root: Path) -> None:
    cfg, renderer, pipe, clip, prompt_a, prompt_b = _pipeline_setup(repo_root)
    cfg = replace(
        cfg,
        controlnet=replace(cfg.controlnet, enabled=True, weight=0.7),
    )
    plan = _transition_plan(cfg, prompt_a, prompt_b)
    control_map = np.full((8, 8, 3), 77, dtype=np.uint8)

    renderer.render(clip, plan, cfg, control_maps=[control_map])

    assert len(pipe.calls) == 2
    for call in pipe.calls:
        assert "control_image" in call
        assert call["controlnet_conditioning_scale"] == pytest.approx(0.7)
        assert call["control_image"].size == (8, 8)
    with pytest.raises(ValueError):
        renderer.render(clip, plan, cfg, control_maps=None)


def test_sd15_regular_frame_is_single_pass(repo_root: Path) -> None:
    cfg, renderer, pipe, clip, prompt_a, _ = _pipeline_setup(repo_root)
    plan = [FramePlan(index=0, time=0.0, prompt=prompt_a)]

    out = renderer.render(clip, plan, cfg)

    assert len(pipe.calls) == 1
    assert np.all(out[0] == 20)


def test_mock_transition_radial(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    cfg = replace(
        cfg,
        backend="mock",
        morph=replace(cfg.morph, transition="radial"),
    )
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

    out = MockRenderer(cfg).render(clip, plan, cfg)

    first = MockRenderer._stylize(frame, "style a")
    second = MockRenderer._stylize(frame, "style b")
    mask = make_transition_mask(8, 8, 0.5, transition="radial")
    assert np.array_equal(out[0], blend_frames(first, second, 0.5, mask=mask))


def test_mock_validates_plan_length(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    clip = Clip(frames=[np.zeros((4, 4, 3), dtype=np.uint8)], fps=8.0)

    with pytest.raises(ValueError):
        MockRenderer(cfg).render(clip, [], cfg)


def test_morph_slerp_opposite_vectors_stay_finite() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    mid = slerp(a, b, 0.5)

    assert mid.shape == a.shape
    assert np.isfinite(mid).all()
    assert np.array_equal(a, [1.0, 0.0])
    assert np.array_equal(b, [-1.0, 0.0])


def test_morph_blend_frames_does_not_mutate_inputs() -> None:
    a = np.zeros((3, 3, 3), dtype=np.uint8)
    b = np.full((3, 3, 3), 200, dtype=np.uint8)
    a_before = a.copy()
    b_before = b.copy()

    out = blend_frames(a, b, 0.5)

    assert out.dtype == np.uint8
    assert np.array_equal(a, a_before)
    assert np.array_equal(b, b_before)


def test_morph_wipes_and_masks_clamp_s() -> None:
    assert np.all(make_transition_mask(4, 4, -1.0, transition="wipe") == 0)
    assert np.all(make_transition_mask(4, 4, 2.0, transition="radial") == 1)
    with pytest.raises(ValueError):
        blend_frames(
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.zeros((4, 4, 3), dtype=np.uint8),
            0.5,
            mask=np.zeros((3, 4), dtype=np.float32),
        )


def test_morph_blend_weights_clamps_and_drops_zeroes() -> None:
    assert blend_weights({"a": 1.0}, {"b": 1.0}, -1.0) == {"a": 1.0}
    assert blend_weights({"a": 1.0}, {"b": 1.0}, 2.0) == {"b": 1.0}
    assert blend_weights({"a": 1.0, "z": 0.0}, {}, 0.5) == pytest.approx(
        {"a": 0.5}
    )


def test_schedule_exact_keyframe_and_easing_edges(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    cfg = replace(cfg, fps=8.0, morph=replace(cfg.morph, easing="linear"))

    plan = build_plan(33, cfg)

    assert plan[0].s == 0.0 and plan[0].prompt == cfg.styles["gta"].prompt
    assert plan[16].s == pytest.approx(0.0, abs=1e-6)
    assert plan[16].prompt == cfg.styles["arcane"].prompt
    assert plan[16].prompt_b == cfg.styles["pixel"].prompt
    assert plan[32].prompt == cfg.styles["pixel"].prompt
    assert plan[32].prompt_b == ""


def test_cli_morph_flags_are_visible_in_dry_run(
    repo_root: Path,
    synthetic_clip: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "run",
            "--config",
            str(repo_root / "configs" / "day4.yaml"),
            "--backend",
            "mock",
            "--input",
            str(synthetic_clip),
            "--output",
            str(tmp_path / "dry.mp4"),
            "--max-frames",
            "4",
            "--resolution",
            "128",
            "--morph-mode",
            "lora",
            "--easing",
            "cosine",
            "--transition",
            "radial",
            "--dry-run",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "mode=lora" in out
    assert "easing=cosine" in out
    assert "transition=radial" in out
