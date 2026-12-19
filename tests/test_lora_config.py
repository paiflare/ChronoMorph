from __future__ import annotations

from pathlib import Path

from chronomorph.config import load_config
from chronomorph.lora import frame_loras
from chronomorph.types import FramePlan


def test_day3_config_enables_lora(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day3.yaml")

    assert cfg.lora.enabled is True
    assert {"arcane", "gta", "pixel"} <= set(cfg.lora.adapters)
    assert "arcane" in cfg.styles
    assert cfg.timeline[0].style == "arcane"


def test_frame_loras_disabled(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    plan = FramePlan(index=0, time=0.0, prompt="anime style")

    assert frame_loras(plan, cfg) == {}


def test_frame_loras_uses_explicit_weights(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day3.yaml")
    plan = FramePlan(
        index=0,
        time=0.0,
        prompt=cfg.styles["arcane"].prompt,
        loras={"arcane": 0.6},
    )

    assert frame_loras(plan, cfg) == {"arcane": 0.6}


def test_frame_loras_single_style_weight(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day3.yaml")
    plan = FramePlan(index=0, time=0.0, prompt=cfg.styles["arcane"].prompt)

    weights = frame_loras(plan, cfg)

    assert weights == {"arcane": 1.0}
    assert all(0.0 <= weight <= 1.0 for weight in weights.values())
