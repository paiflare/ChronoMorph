from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chronomorph.config import ConfigError, load_config, with_overrides
from chronomorph.types import StyleSpec, TimelinePoint


def test_load_day1(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    assert cfg.backend == "sd15"
    assert cfg.resolution == 512
    assert cfg.fps == 8
    assert cfg.max_frames == 80
    assert "anime" in cfg.styles
    assert cfg.timeline[0].style == "anime"
    assert cfg.controlnet.enabled is False
    assert cfg.lora.enabled is False
    assert cfg.animatediff.enabled is False


def test_extends_and_override(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "\n".join(
            [
                "input: in.mp4",
                "output: out.mp4",
                "styles:",
                "  a: {prompt: hello}",
                "timeline:",
                "  - {t: 0, style: a}",
                "resolution: 512",
            ]
        ),
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        "\n".join(
            [
                "extends: base.yaml",
                "resolution: 256",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(child)
    assert cfg.resolution == 256
    assert cfg.styles["a"].prompt == "hello"
    assert cfg.input.name == "in.mp4"
    assert cfg.output.name == "out.mp4"


def test_unknown_style_fails(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "\n".join(
            [
                "input: in.mp4",
                "output: out.mp4",
                "styles:",
                "  a: {prompt: hello}",
                "timeline:",
                "  - {t: 0, style: missing}",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="missing"):
        load_config(path)


def test_validation_rejects_bad_resolution(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    with pytest.raises(ConfigError, match="resolution"):
        with_overrides(cfg, resolution=100)


def test_overrides_are_clean(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    updated = with_overrides(cfg, backend="mock", max_frames=7)
    assert updated.backend == "mock"
    assert updated.max_frames == 7
    assert cfg.backend == "sd15"
