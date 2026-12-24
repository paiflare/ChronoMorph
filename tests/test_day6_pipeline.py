from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from chronomorph.cli import main
from chronomorph.config import PostprocessConfig, load_config
from chronomorph.pipeline import run


def test_report_contains_full_config_snapshot(
    repo_root: Path, synthetic_clip: Path, tmp_path: Path
) -> None:
    cfg = load_config(repo_root / "configs" / "day6.yaml")
    output = tmp_path / "report.mp4"
    cfg = replace(
        cfg,
        backend="mock",
        input=synthetic_clip,
        output=output,
        max_frames=4,
        resolution=64,
        controlnet=replace(cfg.controlnet, enabled=False),
        animatediff=replace(cfg.animatediff, enabled=False),
        lora=replace(
            cfg.lora,
            enabled=True,
            adapters={
                "gta": "data/styles/gta/gta5_artwork.safetensors",
                "arcane": "data/styles/arcane/arcane_offset.safetensors",
            },
        ),
        postprocess=PostprocessConfig(
            upscale=False, rife=False, color=False, audio=False
        ),
    )

    run(cfg)

    report = json.loads(output.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    snapshot = report
    assert snapshot["backend"] == "mock"
    assert snapshot["resolution"] == 64
    assert snapshot["fps"] == cfg.fps
    assert snapshot["max_frames"] == 4
    assert snapshot["seed"] == cfg.seed
    assert snapshot["render"]["steps"] == cfg.render.steps
    assert snapshot["render"]["model_id"] == cfg.render.model_id
    assert snapshot["controlnet"]["enabled"] is False
    assert snapshot["animatediff"]["enabled"] is False
    assert snapshot["lora"]["enabled"] is True
    assert snapshot["lora"]["adapters"] == {
        "gta": "data/styles/gta/gta5_artwork.safetensors",
        "arcane": "data/styles/arcane/arcane_offset.safetensors",
    }
    assert snapshot["morph"]["mode"] == cfg.morph.mode
    assert snapshot["morph"]["easing"] == cfg.morph.easing
    assert snapshot["morph"]["transition"] == cfg.morph.transition
    assert snapshot["postprocess"] == {
        "upscale": False,
        "rife": False,
        "color": False,
        "audio": False,
    }
    assert snapshot["metrics"]["flicker"] is True
    assert snapshot["styles"]["arcane"]["prompt"] == cfg.styles["arcane"].prompt
    assert snapshot["timeline"] == [
        {"t": point.t, "style": point.style} for point in cfg.timeline
    ]
    assert snapshot["input"] == str(cfg.input)
    assert snapshot["output"] == str(output)
    assert snapshot["source_config"].endswith("day6.yaml")


def test_report_fps_changes_when_rife_enabled(
    repo_root: Path, synthetic_clip: Path, tmp_path: Path
) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    output = tmp_path / "rife.mp4"
    cfg = replace(
        cfg,
        backend="mock",
        input=synthetic_clip,
        output=output,
        max_frames=4,
        resolution=64,
        postprocess=PostprocessConfig(
            upscale=False, rife=True, color=False, audio=False
        ),
    )

    run(cfg)

    report = json.loads(output.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    assert report["frames"] == 7
    assert report["fps"] == pytest.approx(8.0)
    assert report["out_fps"] == pytest.approx(16.0)


def test_cli_postprocess_flags_in_dry_run(
    repo_root: Path,
    synthetic_clip: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "run",
            "--config",
            str(repo_root / "configs" / "day1.yaml"),
            "--backend",
            "mock",
            "--input",
            str(synthetic_clip),
            "--output",
            str(tmp_path / "dry6.mp4"),
            "--max-frames",
            "4",
            "--resolution",
            "128",
            "--upscale",
            "--rife",
            "--color",
            "--no-audio",
            "--dry-run",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "postprocess:" in out
    assert "upscale=True" in out
    assert "rife=True" in out
    assert "color=True" in out
    assert "audio=False" in out
    assert not (tmp_path / "dry6.mp4").exists()


def test_run_prints_config_summary_before_pipeline(
    repo_root: Path,
    synthetic_clip: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "summary.mp4"
    code = main(
        [
            "run",
            "--config",
            str(repo_root / "configs" / "day1.yaml"),
            "--backend",
            "mock",
            "--input",
            str(synthetic_clip),
            "--output",
            str(output),
            "--max-frames",
            "2",
            "--resolution",
            "64",
            "--morph-mode",
            "lora",
            "--upscale",
            "--no-audio",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    for token in (
        "config:",
        "backend:",
        "render:",
        "controlnet:",
        "lora:",
        "animatediff:",
        "morph:",
        "postprocess:",
        "metrics:",
        "timeline:",
    ):
        assert token in out
    assert "mode=lora" in out
    assert "upscale=True" in out
    assert "audio=False" in out
    assert output.exists()
