from __future__ import annotations

from pathlib import Path

import pytest

from chronomorph.cli import main


def test_help_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    assert "chronomorph" in capsys.readouterr().out


def test_unknown_command_fails() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["такой-команды-нет"])

    assert exc.value.code != 0


def test_doctor_prints_report(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["doctor"])

    assert code in (0, 1)
    out = capsys.readouterr().out
    assert "python" in out
    assert "ffmpeg" in out


def test_dry_run_prints_plan(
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
            str(tmp_path / "dry.mp4"),
            "--max-frames",
            "4",
            "--resolution",
            "128",
            "--dry-run",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "frames" in out
    assert "timeline" in out
    assert not (tmp_path / "dry.mp4").exists()


def test_morph_flags_override_dry_run(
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
            str(tmp_path / "dry4.mp4"),
            "--max-frames",
            "4",
            "--resolution",
            "128",
            "--morph-mode",
            "lora",
            "--easing",
            "cosine",
            "--transition",
            "wipe",
            "--dry-run",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "morph" in out
    assert "cosine" in out
    assert not (tmp_path / "dry4.mp4").exists()
