from __future__ import annotations

import json
from pathlib import Path

from chronomorph import io_video
from chronomorph.config import load_config, with_overrides
from chronomorph.pipeline import run


def test_mock_pipeline_end_to_end(
    repo_root: Path, synthetic_clip: Path, tmp_path: Path
) -> None:
    cfg = load_config(repo_root / "configs" / "day1.yaml")
    output = tmp_path / "demo.mp4"
    cfg = with_overrides(
        cfg,
        backend="mock",
        input=synthetic_clip,
        output=output,
        max_frames=6,
        resolution=256,
    )

    result = run(cfg)
    assert result == output
    assert output.exists()

    report_path = output.with_suffix(".metrics.json")
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["backend"] == "mock"
    assert report["frames"] == 6
    assert report["flicker"] >= 0

    clip = io_video.load_video(output, fps=8, resolution=256, max_frames=6)
    assert clip.n_frames == 6
