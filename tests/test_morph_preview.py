from __future__ import annotations

from pathlib import Path

from chronomorph.config import load_config
from scripts.morph_preview import timeline_rows, write_preview


def test_timeline_rows_and_preview_csv(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day4.yaml")
    rows = timeline_rows(cfg, 17)

    assert len(rows) == 17
    assert {
        "frame",
        "time",
        "s",
        "prompt",
        "prompt_b",
        "loras",
    } <= set(rows[0])

    out = write_preview(rows, tmp_path / "nested" / "timeline.csv")

    assert out == tmp_path / "nested" / "timeline.csv"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "frame" in text
    assert "s" in text
