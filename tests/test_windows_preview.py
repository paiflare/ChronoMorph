from __future__ import annotations

from pathlib import Path

from chronomorph.config import load_config
from scripts.windows_preview import window_rows, write_preview


def test_window_rows_and_preview_csv(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_config(repo_root / "configs" / "day5.yaml")
    rows = window_rows(cfg, 40)

    assert len(rows) >= 2
    assert {
        "index",
        "start",
        "end",
        "length",
        "overlap_prev",
        "styles",
    } <= set(rows[0])
    assert rows[0]["start"] == 0
    assert rows[-1]["end"] == 40
    assert rows[0]["styles"] == "gta, arcane"
    assert rows[1]["styles"] == "gta, arcane, pixel"
    assert rows[-1]["styles"] == "arcane, pixel"

    out = write_preview(rows, tmp_path / "nested" / "windows.csv")

    assert out == tmp_path / "nested" / "windows.csv"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "start" in text
    assert "overlap_prev" in text
    assert "styles" in text
