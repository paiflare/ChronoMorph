from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chronomorph.metrics import flicker, write_report


def _frames(*values: int, size: int = 8) -> list[np.ndarray]:
    return [np.full((size, size, 3), value, dtype=np.uint8) for value in values]


def test_flicker_is_zero_for_identical_frames() -> None:
    assert flicker(_frames(10, 10, 10)) == 0.0


def test_flicker_grows_with_change() -> None:
    small = flicker(_frames(10, 20))
    large = flicker(_frames(0, 255))
    assert small > 0
    assert large > small
    assert large <= 1.0


def test_flicker_needs_two_frames() -> None:
    assert flicker([]) == 0.0
    assert flicker(_frames(42)) == 0.0


def test_write_report_creates_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "report.metrics.json"
    result = write_report(path, {"flicker": 0.5, "подпись": "тест"})

    assert result == path
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["flicker"] == 0.5
    assert payload["подпись"] == "тест"
