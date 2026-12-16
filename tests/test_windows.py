from __future__ import annotations

import pytest

from chronomorph.windows import plan_windows


def test_windows_cover_video_with_overlap() -> None:
    windows = plan_windows(40, window=16, overlap=4)
    assert windows[0][0] == 0
    assert windows[-1][1] == 40
    for (_, prev_end), (next_start, _) in zip(windows, windows[1:]):
        assert next_start < prev_end  # перекрытие есть
        assert next_start <= prev_end  # дыр нет


def test_short_video_is_one_window() -> None:
    assert plan_windows(10, window=16, overlap=4) == [(0, 10)]


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        plan_windows(40, window=16, overlap=16)
    with pytest.raises(ValueError):
        plan_windows(0)
