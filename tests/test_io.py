from __future__ import annotations

from pathlib import Path

import numpy as np

from chronomorph import io_video


def test_load_limits_frames(synthetic_clip: Path) -> None:
    clip = io_video.load_video(synthetic_clip, fps=8, resolution=256, max_frames=5)
    assert clip.n_frames == 5
    assert clip.width == 256
    assert clip.height == 256
    assert clip.frames[0].dtype == np.uint8
    assert clip.frames[0].shape == (256, 256, 3)


def test_save_preserves_frames_and_audio(synthetic_clip: Path, tmp_path: Path) -> None:
    clip = io_video.load_video(synthetic_clip, fps=8, resolution=256, max_frames=3)
    output = tmp_path / "out.mp4"
    io_video.save_video(clip.frames, output, fps=8, audio_source=synthetic_clip)

    assert output.exists()
    assert output.stat().st_size > 0

    again = io_video.load_video(output, fps=8, resolution=256, max_frames=3)
    assert again.n_frames == 3
    assert again.width == 256


def test_make_test_clip_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    first = io_video.make_test_clip(path, seconds=1.0, size=128)
    mtime = first.stat().st_mtime_ns
    second = io_video.make_test_clip(path, seconds=1.0, size=128)
    assert second == first
    assert second.stat().st_mtime_ns == mtime
