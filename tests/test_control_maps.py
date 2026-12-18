from __future__ import annotations

import numpy as np
import pytest

from chronomorph.control_maps import extract_control_maps
from chronomorph.types import Clip


def _clip() -> Clip:
    frames = []
    for shift in (0, 8):
        image = np.full((32, 32, 3), 20, dtype=np.uint8)
        image[4 + shift : 24 + shift, 6:26, :] = 230
        frames.append(image)
    return Clip(frames=frames, fps=8.0)


@pytest.mark.parametrize("kind", ["softedge", "canny"])
def test_cpu_maps_shape_and_dtype(kind: str) -> None:
    clip = _clip()
    maps = extract_control_maps(clip, kind, 32)

    assert len(maps) == clip.n_frames
    for control in maps:
        assert control.shape == (32, 32, 3)
        assert control.dtype == np.uint8


@pytest.mark.parametrize("kind", ["softedge", "canny"])
def test_cpu_maps_are_not_empty(kind: str) -> None:
    maps = extract_control_maps(_clip(), kind, 32)
    assert any(int(control.max()) > 0 for control in maps)


def test_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="kind"):
        extract_control_maps(_clip(), "unknown", 32)
