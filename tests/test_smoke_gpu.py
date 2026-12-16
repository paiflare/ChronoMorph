from __future__ import annotations

import os
from pathlib import Path

import pytest


def _gpu_ready() -> bool:
    if os.environ.get("RUN_GPU_TESTS") != "1":
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.skipif(not _gpu_ready(), reason="RUN_GPU_TESTS=1 и CUDA не заданы")
def test_sd15_one_frame(repo_root: Path, synthetic_clip: Path, tmp_path: Path) -> None:
    from chronomorph.config import load_config, with_overrides
    from chronomorph.pipeline import run

    cfg = load_config(repo_root / "configs" / "day1.yaml")
    cfg = with_overrides(
        cfg,
        backend="sd15",
        input=synthetic_clip,
        output=tmp_path / "smoke.mp4",
        max_frames=1,
        resolution=256,
    )
    run(cfg)
