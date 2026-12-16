"""Скачивание весов с Hugging Face.

Каждый набор — отдельный репозиторий. LoRA со Civitai качаются вручную
(см. docs/theory/03_lora.md), т.к. требуют токена и клика в браузере.
"""

from __future__ import annotations

SETS: dict[str, dict] = {
    "sd15": {
        "repo_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "allow_patterns": [
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "unet/*",
            "vae/*",
            "feature_extractor/*",
        ],
    },
}


def fetch(name: str = "sd15") -> str:
    if name not in SETS:
        raise ValueError(f"Неизвестный набор весов: {name}. Доступно: {sorted(SETS)}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            "Нужен пакет huggingface-hub: .venv/bin/pip install huggingface-hub"
        ) from exc

    spec = SETS[name]
    print(f"downloading {name}: {spec['repo_id']}")
    path = snapshot_download(
        repo_id=spec["repo_id"],
        allow_patterns=spec.get("allow_patterns"),
    )
    print(f"ok: {path}")
    return path
