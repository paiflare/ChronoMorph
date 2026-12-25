#!/usr/bin/env python3
"""Обучение своего LoRA на SD1.5 (день 3).

Запуск: python scripts/train_lora.py --data-dir data/styles/style_x

Скрипт-оркестратор. Он сам почти ничего не считает, а собирает шесть шагов:

  1. разобрать аргументы командной строки (build_parser);
  2. загрузить картинки и капшены (train_lora_data.load_dataset);
  3. подготовить латенты, текстовые эмбеддинги и scheduler
     (train_lora_data.precompute_conditioning);
  4. загрузить UNet SD 1.5 и включить в него LoRA-адаптер
     (train_lora_loop.configure_lora);
  5. прогнать цикл обучения (train_lora_loop.train_steps);
  6. сохранить LoRA-веса (train_lora_loop.save_lora).

Код шагов 2–6 пишется в соседних файлах:
  - scripts/train_lora_data.py — зона «данные и подготовка»;
  - scripts/train_lora_loop.py — зона «адаптер и цикл обучения».

Важно: тяжёлые импорты (torch, diffusers, transformers, peft, accelerate)
должны оставаться ленивыми — внутри функций, чтобы `--help` работал на CPU
без установленных ML-пакетов.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_lora_data import load_dataset, precompute_conditioning
from scripts.train_lora_loop import configure_lora, save_lora, train_steps, load_lora
from scripts.train_lora_logger import TrainingLogger

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Обучить LoRA-адаптер SD1.5 на датасете стиля (images + captions)."
    )
    parser.add_argument("--data-dir", default="data/styles/style_x")
    parser.add_argument("--output-dir", default="outputs/lora/style_x")
    parser.add_argument("--resume-lora",type=Path,default=None,help="Путь к ранее обученным весам LoRA для дообучения")
    parser.add_argument(
        "--model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5"
    )
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=50,help="	Размер окна скользящего среднего")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit(
            "Для обучения LoRA нужны torch и diffusers. "
            "Установите: bash scripts/install_torch.sh && "
            "pip install -r requirements.txt"
        ) from exc
    try:
        from accelerate import Accelerator
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit("Нужен пакет accelerate: pip install -r requirements.txt") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    # Шаг 2: картинки + капшены.
    dataset = load_dataset(data_dir, args.resolution)
    print(f"dataset: {len(dataset)} images from {data_dir}")

    # Шаг 3: латенты картинок и текстовые эмбеддинги капшенов.
    latents, text_embeds, scheduler = precompute_conditioning(
        dataset,
        args.model_id,
        args.resolution,
        device,
        dtype,
    )

    # Шаг 4: базовая SD 1.5 + LoRA-адаптер в UNet.
    unet = StableDiffusionPipeline.from_pretrained(
        args.model_id, torch_dtype=dtype
    ).unet
    if args.resume_lora:
        print("Режим дообучения")
        print(f"Веса Lora {args.resume_lora}")
        load_lora(unet, args.resume_lora, args.rank)
    else:
        configure_lora(unet, args.rank)

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad], lr=args.lr
    )
    accelerator = Accelerator()
    unet, optimizer = accelerator.prepare(unet, optimizer)
    logger = TrainingLogger(args.window_size)
    unet.train()

    # Шаг 5: цикл обучения.
    train_steps(
        accelerator,
        unet,
        optimizer,
        latents,
        text_embeds,
        scheduler,
        args,
        device,
        dtype,
        logger
    )

    # Шаг 6: сохраняем только LoRA-часть.
    save_lora(accelerator.unwrap_model(unet), output_dir)
    logger.save_csv(output_dir)
    logger.plot_loss(output_dir)
    logger.print_summary()


if __name__ == "__main__":
    main()
