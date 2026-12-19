"""Шаги 4–6 обучения LoRA: адаптер, цикл обучения и сохранение.

Здесь работает зона «Адаптер и цикл обучения». Тяжёлые импорты
(peft, torch, accelerate) — только внутри функций.
"""

from __future__ import annotations

from pathlib import Path


def configure_lora(unet, rank: int) -> None:
    """Добавить LoRA-адаптер в UNet и заморозить базовые веса.

    Шаги:
      1. Лениво импортируйте `from peft import LoraConfig`.
      2. Создайте конфиг:
         lora_config = LoraConfig(
             r=rank,
             lora_alpha=rank,
             init_lora_weights="gaussian",
             target_modules=["to_q", "to_k", "to_v", "to_out.0"],
         )
         - r — ранг поправки ΔW = B·A;
         - lora_alpha / r — масштаб поправки (часто alpha = r);
         - target_modules — слои attention в UNet, куда встраивается LoRA.
      3. Подключите адаптер: unet.add_adapter(lora_config).
      4. Заморозьте всё лишнее:
         for name, param in unet.named_parameters():
             param.requires_grad = "lora" in name.lower()
         Теперь обучение обновляет только A и B, а базовые веса SD 1.5 стоят.
    """
    # TODO(«ОБУЧЕНИЕ LoRA: адаптер»)
    raise NotImplementedError(
        "Зона «обучение LoRA — адаптер»: реализуйте configure_lora — "
        "см. docs/tasks/day3.md."
    )


def train_steps(
    accelerator,
    unet,
    optimizer,
    latents,
    text_embeds,
    scheduler,
    args,
    device,
    dtype,
) -> None:
    """Прогнать цикл обучения LoRA на args.steps шагов.

    На каждом шаге (основной цикл обучения диффузии):
      1. Выберите случайные индексы из dataset:
         indices = random.sample(range(len(latents)),
                                 min(args.batch_size, len(latents)))
      2. Соберите батч:
         clean = torch.cat([latents[i] for i in indices]).to(device, dtype=dtype)
         embeds = torch.cat([text_embeds[i] for i in indices]).to(device, dtype=dtype)
      3. Добавьте шум по случайному шагу t:
         noise = torch.randn_like(clean)
         timesteps = torch.randint(
             0, scheduler.config.num_train_timesteps,
             (clean.shape[0],), device=device
         ).long()
         noisy = scheduler.add_noise(clean, noise, timesteps)
      4. Попросите UNet предсказать шум с учётом капшена:
         predicted = unet(noisy, timesteps, encoder_hidden_states=embeds).sample
         loss = F.mse_loss(predicted, noise)
      5. Сделайте шаг оптимизатора:
         optimizer.zero_grad()
         accelerator.backward(loss)
         optimizer.step()
      6. Печатайте loss на 1-м, последнем и каждом 50-м шаге.

    Импорты `random`, `torch`, `torch.nn.functional as F` — внутри функции.
    `encoder_hidden_states=embeds` — это и есть место, где в обучение
    входит капшен: он попадает в cross-attention UNet как текстовое условие.
    """
    # TODO(«ОБУЧЕНИЕ LoRA: цикл»)
    raise NotImplementedError(
        "Зона «обучение LoRA — цикл»: реализуйте train_steps — "
        "см. docs/tasks/day3.md."
    )


def save_lora(unet, output_dir: Path) -> None:
    """Сохранить LoRA-веса в output_dir.

    Шаги:
      1. output_dir.mkdir(parents=True, exist_ok=True).
      2. unet.save_attn_procs(output_dir) — сохраняет только LoRA-слои
         attention (файлы весов, десятки МБ).
      3. Напечатайте понятное сообщение, куда сохранено.
    """
    # TODO(«ОБУЧЕНИЕ LoRA: сохранение»)
    raise NotImplementedError(
        "Зона «обучение LoRA — сохранение»: реализуйте save_lora — "
        "см. docs/tasks/day3.md."
    )
