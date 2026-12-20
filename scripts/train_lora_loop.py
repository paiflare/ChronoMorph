"""Шаги 4–6 обучения LoRA: адаптер, цикл обучения и сохранение.

Здесь работает зона «Адаптер и цикл обучения». Тяжёлые импорты
(peft, torch, accelerate) — только внутри функций.
"""

from __future__ import annotations

from pathlib import Path


def configure_lora(unet, rank: int) -> None:
    try:
        from peft import LoraConfig
    except ModuleNotFoundError:
        raise ModuleNotFoundError("Для обучения Lora скачайте модуль peft")
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    for name, param in unet.named_parameters():
        param.requires_grad = "lora" in name.lower()
        if param.requires_grad:
            # fp32 master weights только для LoRA: их мало по сравнению с UNet.
            param.data = param.data.float()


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
        logger,
) -> None:
    try:
        import torch
        import torch.nn.functional as F
        import random
        import tqdm
    except ModuleNotFoundError:
        raise ModuleNotFoundError("Для обучения Lora установите PyTorch")
    VERBOSE = 50
    progress = tqdm.tqdm(range(args.steps))
    for step in progress:
        indices = random.sample(range(len(latents)),
                                min(args.batch_size, len(latents)))
        clean = torch.cat([latents[i] for i in indices]).to(device, dtype=dtype)
        embeds = torch.cat([text_embeds[i] for i in indices]).to(device, dtype=dtype)
        noise = torch.randn_like(clean)
        timesteps = torch.randint(
            0, scheduler.config.num_train_timesteps,
            (clean.shape[0],), device=device
        ).long()
        noisy = scheduler.add_noise(clean, noise, timesteps)
        predicted = unet(noisy, timesteps, encoder_hidden_states=embeds).sample
        loss = F.mse_loss(predicted.float(), noise.float())
        optimizer.zero_grad()
        accelerator.backward(loss)
        optimizer.step()
        loss_value = loss.item()
        logger.update(step=step + 1, loss=loss_value)
        avg_loss = logger.get_avg_loss()
        progress.set_postfix(loss=f"{loss_value:.5f}", avg_loss=f"{avg_loss:.5f}")

        if (step + 1) % VERBOSE == 0 or step == args.steps - 1 or step == 0:
            tqdm.tqdm.write(f"step: {step + 1}/{args.steps} loss: {loss_value} avg_loss: {avg_loss:.5f}")


def save_lora(unet, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    unet.save_attn_procs(output_dir)
    print(f"LoRa веса сохранены в директорию: {output_dir}")
