"""Шаги 2–3 обучения LoRA: датасет, латенты и текстовые эмбеддинги.

Здесь работает зона «Данные и подготовка». Тяжёлые импорты
(torch, diffusers, transformers) — только внутри функций.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def load_dataset(data_dir: Path, resolution: int) -> list[tuple[Image.Image, str]]:
    """Загрузить пары (картинка, капшен) из датасета стиля.

    Ожидаемая структура:
      <data_dir>/images/*.png|jpg|jpeg|webp
      <data_dir>/captions/<то же имя>.txt

    Шаги:
      1. images_dir = data_dir / "images", captions_dir = data_dir / "captions".
         Если папки с картинками нет — поднимите FileNotFoundError.
      2. Пройдите по отсортированным файлам images_dir. Берите только
         расширения .png, .jpg, .jpeg, .webp.
      3. Для каждого файла найдите капшен captions_dir / f"{path.stem}.txt".
         Если файла нет — возьмите запасной текст "sks style".
         Иначе прочитайте текст в utf-8 и сделайте .strip().
      4. Откройте картинку через Image.open(path).convert("RGB") и приведите
         к размеру (resolution, resolution) с Image.Resampling.BILINEAR.
      5. Верните список пар (image, caption). Если картинок не нашлось —
         поднимите RuntimeError.
    """
    # TODO(«ОБУЧЕНИЕ LoRA: датасет»)
    raise NotImplementedError(
        "Зона «обучение LoRA — датасет»: реализуйте load_dataset — "
        "см. docs/tasks/day3.md."
    )


def precompute_conditioning(dataset, model_id: str, resolution: int, device, dtype):
    """Посчитать латенты картинок и эмбеддинги капшенов заранее.

    Возвращает три значения: (latents, text_embeds, scheduler).

    Подсказки по шагам:
      1. Лениво импортируйте:
         torch, AutoencoderKL, DDPMScheduler из diffusers,
         CLIPTextModel, CLIPTokenizer из transformers.
      2. Загрузите:
         tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
         text_encoder = CLIPTextModel.from_pretrained(
             model_id, subfolder="text_encoder", torch_dtype=dtype
         ).to(device).eval()
         vae = AutoencoderKL.from_pretrained(
             model_id, subfolder="vae", torch_dtype=dtype
         ).to(device).eval()
         scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
      3. Внутри torch.no_grad() пройдите по dataset:
         - картинку переведите в float32 тензор (1, 3, resolution, resolution)
           в диапазоне [-1, 1], затем на device/dtype;
         - latent = vae.encode(pixel).latent_dist.sample() * 0.18215;
           латент для 512×512 имеет форму (1, 4, 64, 64);
         - токенизируйте caption:
           tokenizer(caption, padding="max_length",
                     max_length=tokenizer.model_max_length,
                     truncation=True, return_tensors="pt").input_ids.to(device);
         - text_embedding = text_encoder(tokens)[0] — форма (1, 77, 768);
         - складывайте latent.cpu() и text_embedding.cpu() в списки.
      4. Верните (latents, text_embeds, scheduler).

    Зачем 0.18215: это масштаб латентов, принятый в latent diffusion;
    VAE отдаёт латенты в своём масштабе, и перед UNet их приводят к рабочему.
    """
    # TODO(«ОБУЧЕНИЕ LoRA: латенты и текст»)
    raise NotImplementedError(
        "Зона «обучение LoRA — подготовка»: реализуйте precompute_conditioning — "
        "см. docs/tasks/day3.md."
    )
