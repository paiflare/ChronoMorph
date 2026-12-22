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
    """

    images_dir=data_dir / "images"
    captions_dir=data_dir / "captions"
    if(not images_dir.exists()):
       raise FileNotFoundError()

    res:list[tuple[Image.Image,str]]=[]

    for path in sorted(images_dir.iterdir()):
       if not path.is_file():
         continue
                   
       if(path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}):
          continue
       path_f=captions_dir/f"{path.stem}.txt"
       if(path_f.is_file()):
          captions=path_f.read_text(encoding="utf-8").strip()
       else:
          captions="sks style"
       image=Image.open(path).convert("RGB")
       image=image.resize(    
          (resolution, resolution),
          Image.Resampling.BILINEAR)
       res.append((image,captions))

    if not res:
      raise RuntimeError("В датасете нет изображений")
    
    return res
      



def precompute_conditioning(dataset, model_id: str, resolution: int, device, dtype):
    """Посчитать латенты картинок и эмбеддинги капшенов заранее.

    Возвращает три значения: (latents, text_embeds, scheduler).
    """
    import torch
    from  diffusers import AutoencoderKL, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    import numpy as np
    
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=torch.float32
    ).to(device).eval()
    vae = AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    ).to(device).eval()
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    latents=[]
    text_embeds=[]
    with torch.no_grad():
        for image,caption in dataset:
            arr=np.array(image,dtype=np.float32)
            arr = arr / 127.5 - 1
         
            pixel = torch.from_numpy(arr)
            pixel = pixel.permute(2, 0, 1)
            pixel = pixel.unsqueeze(0)
            pixel = pixel.to(device=device, dtype=vae.dtype)
            

            tokens = tokenizer(
                caption,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
        
            emb = text_encoder(tokens)[0]
            text_embeds.append(emb.cpu())

            latent = vae.encode(pixel).latent_dist.sample() * 0.18215
            latents.append(latent.cpu())

    return latents, text_embeds, scheduler
