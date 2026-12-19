# Задание дня 3

> **Цель:** задать конкретную манеру через LoRA. Один стиль (или несколько)
> подключаем готовыми LoRA-адаптерами, а скрипт обучения своего LoRA пишем
> по частям — каждый участник отвечает за свой файл/функции.

## Что уже готово

День 2 решён: ControlNet держит форму. `pytest -q` зелёный.

Модель SD 1.5 умеет перерисовывать кадр по промпту, но «манера» пока задаётся
только текстом. LoRA — это маленький адаптер весов, который добавляет
конкретный стиль и не требует переучивать всю модель.

## Как устроен день: три зоны и мини-роль

| Кто | Зона | Файлы |
|---|---|---|
| Участник 1 | **LoRA в рендере** | `chronomorph/lora.py`, `chronomorph/backends/sd15.py` |
| Участник 2 | **Данные и подготовка** | `scripts/train_lora_data.py` |
| Участник 3 | **Адаптер и цикл обучения** | `scripts/train_lora_loop.py` |
| Любой из троих | **Наблюдатель** | `docs/reports/day3.md` |

`scripts/train_lora.py` уже написан как оркестратор: он вызывает функции из
`train_lora_data.py` и `train_lora_loop.py` в правильном порядке. Вам не нужно
переписывать CLI — вы пишете ровно те функции, которые он вызывает.

## Файлы, которые трогаем сегодня

| Файл | Что внутри |
|---|---|
| `chronomorph/lora.py` | `frame_loras` — какие веса LoRA применить к кадру |
| `chronomorph/backends/sd15.py` | загрузка адаптеров и `set_adapters` в рендере |
| `scripts/train_lora.py` | готовый оркестратор (можно читать, менять не нужно) |
| `scripts/train_lora_data.py` | загрузка датасета, латенты, текстовые эмбеддинги |
| `scripts/train_lora_loop.py` | `LoraConfig`, цикл обучения, сохранение |
| `configs/day3.yaml` | `lora.enabled: true`, список адаптеров |
| `tests/test_lora_config.py` | тест конфига и `frame_loras` (сейчас красный) |
| `data/README.md` | структура датасета, капшены |
| `docs/reports/day3.md` | отчёт наблюдателя |

`types.py`, `config.py`, `pipeline.py`, `generate.py` — **только читать**.

## Зона 1 — «LoRA в рендере»

### 1.1 `chronomorph/lora.py` → `frame_loras(frame_plan, cfg)`

Нужно вернуть словарь `{имя_адаптера: вес}` для конкретного кадра.

Шаги:

1. Если `cfg.lora.enabled == False` — вернуть `{}`.
2. Если в `frame_plan.loras` уже заданы веса — вернуть
   `{str(name): float(weight)}` только для `weight > 0`.
3. Иначе найти стиль в `cfg.styles`, у которого `style.prompt ==
   frame_plan.prompt` и имя стиля есть в `cfg.lora.adapters`;
   вернуть `{name: 1.0}`.
4. Если ничего не найдено — вернуть `{}`.

Проверка:

```bash
pytest -q tests/test_lora_config.py
```

### 1.2 `chronomorph/backends/sd15.py`

У вас уже работает день 2: img2img + ControlNet. Добавьте LoRA.

Что сделать:

1. В `_load()` после создания `pipe` (но до `pipe.to(device)`):
   - если `self.cfg.lora.enabled`, пройдите по `self.cfg.lora.adapters`:
     ```python
     for name, raw_path in self.cfg.lora.adapters.items():
         path = Path(raw_path)
         if not path.is_absolute() and not path.exists():
             candidate = PROJECT_ROOT / path
             if candidate.exists():
                 path = candidate
         if not path.exists():
             raise FileNotFoundError(...)
         pipe.load_lora_weights(str(path), adapter_name=name)
     ```
   - `adapter_name=name` — имя, под которым diffusers запомнит LoRA;
     позже его использует `set_adapters`.
2. В `render()` перед вызовом `self._pipe(**args)`:
   ```python
   from .. import lora

   weights = lora.frame_loras(frame_plan, cfg)
   if weights:
       names = list(weights)
       self._pipe.set_adapters(names, [weights[name] for name in names])
   ```
   `set_adapters` принимает имена и веса; кадр без LoRA (пустой словарь)
   просто не трогает активные адаптеры.
3. Импорты `torch`/`diffusers` остаются ленивыми. Путь дня 1–2 без LoRA
   (`cfg.lora.enabled == False`) должен продолжать работать.

Подсказки по классам/методам:

- `pipe.load_lora_weights(path, adapter_name=...)` — загрузить LoRA-файл
  (`.safetensors`) в пайплайн и дать адаптеру имя;
- `pipe.set_adapters(names, weights)` — выбрать активные адаптеры и их веса;
- `unload_lora_weights()` — убрать все LoRA (пригодится для отладки);
- `fuse_lora()` — вморозить LoRA в веса (осторожно: тяжелее по памяти).

## Зона 2 — «Данные и подготовка» (`scripts/train_lora_data.py`)

### 2.1 `load_dataset(data_dir, resolution)`

Возвращает список пар `(PIL-картинка, строка-капшен)`.

Ожидаемая структура:

```
data/styles/<стиль>/
  images/
    001.png
    002.jpg
  captions/
    001.txt
    002.txt
```

Шаги:

1. `images_dir = data_dir / "images"`, `captions_dir = data_dir / "captions"`.
   Если `images_dir` не существует — `FileNotFoundError`.
2. Пройти по отсортированным файлам `images_dir`; брать только расширения
   `.png`, `.jpg`, `.jpeg`, `.webp`.
3. Для каждого файла взять `captions_dir / f"{path.stem}.txt"`.
   Если капшена нет — запасной текст `"sks style"`.
   Иначе прочитать UTF-8 и сделать `.strip()`.
4. Открыть картинку: `Image.open(path).convert("RGB")`, привести к
   `(resolution, resolution)` через `Image.Resampling.BILINEAR`.
5. Если картинок не нашлось — поднять `RuntimeError`.
6. Вернуть список пар `(image, caption)`.

Важно: капшены читаются **вместе** с картинками;

### 2.2 `precompute_conditioning(dataset, model_id, resolution, device, dtype)`

Функция заранее готовит то, что не меняется от шага к шагу:
латенты картинок и текстовые эмбеддинги капшенов. Возвращает
`(latents, text_embeds, scheduler)`.

Шаги:

1. Лениво импортировать:
   ```python
   import torch
   from diffusers import AutoencoderKL, DDPMScheduler
   from transformers import CLIPTextModel, CLIPTokenizer
   ```
2. Загрузить части SD 1.5:
   ```python
   tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
   text_encoder = CLIPTextModel.from_pretrained(
       model_id, subfolder="text_encoder", torch_dtype=dtype
   ).to(device).eval()
   vae = AutoencoderKL.from_pretrained(
       model_id, subfolder="vae", torch_dtype=dtype
   ).to(device).eval()
   scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
   ```
3. Внутри `torch.no_grad()` пройти по `dataset`:
   - картинку перевести в float32-тензор формы `(1, 3, resolution, resolution)`
     со значениями `[-1, 1]`, затем на `device`/`dtype`;
   - `latent = vae.encode(pixel).latent_dist.sample() * 0.18215`
     (для 512×512 получается `(1, 4, 64, 64)`);
   - токенизировать капшен:
     ```python
     tokens = tokenizer(
         caption,
         padding="max_length",
         max_length=tokenizer.model_max_length,
         truncation=True,
         return_tensors="pt",
     ).input_ids.to(device)
     ```
   - `emb = text_encoder(tokens)[0]` — форма `(1, 77, 768)`;
   - складывать `latent.cpu()` и `emb.cpu()` в отдельные списки.
4. Вернуть `(latents, text_embeds, scheduler)`.

Что означают классы:

- `AutoencoderKL` — VAE SD 1.5: сжимает картинку в латент `64×64×4` и обратно;
- `CLIPTokenizer` — режет текст на токены и добивает/обрезает до 77;
- `CLIPTextModel` — превращает 77 токенов в матрицу эмбеддингов `77×768`;
- `DDPMScheduler` — расписание шума; хранит `num_train_timesteps` (обычно
  1000) и умеет добавлять шум по формуле `x_t` через `add_noise`.

## Зона 3 — «Адаптер и цикл обучения» (`scripts/train_lora_loop.py`)

### 3.1 `configure_lora(unet, rank)`

Шаги:

1. Лениво импортировать `from peft import LoraConfig`.
2. Создать конфиг:
   ```python
   lora_config = LoraConfig(
       r=rank,
       lora_alpha=rank,
       init_lora_weights="gaussian",
       target_modules=["to_q", "to_k", "to_v", "to_out.0"],
   )
   ```
3. `unet.add_adapter(lora_config)` — встроить LoRA в слои attention.
4. Заморозить всё, кроме LoRA:
   ```python
   for name, param in unet.named_parameters():
       param.requires_grad = "lora" in name.lower()
   ```

Что означают параметры:

- `r` — ранг матриц `A` и `B`; меньше — дешевле и проще, больше — ёмче;
- `lora_alpha` — масштаб; в формуле работает `alpha / r`, часто берут `alpha = r`;
- `target_modules` — имена линейных слоёв UNet (`to_q`, `to_k`, `to_v`,
  `to_out.0` — проекции attention), к которым добавляется поправка `B·A`;
- `requires_grad` — какие параметры будут обновляться оптимизатором; базовые
  веса SD 1.5 замораживаются.

### 3.2 `train_steps(...)`

Цикл обучения диффузии. На каждом шаге:

1. Случайно выбрать индексы батча:
   `indices = random.sample(range(len(latents)), min(args.batch_size, len(latents)))`.
2. Собрать батч:
   ```python
   clean = torch.cat([latents[i] for i in indices]).to(device, dtype=dtype)
   embeds = torch.cat([text_embeds[i] for i in indices]).to(device, dtype=dtype)
   ```
3. Зашумить по случайному шагу `t`:
   ```python
   noise = torch.randn_like(clean)
   timesteps = torch.randint(
       0, scheduler.config.num_train_timesteps,
       (clean.shape[0],), device=device
   ).long()
   noisy = scheduler.add_noise(clean, noise, timesteps)
   ```
4. Попросить UNet предсказать шум с учётом капшена:
   ```python
   predicted = unet(noisy, timesteps, encoder_hidden_states=embeds).sample
   loss = F.mse_loss(predicted, noise)
   ```
   Вот здесь капшен и участвует в обучении: `embeds` попадают в
   cross-attention UNet как условие.
5. Шаг оптимизатора:
   ```python
   optimizer.zero_grad()
   accelerator.backward(loss)
   optimizer.step()
   ```
6. Печатать `loss` на 1-м, последнем и каждом 50-м шаге.

Импорты `random`, `torch`, `torch.nn.functional as F` — внутри функции.

### 3.3 `save_lora(unet, output_dir)`

1. `output_dir.mkdir(parents=True, exist_ok=True)`.
2. `unet.save_attn_procs(output_dir)` — сохранить только LoRA-слои.
3. Напечатать, куда сохранены веса.

Готово, когда:

```bash
python scripts/train_lora.py --help
pytest -q tests/test_lora_config.py
python -m chronomorph run --config configs/day3.yaml --backend mock
```

Обучение на GPU не запускается в CI; если есть GPU и датасет, можно запустить:

```bash
python scripts/train_lora.py --data-dir data/styles/pixel \
  --output-dir outputs/lora/pixel --rank 8 --steps 1000 --lr 1e-4
```

## Мини-роль «наблюдатель за прогоном и отчётом»

1. Проверить, что `python scripts/train_lora.py --help` работает даже без
   установленных ML-пакетов.
2. Прогнать mock:
   ```bash
   python -m chronomorph run --config configs/day3.yaml --backend mock
   ```
   Mock не загружает реальные LoRA-веса, но проверяет, что конфиг и пайплайн
   живы; посмотреть `outputs/day3/demo.metrics.json`.
3. Если есть GPU и хотя бы один `.safetensors` из `configs/day3.yaml` (или
   свой обученный LoRA) — прогнать один-два кадра и записать результат.
   Если весов нет — честно отметить в отчёте, что реальный LoRA не
   проверялся.
4. Заполнить `docs/reports/day3.md`: команды, какие LoRA использовались,
   замеры flicker/стиль, что получилось/сломалось.

## Где что искать

| Класс/функция | Откуда | Зачем |
|---|---|---|
| `Image.open`, `Image.Resampling.BILINEAR` | Pillow | загрузка и ресайз картинок датасета |
| `AutoencoderKL` | diffusers | VAE: картинка → латент `64×64×4` |
| `CLIPTokenizer`, `CLIPTextModel` | transformers | капшен → 77 токенов → эмбеддинг `77×768` |
| `DDPMScheduler` | diffusers | расписание шума, `add_noise`, `num_train_timesteps` |
| `StableDiffusionPipeline` | diffusers | оттуда берём `.unet` |
| `peft.LoraConfig` | peft | описание LoRA-адаптера (`r`, `lora_alpha`, `target_modules`) |
| `accelerate.Accelerator` | accelerate | подготовка модели/оптимизатора и `backward` |
| `torch.nn.functional.mse_loss` | torch | функция потерь: MSE между предсказанным и настоящим шумом |
| `pipe.load_lora_weights` / `set_adapters` | diffusers | подключение и переключение LoRA в рендере |

## Частые ловушки

- **Не импортируйте torch/diffusers/transformers/peft/accelerate наверху
  файлов.** `--help` и CPU-тесты должны работать без них.
- **Капшен — это не подпись «для красоты».** Без него модель не знает, что
  изображено, и LoRA будет учить не только стиль, но и случайное содержание.
- **Триггер-токен** (`sks`, `style_x`) должен быть в капшенах и потом в
  промпте — он связывает LoRA с нужной манерой.
- **Не сломайте день 2:** при `cfg.lora.enabled == False` путь img2img +
  ControlNet должен работать как раньше.
- **Не коммитьте** `data/styles/`, `outputs/`, `.safetensors` и скачанные
  веса.

## Про готовые LoRA (SD1.5)

- Arcane: civitai #7094 (`arcane style`), #83746.
- GTA: civitai #7266 «GTA5 Artwork» (`gtav style`) — **лучший для фото→стиль**.
- pixel-art: civitai #185743 «8bitdiffuser 64x» (`pixel_art`).

Скачиваются вручную (Civitai), кладутся в `data/styles/<стиль>/`. Не коммитим.

## Критерии приёмки

- [ ] `pytest -q` зелёный (все старые тесты + `test_lora_config`).
- [ ] `frame_loras` возвращает веса для включённого LoRA и `{}` для
      выключенного.
- [ ] `sd15.py` загружает адаптеры и применяет веса через `set_adapters`.
- [ ] `scripts/train_lora.py --help` работает.
- [ ] Все три части скрипта обучения реализованы (без запуска в CI).
- [ ] `python -m chronomorph run --config configs/day3.yaml --backend mock`
      работает.
- [ ] Наблюдатель заполнил `docs/reports/day3.md`.

## Git

```bash
git switch student
git pull --rebase origin student     # новые тесты и конфиг дня 3
pytest -q tests/test_lora_config.py
git add chronomorph/lora.py chronomorph/backends/sd15.py
git add scripts/train_lora_data.py scripts/train_lora_loop.py
git commit -m "день3: LoRA-адаптеры и обучение"
git pull --rebase origin student
git push origin student
```
