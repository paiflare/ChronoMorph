# Задание дня 2

> **Цель:** научить пайплайн держать форму исходника с помощью ControlNet.
> Берём карты (depth / softedge / canny / pose) из ОРИГИНАЛЬНЫХ кадров и
> передаём их в рендер. Стиль пока один, LoRA ещё нет.

## Что уже готово

День 1 решён: `io_video`, `mock`, метрики, CLI, `schedule`, `windows` и
реальный `SD15Renderer` для img2img работают. `pytest -q` сейчас **зелёный** —
ваша задача держать его зелёным и добавить день 2.

## Зачем вообще карты

ControlNet — это отдельная сеть-адаптер к SD 1.5. Он не рисует карту сам:
карту-подсказку ему нужно дать на вход.

| Карта | Что содержит | Кто её делает |
|---|---|---|
| `softedge` | мягкие контуры | PIL-фильтры на CPU (зона 1) |
| `canny` | жёсткие границы | PIL-фильтры на CPU (зона 1) |
| `depth` | карта глубины | `MidasDetector` из `controlnet_aux` (зона 2) |
| `pose` | скелет человека | `OpenposeDetector` из `controlnet_aux` (зона 2) |

Карты строятся **из оригинальных кадров** и передаются в `SD15Renderer`.

## Файлы, которые трогаем сегодня

| Файл | Кто | Что внутри |
|---|---|---|
| `chronomorph/control_maps.py` | зона 1 | общая функция `extract_control_maps` + CPU-карты softedge/canny |
| `chronomorph/control_maps_aux.py` | зона 2 | ленивые depth/pose через `controlnet_aux` |
| `chronomorph/backends/sd15.py` | зона 3 | подключение ControlNet к пайплайну |
| `configs/day2.yaml` | зона 3 | `controlnet.enabled: true`, `kind: softedge`, `weight: 0.6` |
| `docs/reports/day2.md` | наблюдатель | отчёт прогонов и метрик |
| `tests/test_control_maps.py` | зона 1 | тесты формы/типа/непустоты карт (сейчас красные) |

`types.py`, `config.py`, `pipeline.py`, `generate.py` — **только читать**.

## Три основные зоны

### Зона 1 — «Карты краёв на CPU» (`chronomorph/control_maps.py`)

Ваша функция — `extract_control_maps(clip, kind="depth", resolution=None)`.

Что сделать:

1. Проверить `kind` по `ALLOWED_KINDS = {"depth", "softedge", "canny", "pose"}`.
   Если вид неизвестен — поднять `ValueError` с понятным сообщением (в тексте
   ошибки обязательно должно быть слово `kind`).
2. Для `kind in {"softedge", "canny"}`:
   - каждый кадр `clip.frames` (это `numpy`-массив `H×W×3`, `uint8`, RGB)
     перевести в `PIL.Image`;
   - если задан `resolution` — сделать `image.resize((resolution, resolution))`;
   - перевести картинку в grayscale (`image.convert("L")`);
   - найти границы фильтром `PIL.ImageFilter.FIND_EDGES`;
   - для `softedge` до и/или после найти границы добавить
     `ImageFilter.GaussianBlur(radius=...)`, чтобы линии были мягкими;
   - для `canny` можно оставить бинарный порог: всё, что больше например `32`,
     заменить на `255`, остальное — на `0`;
   - вернуть список `np.ndarray` длиной `clip.n_frames`, каждая карта
     `(H, W, 3)`, `dtype=np.uint8`. Если после `FIND_EDGES` получилось
     изображение `(H, W)` в одном канале — продублируйте его в 3 канала
     (`np.stack([arr, arr, arr], axis=-1)`).
3. Для `kind in {"depth", "pose"}`:
   - не тащить `controlnet_aux` сюда наверх;
   - лениво импортировать `control_maps_aux` и вызвать
     `control_maps_aux.extract_aux_maps(clip, kind, resolution)`.
4. Вернуть список карт: по одной на кадр.

Подсказки по классам и функциям:

- `PIL.Image.fromarray(array).convert("RGB")` — превращает numpy-кадр в картинку;
- `ImageFilter.GaussianBlur(radius=...)` — размывает, чтобы края были мягкими;
- `ImageFilter.FIND_EDGES` — простой фильтр границ, не требует нейросети;
- `Image.Resampling.BILINEAR` — аккуратный ресайз;
- `np.stack`, `np.asarray`, `np.where` — сборка и порог карты.

Готово, когда:

```bash
pytest -q tests/test_control_maps.py
```

### Зона 2 — «Карты depth и pose» (`chronomorph/control_maps_aux.py`)

Ваша функция — `extract_aux_maps(clip, kind, resolution=None)`.

Что сделать:

1. Импортировать `controlnet_aux` **внутри функции**, а не на уровне модуля.
   Если пакета нет — поднять `RuntimeError` с подсказкой:
   `pip install controlnet-aux`.
2. Взять нужный детектор:
   - для `kind == "depth"` — `MidasDetector`;
   - для `kind == "pose"` — `OpenposeDetector`.
3. Загрузить веса детектора:
   ```python
   detector = MidasDetector.from_pretrained("lllyasviel/Annotators")
   # или
   detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
   ```
   Модели скачиваются при первом запуске; это тяжёлый путь, на CPU/GPU он
   считается медленнее, поэтому его не гоняют в обычных unit-тестах.
4. Для каждого кадра `clip.frames`:
   - привести к RGB-картинке и при необходимости к `resolution×resolution`;
   - вызвать `detector(image)` — он вернёт `PIL.Image` с картой;
   - перевести результат в `np.asarray(..., dtype=np.uint8)` формы `H×W×3`.
5. Вернуть список карт длиной `clip.n_frames`.

Что означают классы:

- `MidasDetector` — обёртка вокруг предобученной сети оценки глубины
  (MiDaS). На вход получает RGB-картинку, на выходе — карту глубины.
- `OpenposeDetector` — обёртка вокруг OpenPose: находит ключевые точки тела
  и рисует скелет/тепловые карты.
- `controlnet_aux` — библиотека готовых препроцессоров для ControlNet; именно
  из неё берут `MidasDetector` и `OpenposeDetector`.

Проверка глазами (без `pytest`, если нет `controlnet_aux`/GPU):

```python
from chronomorph import io_video
from chronomorph.control_maps import extract_control_maps

clip = io_video.load_video("data/clips/demo.mp4", resolution=256, max_frames=1)
maps = extract_control_maps(clip, kind="depth", resolution=256)
print(len(maps), maps[0].shape, maps[0].dtype)
```

### Зона 3 — «ControlNet в SD 1.5» (`chronomorph/backends/sd15.py`)

Ваша функция — дописать существующий `SD15Renderer` из дня 1.

Что уже есть в `sd15.py`:

- `_load()` загружает `StableDiffusionImg2ImgPipeline` и кладёт в `self._pipe`;
- `render()` гоняет кадры через пайплайн;
- `control_maps` уже приходит параметром в `render(...)`.

Что сделать:

1. Добавить словарь чекпойнтов по виду карты:

   ```python
   CONTROLNET_MODELS = {
       "depth": "lllyasviel/control_v11f1p_sd15_depth",
       "softedge": "lllyasviel/control_v11p_sd15_softedge",
       "canny": "lllyasviel/control_v11p_sd15_canny",
       "pose": "lllyasviel/control_v11p_sd15_openpose",
   }
   ```

2. В `_load()` лениво импортировать из `diffusers`:

   - `ControlNetModel` — модель-адаптер ControlNet;
   - `StableDiffusionControlNetImg2ImgPipeline` — пайплайн SD 1.5 img2img
     с поддержкой ControlNet;
   - старый `StableDiffusionImg2ImgPipeline` оставить для случая
     `cfg.controlnet.enabled == False`.

3. Если `self.cfg.controlnet.enabled`:

   ```python
   model_id = CONTROLNET_MODELS[self.cfg.controlnet.kind]
   controlnet = ControlNetModel.from_pretrained(model_id, torch_dtype=dtype)
   pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
       self.cfg.render.model_id,
       controlnet=controlnet,
       torch_dtype=dtype,
       safety_checker=None,
       requires_safety_checker=False,
   )
   ```

   Иначе — как в дне 1:

   ```python
   pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
       self.cfg.render.model_id,
       torch_dtype=dtype,
       safety_checker=None,
       requires_safety_checker=False,
   )
   ```

4. В `render()`:
   - проверить, что если `cfg.controlnet.enabled`, то `control_maps` передан
     и его длина совпадает с `clip.n_frames` (иначе `ValueError`);
   - для каждого кадра собрать `control_image`: `Image.fromarray(control_maps[index])`,
     `.convert("RGB")`, `.resize((cfg.resolution, cfg.resolution))`;
   - в вызов пайплайна добавить:
     ```python
     control_image=control_image,
     controlnet_conditioning_scale=cfg.controlnet.weight,
     ```
5. Импорты `torch`/`diffusers` должны остаться **ленивыми** — CPU-тесты
   должны работать без них.

Что означают классы:

- `ControlNetModel` — предобученная сеть ControlNet под SD 1.5. Она не
  заменяет SD, а добавляет «удержание формы» по карте. Для каждого `kind`
  нужен свой чекпойнт из `CONTROLNET_MODELS`.
- `StableDiffusionControlNetImg2ImgPipeline` — готовый пайплайн diffusers,
  который внутри соединяет SD 1.5 img2img и переданный `ControlNetModel`.
- `cfg.controlnet.weight` превращается в `controlnet_conditioning_scale`:
  `0` — ControlNet не влияет, `0.5–0.6` — баланс, `1+` — жёсткая форма.

Готово, когда:

```bash
python -m chronomorph run --config configs/day2.yaml --dry-run
python -m chronomorph run --config configs/day2.yaml --backend mock
```

и минимум один реальный кадр на GPU проходит без падений (если GPU есть).

## Мини-роль «наблюдатель за прогоном и отчётом»

Её берёт кто-то один из трёх (можно совмещать со своей зоной). Код других
зон не правит, но следит, чтобы результат был виден.

Что сделать:

1. Убедиться, что есть клип `data/clips/demo.mp4`; если нет —
   `python -m chronomorph demo --output outputs/day1/demo.mp4` или взять свой
   клип.
2. Прогнать mock-версию и сохранить вывод:

   ```bash
   python -m chronomorph run --config configs/day2.yaml --backend mock
   ```

3. Посмотреть `outputs/day2/demo.metrics.json` и записать в
   `docs/reports/day2.md`:
   - какие команды реально запускались;
   - `flicker` дня 1 и дня 2;
   - какие `kind` карт проверялись (softedge/canny обязательно, depth/pose —
     если получилось);
   - что изменилось глазами: лицо, поза, фон;
   - что сломалось и как починили;
   - если GPU не было — честно пометить, что реальный кадр не проверен.
4. Если есть GPU — помочь зоне 3 прогнать один реальный кадр:

   ```bash
   python -m chronomorph run --config configs/day2.yaml --backend sd15 \
     --max-frames 1 --resolution 256 --output outputs/day2/one.mp4
   ```

5. Заполнить таблицу «Замеры» в `docs/reports/day2.md` и показать итог
   команде.

## Где что искать

| Класс/модуль | Откуда | Зачем |
|---|---|---|
| `PIL.Image`, `PIL.ImageFilter` | Pillow, уже в зависимостях | CPU-карты softedge/canny |
| `numpy` | уже в зависимостях | массивы кадров и карт |
| `controlnet_aux.MidasDetector` | отдельный пакет `controlnet-aux` | depth-карта |
| `controlnet_aux.OpenposeDetector` | отдельный пакет `controlnet-aux` | pose-карта |
| `diffusers.ControlNetModel` | diffusers 0.31 | загрузка ControlNet-чекпойнта |
| `diffusers.StableDiffusionControlNetImg2ImgPipeline` | diffusers 0.31 | SD 1.5 img2img + ControlNet |
| `chronomorph.generate` | только читать | уже вызывает `extract_control_maps` и передаёт карты в renderer |
| `weights.SETS` | можно расширять только в отведённом месте | `python -m chronomorph fetch --set controlnet-softedge` и т.п. |

## Частая ловушка

Карты надо строить из **оригинальных** кадров, а не из уже стилизованных.
Иначе форма «уплывёт» вместе со стилем.

Ещё ловушка: `controlnet_aux` и `diffusers` нельзя импортировать наверху
модулей — иначе CPU-тесты упадут там, где этих пакетов/моделей нет.

## Критерии приёмки

- [ ] `pytest -q` зелёный (все старые тесты + `test_control_maps`).
- [ ] softedge/canny считаются на CPU и покрыты тестом.
- [ ] depth/pose импортируют `controlnet_aux` лениво и дают понятную ошибку
      без пакета.
- [ ] `configs/day2.yaml` с `controlnet.enabled: true` работает на mock.
- [ ] Минимум один реальный кадр с ControlNet на GPU (если GPU доступен).
- [ ] Заполнен `docs/reports/day2.md` (наблюдатель).

## Git

```bash
git switch student
git pull --rebase origin student     # новые тесты и конфиг дня 2
pytest -q tests/test_control_maps.py
git add chronomorph/control_maps.py chronomorph/control_maps_aux.py
# зона 3: git add chronomorph/backends/sd15.py
git commit -m "день2: карты контроля и ControlNet"
git pull --rebase origin student
git push origin student
```
