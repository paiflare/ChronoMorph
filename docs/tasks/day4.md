# Задание дня 4

> **Цель:** плавно менять стиль во времени. Между ключевыми точками таймлайна
> (`gta → arcane → pixel`) считаем `s(t) ∈ [0, 1]`, рендерим два стиля и
> смешиваем кадры. Плюс отдельно разбираемся со сферической интерполяцией
> векторов.

## Что уже готово

День 3 решён: LoRA загружается в `SD15Renderer` и применяется к кадрам через
`set_adapters`, mock и метрики работают. `pytest -q` сейчас зелёный.

## Файлы

| Файл | Что внутри |
|---|---|
| `chronomorph/morph.py` | `blend_frames` и `slerp` — смешивание кадров и векторная интерполяция |
| `chronomorph/schedule.py` | `build_plan` с переходами и easing (реэкспортирует `slerp`) |
| `chronomorph/backends/mock.py` | переход в mock-рендерере |
| `chronomorph/backends/sd15.py` | два прохода рендера и смешивание |
| `configs/day4.yaml` | таймлайн gta→arcane→pixel, `morph.mode: pixel` |
| `tests/test_morph.py` | тесты blend/slerp/mock-перехода (красные) |
| `tests/test_schedule.py` | тесты плана и переходов (часть красная) |
| `docs/reports/day4.md` | отчёт наблюдателя |

`types.py`, `config.py`, `pipeline.py`, `generate.py` — **только читать**.
`FramePlan` уже содержит нужные поля: `s`, `prompt`, `negative`, `prompt_b`,
`negative_b`, `loras`.

## Зона 1 — «Математика и время» (`chronomorph/morph.py`, `chronomorph/schedule.py`)

### 1.1 `slerp(a, b, t)` — `chronomorph/morph.py`

Сферическая интерполяция двух векторов. Требования:

- вернуть вектор той же формы;
- при `t <= 0` вернуть `a`, при `t >= 1` — `b`;
- для обычных векторов сохранять длину (смотри тест на единичных векторах);
- корректно обработать вырожденные случаи: нулевой вектор, почти
  коллинеарные векторы, противоположные векторы — без деления на ноль и без
  `NaN`;
- входные массивы не портить.

### 1.2 `build_plan(n_frames, cfg)` — `chronomorph/schedule.py`

Сейчас `build_plan` умеет только один стиль. Нужно расширить его на несколько
точек `cfg.timeline`.

Поведение:

- время кадра — `i / cfg.fps` (нумерация с нуля);
- если в `timeline` одна точка — поведение как в дне 1;
- если точек несколько:
  - до первой точки и после последней: кадр в одном стиле, `s = 0`,
    `prompt_b` и `negative_b` пустые;
  - между соседними точками A и B: доля `u ∈ [0, 1]` от времени, затем
    `s = easing(u)` по `cfg.morph.easing` (`linear` / `smoothstep`);
  - `prompt` / `negative` — стиль A, `prompt_b` / `negative_b` — стиль B;
  - на самой точке таймлайна кадр относится к начинающемуся отрезку;
- старую заглушку с `NotImplementedError` про «переходы в день 4» нужно убрать;
- не сломать полностью `test_single_style_plan`.

Проверка:

```bash
pytest -q tests/test_schedule.py
```

## Зона 2 — «Mock и переходы» (`chronomorph/backends/mock.py`)

### 2.1 `morph.blend_frames(a, b, s)`

Линейное смешивание двух кадров `uint8`:

- проверить, что формы кадров совпадают, иначе `ValueError`;
- `s <= 0` → копия `a`, `s >= 1` → копия `b` (важно не вернуть тот же объект,
  если его потом изменят);
- в середине — взвешенная смесь без переполнения `uint8`, с округлением и
  обрезкой в `0..255`;
- результат — `uint8`, той же формы;
- не портить исходные массивы.

Проверка: `pytest -q tests/test_morph.py -k "blend"`.

### 2.2 Переход в `MockRenderer.render`

Сейчас mock умеет только один стиль. Если у кадра:

- `frame_plan.prompt_b` не пустой;
- `0 < frame_plan.s < 1`;

то кадр должен быть смесью **двух** стилизаций этого же кадра: для
`frame_plan.prompt` и для `frame_plan.prompt_b`, с весом `frame_plan.s`.
Используй `morph.blend_frames`.

Остальное не ломать: проверка длины плана, детерминированность `_stylize`,
вызов `progress` для каждого кадра.

Проверка: `pytest -q tests/test_morph.py -k "mock"`.

## Зона 3 — «SD 1.5 и интеграция» (`chronomorph/backends/sd15.py`, `configs/day4.yaml`)

### 3.1 Два прохода в `SD15Renderer.render`

Сейчас `SD15Renderer` делает один проход на кадр. Для перехода нужно:

- если `frame_plan.prompt_b` задан и `0 < frame_plan.s < 1`:
  1. отрендерить кадр со стилем A (как раньше, с его LoRA-адаптером и
     ControlNet);
  2. отрендерить тот же кадр со стилем B: промпт/негатив из
     `prompt_b`/`negative_b`, LoRA-адаптер стиля B, та же карта контроля;
  3. смешать два результата через `morph.blend_frames` с весом `s`;
- иначе — один проход, как в дне 3.

Требования и ловушки:

- **не использовать одновременно оба LoRA-адаптера** на одном проходе: для
  второго прохода нужен именно адаптер стиля B;
- `lora.frame_loras` сам подбирает адаптер по промпту, если явные веса не
  переданы, — подумай, что передать во втором проходе;
- ControlNet-карта для обоих проходов одна и та же (она построена из
  оригинала);
- генератор/seed и `progress` должны продолжать работать;
- код не должен требовать GPU для импорта модуля; CPU-тесты не должны падать;
- не сломать работу без LoRA и без ControlNet.

`configs/day4.yaml` уже задаёт `timeline: gta → arcane → pixel`,
`morph.mode: pixel`, `morph.easing: smoothstep`, ControlNet и LoRA

## Мини-роль «наблюдатель за прогоном и отчётом»

1. Запускает mock-прогон `configs/day4.yaml` и проверяет, что переход виден
   на кадрах и в `demo_screenshots.jpg`.
2. Смотрит `demo.metrics.json`: `flicker`, `layers`, `frames`.
3. Если есть GPU — делает один реальный прогон (можно уменьшить `max_frames`)
   и записывает, как ведут себя LoRA-адаптеры на стыках и в середине перехода.
4. Заполняет `docs/reports/day4.md`: команды, таймлайн, замеры linear vs
   smoothstep, что видно глазами, что сломалось.
5. Если чего-то не проверить (нет GPU/весов) — честно пишет это в отчёте.

## Где искать

- `chronomorph/types.py` — поля `FramePlan`;
- `chronomorph/config.py` — `MorphConfig`, `TimelinePoint`, `AppConfig`;
- `chronomorph/lora.py` — как выбираются LoRA-адаптеры по промпту;
- `dataclasses.replace` — пригодится, чтобы собрать второй `FramePlan` без
  ручного копирования всех полей;
- `numpy` — смешивание и интерполяция векторов.

## Критерии приёмки

- [ ] `pytest -q` зелёный (все старые тесты + новые тесты дня 4).
- [ ] `morph.blend_frames` обрабатывает границы, середину и разные формы.
- [ ] `morph.slerp` сохраняет норму и не падает на вырожденных случаях.
- [ ] `build_plan` работает для любого количества стилей, с обоими easing.
- [ ] Mock-переход реально смешивает две стилизации.
- [ ] `SD15Renderer` умеет два прохода с переключением LoRA и ControlNet.
- [ ] `python -m chronomorph run --config configs/day4.yaml --backend mock`
      работает.
- [ ] Заполнен `docs/reports/day4.md`.

## Git

```bash
git switch student
git pull --rebase origin student
pytest -q tests/test_morph.py tests/test_schedule.py
git add chronomorph/morph.py chronomorph/schedule.py
git add chronomorph/backends/mock.py chronomorph/backends/sd15.py
git commit -m "день4: s(t), easing, slerp и морфинг"
git pull --rebase origin student
git push origin student
```
