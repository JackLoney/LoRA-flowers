# LoRA для DeiT-Tiny на Oxford Flowers 102

Сравнение трёх способов адаптации предобученной модели при ограниченной разметке:
только классификатор / полное дообучение / LoRA в Q, K, V. План: см. `PLAN.md`.

## Источники
- Данные: [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) через `torchvision.datasets.Flowers102`
  (официальное разбиение: 1 020 / 1 020 / 6 149).
- Модель и веса: `timm/deit_tiny_patch16_224.fb_in1k` (загружаются timm автоматически).
- Метод: [LoRA, arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Реализация LoRA – **собственная** (`src/lora.py`), PEFT не используется. Отличие от PEFT: отдельный адаптер ранга r
  на каждую из Q, K, V (в PEFT при `target_modules=["qkv"]` – один адаптер на объединённую матрицу 192→576).
- Заимствований внешнего кода нет; код написан вручную с корректировкой ИИ-ассистента и проверен тестами (`tests/smoke_test.py`).

## Запуск (Colab / Kaggle с GPU)
```bash
pip install -r requirements.txt
python tests/smoke_test.py            # проверка логики (без интернета, ~2-3 мин на CPU)
python src/run_all.py cache           # скачать данные, построить кэш
python src/run_all.py all             # этапы lr -> rank -> k (можно прерывать и перезапускать)
python src/aggregate.py               # таблицы и графики в results/tables, results/figures
```
Один запуск: `python src/train.py --mode lora --k 10 --r 8 --lr 1e-3 --seed 0`.
`--dry_run` у `run_all.py` печатает список запусков, `--epochs 2` – быстрая проверка пайплайна.

## Структура
```
src/    data.py model.py lora.py experiments.py train.py run_all.py aggregate.py
tests/  smoke_test.py
results/runs/<запуск>/   config.json, metrics.csv, best.pt, last.pt, adapter.pt, summary.json,
                         confusion.npy, per_class_acc.csv, top_confusions.csv
results/selected.json    выбранные по валидации lr и ранг
results/tables, results/figures
```
Каждая строка таблиц строится из `summary.json` запусков; конфигурация лежит рядом (`config.json`).

## Что сохраняется при обучении
Метрики, потери, lr и время – после каждой эпохи (`metrics.csv`); `best.pt` (лучшая по валидации точность,
ничья – меньшая потеря) и `last.pt` (с оптимизатором, расписанием, номером шага и состояниями генераторов →
точное возобновление; проверено тестом). Сохраняются только обучаемые веса; база – `deit_tiny_patch16_224.fb_in1k`.

## Окружение, на котором получены результаты
Python 3.12.0, torch 2.14.1+cu126, torchvision 0.29.1+cu126, timm 1.0.31;
NVIDIA GeForce GTX 1650 (4 ГБ), Windows. Базовая модель: timm/deit_tiny_patch16_224.fb_in1k.
Остальные библиотеки – по requirements.txt (pandas, matplotlib, tabulate, numpy, pillow).

## Детали, существенные для воспроизводимости
- Кэш: изображения → короткая сторона 256 → центральный квадрат 256×256 (uint8). Оценка: центральный кроп 224.
  Обучение: RandomResizedCrop(224, scale 0,5–1) из квадрата 256 + отражение.
- Вложенные подвыборки: S(2) ⊂ S(5) ⊂ S(10) при фиксированном seed; seed меняет выбор фотографий.
- LoRA: A ~ U(±1/√d_in), B = 0, масштаб α/r с α = 2r; dropout адаптера 0.
- AdamW, weight decay 0,05 (не применяется к bias и LayerNorm), warmup 5% + косинус, clip-grad 1,0, batch 32.
- Скорость: `train_step_time_s` – шаг обучения после прогрева с синхронизацией GPU (синтетический батч 32).
- Пиковая память – только на GPU (`max_memory_allocated`).
