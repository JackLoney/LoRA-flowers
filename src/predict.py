"""Пример применения обученной модели: фото цветка -> топ-k предсказаний.

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ Демонстрирует, что обученная модель реально работает «снаружи»: даёшь фото -   ║
║ получаешь названия наиболее вероятных классов. Не участвует в экспериментах.   ║
║ Функции load_model и load_names использует и confusion_report.py.              ║
╚════════════════════════════════════════════════════════════════════════════════╝

Примеры:
  python src/predict.py --run_dir results/runs/<папка запуска> --image my_flower.jpg
  python src/predict.py --run_dir results/runs/<папка запуска> --image my_flower.jpg --names flowers102_names.json
  python src/predict.py --run_dir results/runs/<папка запуска> --test_index 0     # картинка из теста + проверка метки

Что делает:
  1. читает config.json запуска (режим, ранг, seed) -> строит ту же модель, что при обучении;
  2. загружает базовую модель DeiT-Tiny (timm) - адаптер хранит только обучаемые веса, база нужна обязательно;
  3. кладёт веса из adapter.pt (лучшее по валидации состояние);
  4. готовит изображение как при оценке: короткая сторона 256, центральный кроп 224, нормализация исходной модели;
  5. печатает top-k классов с вероятностями.

Названия классов: в torchvision.datasets.Flowers102 есть только номера 0..101 (метка = официальный номер - 1).
Файл --names - JSON со словарём {"1": "pink primrose", ...} (ключи - официальные номера 1..102) или список из 102 имён.
Соответствие порядка официальной нумерации проверьте самостоятельно. Без --names выводятся только номера.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D 
import model as M 


def load_model(run_dir, device, pretrained=True):
    """Модель из папки запуска: базовые веса + обученные веса из adapter.pt."""
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)   # настройки, с которыми запуск обучался (режим, ранг и т.д.)
    # Строим модель ровно с теми же настройками, иначе имена и формы параметров не совпадут.
    model = M.build_model(cfg["mode"], cfg["seed"], r=cfg["r"], alpha_ratio=cfg["alpha_ratio"],
                          lora_dropout=cfg["lora_dropout"], pretrained=pretrained)
    state = torch.load(os.path.join(run_dir, "adapter.pt"), map_location="cpu", weights_only=True)
    M.load_trainable(model, state)   # поверх базовой модели кладём обученные веса
    return model.to(device).eval(), cfg


def preprocess(img: Image.Image):
    """Как при оценке в train.py: Resize(256) -> центральный кроп 224 (uint8, [1,3,224,224])."""
    tf = v2.Compose([v2.Resize(D.CACHE_SIZE, antialias=True), v2.CenterCrop(D.CROP)])
    return v2.functional.pil_to_tensor(tf(img.convert("RGB"))).unsqueeze(0)   # unsqueeze: добавить ось батча


def load_names(path):
    """Читает названия классов из JSON и превращает в словарь {индекс 0..101: название}."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {i: str(n) for i, n in enumerate(raw)}
    return {int(k) - 1: str(v) for k, v in raw.items()}   # ключи 1..102 -> индексы 0..101


@torch.no_grad()
def predict(model, x_uint8, device, topk=5):
    """Возвращает список (класс, вероятность) для top-k классов."""
    logits = model(D.normalize(x_uint8, device))
    probs = F.softmax(logits, dim=1)[0]   # логиты -> вероятности (в сумме 1)
    p, idx = probs.topk(topk)
    return [(int(i), float(v)) for i, v in zip(idx.cpu(), p.cpu())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="папка запуска в results/runs/")
    ap.add_argument("--image", help="путь к фотографии")
    ap.add_argument("--test_index", type=int, help="вместо файла: номер изображения из тестовой части")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--names", help="JSON с названиями классов")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no_pretrained", action="store_true", help="только для отладки без интернета")
    a = ap.parse_args()
    if (a.image is None) == (a.test_index is None):
        ap.error("укажите ровно одно из: --image или --test_index")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(a.run_dir, device, pretrained=not a.no_pretrained)
    names = load_names(a.names) if a.names else {}

    true_label = None
    if a.image:
        x = preprocess(Image.open(a.image))
        src = a.image
    else:
        # Режим проверки: берём готовую картинку из тестового кэша и знаем её настоящий класс.
        images, labels = D.load_cache(a.cache_dir, "test")
        o = (D.CACHE_SIZE - D.CROP) // 2
        x = images[a.test_index:a.test_index + 1, :, o:o + D.CROP, o:o + D.CROP]
        true_label = int(labels[a.test_index])
        src = f"test[{a.test_index}]"

    print(f"Модель: режим={cfg['mode']}, r={cfg['r'] if cfg['mode'] == 'lora' else '-'}, "
          f"k={cfg['k']}, seed={cfg['seed']} | устройство: {device}")
    print(f"Изображение: {src}")
    if true_label is not None:
        print(f"Истинный класс: {true_label}" + (f" ({names[true_label]})" if true_label in names else ""))
    print(f"Топ-{a.topk}:")
    for rank, (c, p) in enumerate(predict(model, x, device, a.topk), 1):
        name = f"  {names[c]}" if c in names else ""
        print(f"  {rank}. класс {c:3d}  {p * 100:5.1f}%{name}")


if __name__ == "__main__":
    main()
