"""Данные: Oxford Flowers 102.

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ 1) один раз скачивает датасет и сохраняет уменьшенные картинки в «кэш»;        ║
║ 2) выбирает k изображений на класс для обучения (малые обучающие выборки);     ║
║ 3) отдаёт картинки модели: с аугментацией при обучении, без неё при оценке.    ║
║ Используется: run_all.py (build_cache), train.py, predict.py, confusion_report.║
╚════════════════════════════════════════════════════════════════════════════════╝

Чтобы эксперименты шли быстро, изображения один раз декодируются и сохраняются
в кэш: uint8-тензоры 3x256x256 (короткая сторона -> 256, затем центральный
квадрат 256x256). Дальше:
  * оценка (val/test): центральный кроп 224 из кэша = стандартное Resize(256)+CenterCrop(224);
  * обучение: RandomResizedCrop(224, scale=(0.5, 1)) + горизонтальное отражение,
    кроп берётся из того же квадрата 256x256 (небольшое упрощение: края
    вытянутых фотографий в обучающие кропы не попадают).

Официальное разбиение torchvision: train=1020, val=1020, test=6149.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Нормализация исходной модели (timm deit_tiny_patch16_224.fb_in1k: ImageNet default).
# Эти числа обязательны: веса модели «привыкли» к входу в таком масштабе.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CACHE_SIZE = 256          # размер картинок в кэше
CROP = 224                # размер входа модели
NUM_CLASSES = 102
SPLITS = ("train", "val", "test")


def cache_path(cache_dir, split):
    return os.path.join(cache_dir, f"flowers102_{split}_{CACHE_SIZE}.pt")


def build_cache(root="data", cache_dir="cache"):
    """Скачивает Flowers102 (если нужно) и строит кэш для всех трёх частей."""
    from torchvision.datasets import Flowers102

    os.makedirs(cache_dir, exist_ok=True)
    # Resize: короткая сторона -> 256; CenterCrop: вырезаем центральный квадрат 256x256.
    tf = v2.Compose([v2.Resize(CACHE_SIZE, antialias=True), v2.CenterCrop(CACHE_SIZE)])
    for split in SPLITS:
        path = cache_path(cache_dir, split)
        if os.path.exists(path):
            print(f"[cache] {split}: уже есть")
            continue
        ds = Flowers102(root=root, split=split, download=True)   # официальное разбиение
        images = torch.empty(len(ds), 3, CACHE_SIZE, CACHE_SIZE, dtype=torch.uint8)
        labels = torch.empty(len(ds), dtype=torch.long)
        for i in range(len(ds)):
            img, lab = ds[i]
            images[i] = v2.functional.pil_to_tensor(tf(img))
            labels[i] = lab   # метки torchvision: 0..101 (в оригинальном файле 1..102)
        torch.save({"images": images, "labels": labels}, path)
        print(f"[cache] {split}: {len(ds)} изображений -> {path}")


def load_cache(cache_dir, split):
    d = torch.load(cache_path(cache_dir, split), map_location="cpu", weights_only=True)
    return d["images"], d["labels"]


def nested_subset_indices(labels, k, seed, num_classes=NUM_CLASSES):
    """k изображений на класс. Для фиксированного seed подвыборки вложены:
    S(2) ⊂ S(5) ⊂ S(10), потому что перемешивание внутри класса не зависит от k.

    Важно: в обучающей части РОВНО 10 картинок на класс, поэтому при k=10 берётся вся часть
    при любом seed. Значит, при k=10 разные seed отличаются только инициализацией, порядком
    батчей и аугментациями, а не выбором фотографий."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)   # генератор зависит только от seed
    out = []
    for c in range(num_classes):
        idx = np.flatnonzero(labels == c)   # номера картинок класса c
        rng.shuffle(idx)                    # перемешали (одинаково для любого k)
        if len(idx) < k:
            raise ValueError(f"В классе {c} только {len(idx)} изображений, нужно {k}")
        out.append(idx[:k])                 # первые k -> чем больше k, тем «шире» тот же список
    return np.concatenate(out)


class CachedDataset(Dataset):
    """Набор картинок из кэша. indices - какие картинки брать (для подвыборки);
    train=True включает аугментацию, иначе - детерминированный центральный кроп."""

    def __init__(self, images, labels, indices=None, train=False):
        self.images, self.labels = images, labels
        self.indices = np.arange(len(labels)) if indices is None else np.asarray(indices)
        self.train = train
        # Аугментации только для обучения: случайный кроп (50–100% площади, ресайз до 224)
        # и случайное отражение по горизонтали. Они «размножают» малую выборку.
        self.aug = v2.Compose([
            v2.RandomResizedCrop(CROP, scale=(0.5, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])    # номер картинки в кэше
        x = self.images[j]
        if self.train:
            x = self.aug(x)
        else:
            o = (CACHE_SIZE - CROP) // 2        # отступ для центрального кропа (16 пикселей)
            x = x[:, o:o + CROP, o:o + CROP]
        return x, int(self.labels[j])


_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


def normalize(x_uint8, device):
    """uint8 [B,3,H,W] -> float, нормализация исходной модели, на нужном устройстве.
    Делается на GPU (после переноса), чтобы загрузчик данных не тратил время на float-пересчёт."""
    x = x_uint8.to(device, non_blocking=True).float().div_(255.0)   # 0..255 -> 0..1
    return (x - _MEAN.to(device)) / _STD.to(device)                 # (x - среднее) / отклонение
