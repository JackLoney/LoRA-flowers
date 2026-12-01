"""DeiT-Tiny (ImageNet-1k) + три режима адаптации: head / full / lora.

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ Здесь собирается модель для обучения. Из timm берётся готовая DeiT-Tiny с      ║
║ предобученными весами (скачиваются при первом запуске в кэш Hugging Face).     ║
║ Режим определяет, ЧТО будет обучаться, остальное «замораживается».             ║
║ Используется: train.py (обучение), predict.py и confusion_report.py (загрузка).║
╚════════════════════════════════════════════════════════════════════════════════╝
"""
import timm
import torch

from lora import inject_lora

# Имя модели в timm: DeiT, вариант Tiny, патчи 16x16, вход 224x224, веса Facebook, предобучение ImageNet-1k.
MODEL_NAME = "deit_tiny_patch16_224.fb_in1k"
MODES = ("head", "full", "lora")


def build_model(mode, seed, num_classes=102, r=8, alpha_ratio=2.0, lora_dropout=0.0,
                pretrained=True):
    """Одинаковые для всех режимов: исходные веса и инициализация классификатора
    (определяется только seed). Режимы отличаются тем, что обучается:
      head - только классификатор;
      full - все веса;
      lora - классификатор + адаптеры LoRA в Q, K, V (исходные веса заморожены).
    """
    if mode not in MODES:
        raise ValueError(mode)
    torch.manual_seed(seed)
    # num_classes=102: timm выбрасывает исходный классификатор (1000 классов ImageNet) и создаёт новый
    # слой на 102 класса. Остальные веса - предобученные.
    model = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=num_classes)

    # Классификатор: N(0, 0.02), bias=0, свой генератор -> одинаков во всех режимах.
    # Зачем отдельный генератор: чтобы head, full и lora стартовали с ОДНОГО И ТОГО ЖЕ классификатора
    # при одном seed - иначе разница между режимами частично была бы разницей в случайной инициализации.
    g = torch.Generator().manual_seed(10_000 + seed)
    with torch.no_grad():
        model.head.weight.copy_(torch.randn(model.head.weight.shape, generator=g) * 0.02)
        model.head.bias.zero_()

    # Шаг 1: заморозить всё, кроме режима full (там обучается всё).
    for p in model.parameters():
        p.requires_grad = (mode == "full")
    # Шаг 2: для lora добавить адаптеры. Они создаются ПОСЛЕ заморозки, поэтому у новых
    # параметров lora_A / lora_B requires_grad остаётся True - именно они и обучаются.
    if mode == "lora":
        torch.manual_seed(seed)  # инициализация матриц A
        inject_lora(model, r=r, alpha=alpha_ratio * r, dropout=lora_dropout)  # новые параметры обучаемы
    # Шаг 3: классификатор нужно обучать в режимах head и lora (в full он и так обучаем).
    if mode in ("head", "lora"):
        for p in model.head.parameters():
            p.requires_grad = True
    return model


def count_params(model):
    """Считает параметры: всего, обучаемых, принадлежащих LoRA и в исходной модели без LoRA.
    Эти числа попадают в summary.json и в таблицы отчёта."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    return {"total": total, "trainable": trainable, "lora": lora, "base_total": total - lora}


def trainable_state(model):
    """Словарь {имя: тензор} ТОЛЬКО для обучаемых параметров. Поэтому adapter.pt получается
    маленьким (для LoRA ~0,5 МБ против ~21 МБ полных весов)."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, state):
    """Обратная операция: кладёт сохранённые обучаемые веса в модель, построенную build_model
    с теми же настройками (поэтому имена параметров совпадают)."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t)


def nbytes(tensors):
    """Размер словаря тензоров в байтах (для сравнения размера адаптера и полных весов)."""
    return sum(t.numel() * t.element_size() for t in tensors.values())


def full_state_nbytes(model):
    """Размер полных весов модели без адаптера (после слияния LoRA это та же архитектура)."""
    return sum(p.numel() * p.element_size() for n, p in model.named_parameters() if "lora_" not in n)
