"""LoRA для проекций Q, K, V трансформера (собственная реализация).

╔══ ЧТО ЭТО И ЗАЧЕМ ══════════════════════════════════════════════════════════════╗
║ Идея LoRA: не менять большую матрицу весов W, а ЗАМОРОЗИТЬ её и рядом учить     ║
║ маленькую поправку ΔW = B·A «низкого ранга r». Параметров в поправке в десятки  ║
║ раз меньше, чем в W, а поведение слоя всё равно можно заметно изменить.         ║
║ Файл используется в model.py (функция inject_lora при режиме "lora").           ║
╚═════════════════════════════════════════════════════════════════════════════════╝

В timm ViT/DeiT проекции Q, K, V - один nn.Linear(d, 3d) с выходом [Q; K; V]
(в Attention.forward выход перекладывается как reshape(B, N, 3, heads, head_dim)).
Здесь для каждой из трёх проекций заводится СВОЙ адаптер ранга r:

    y = W x + b + (alpha / r) * [ B_q A_q x ;  B_k A_k x ;  B_v A_v x ]

A инициализируется равномерно U(-1/sqrt(d_in), 1/sqrt(d_in)) (как у PEFT),
B - нулями, поэтому в начале обучения модель совпадает с исходной.

Число параметров адаптера в одном блоке: 3 * r * (d_in + d_out/3).
Для DeiT-Tiny (d=192): 1152 * r на блок, 12 блоков -> 13 824 * r всего.

Замечание для отчёта: PEFT с target_modules=["qkv"] ставит ОДИН адаптер на объединённую
матрицу 192 -> 576 (768 * r параметров на блок) - это другая параметризация.
"""
import math

import torch
import torch.nn as nn


class LoRAQKV(nn.Module):
    """Обёртка вокруг исходного слоя qkv: выдаёт его ответ плюс поправку LoRA."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        d_in, d_out = base.in_features, base.out_features   # для DeiT-Tiny: 192 -> 576
        if d_out % 3 != 0:
            raise ValueError("Ожидается объединённая проекция QKV (d_out кратно 3)")
        self.base = base             # исходный слой; его веса заморожены в model.py (requires_grad=False)
        self.r = r                   # ранг: «ширина» поправки; чем больше, тем выразительнее адаптер
        self.alpha = alpha           # коэффициент масштаба (у нас alpha = 2*r)
        self.scaling = alpha / r     # поправка домножается на alpha/r (у нас всегда 2)
        self.dim = d_out // 3        # размер одной из трёх частей (Q, K или V) = 192

        # lora_A: сжимает вход 192 -> r;  lora_B: разворачивает r -> 192.
        # Первая размерность 3 - это отдельная пара матриц для Q, для K и для V.
        self.lora_A = nn.Parameter(torch.empty(3, r, d_in))
        # B = нули: поправка в начале равна нулю, значит модель стартует ТОЧНО как исходная.
        # (Если бы обе матрицы были нулевыми, градиенты к обеим были бы нулевыми и обучение
        #  не сдвинулось бы; при нулевой B и случайной A градиент к B ненулевой с первого шага.)
        self.lora_B = nn.Parameter(torch.zeros(3, self.dim, r))
        bound = 1.0 / math.sqrt(d_in)
        nn.init.uniform_(self.lora_A, -bound, bound)   # случайная A той же схемой, что в PEFT
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()  # у нас dropout=0 -> ничего не делает

    def delta_weight(self):
        """Добавка к матрице W формы [3*dim, d_in]: scaling * B_i A_i для i in {q,k,v}.
        Нужна, чтобы «слить» адаптер с исходными весами (W + ΔW) и получить обычный слой."""
        return (self.scaling * torch.bmm(self.lora_B, self.lora_A)).reshape(3 * self.dim, -1)

    def forward(self, x):
        out = self.base(x)   # обычный ответ исходного слоя: [..., 576]
        # Обозначения einsum: ... = любые лишние оси (батч, токены); i = 192 входа; k = 3 (Q/K/V);
        # r = ранг; d = 192 выхода одной части.
        # Шаг 1: A·x для каждой из трёх проекций: [..., i] x [k, r, i] -> [..., k, r]
        h = torch.einsum("...i,kri->...kr", self.drop(x), self.lora_A)
        # Шаг 2: B·(A·x): [..., k, r] x [k, d, r] -> [..., k, d]; flatten склеивает три части
        # обратно в вектор длины 3*192 = [поправка Q | поправка K | поправка V].
        delta = torch.einsum("...kr,kdr->...kd", h, self.lora_B).flatten(-2)
        return out + self.scaling * delta


def inject_lora(model, r: int, alpha: float, dropout: float = 0.0):
    """Заменяет attn.qkv во всех блоках на LoRAQKV. Исходные веса остаются в .base."""
    for blk in model.blocks:   # у DeiT-Tiny 12 блоков трансформера
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, r, alpha, dropout)
    return model
