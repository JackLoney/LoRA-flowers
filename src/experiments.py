"""Определение экспериментов (без зависимости от torch): конфигурации, имена запусков,
выбор learning rate и ранга по валидации.

╔══ РОЛЬ ФАЙЛА ════════════════════════════════════════════════════════════════════╗
║ «Схема работы» в виде кода: какие запуски нужны на каждом этапе (lr -> rank -> k)║
║ и как по результатам выбрать лучшие настройки. Сам обучать он ничего не умеет -  ║
║ запуски выполняет train.py, а порядок и вызовы организует run_all.py.            ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
import hashlib
import json
import os

# Все настройки запуска по умолчанию (их можно переопределять аргументами train.py).
DEFAULTS = dict(
    mode="lora", k=10, r=8, alpha_ratio=2.0, lora_dropout=0.0,   # режим, объём данных, параметры LoRA
    lr=1e-3, wd=0.05, epochs=30, patience=5, batch_size=32,      # обучение: lr, weight decay, лимит эпох, терпение
    warmup_frac=0.05, grad_clip=1.0, seed=0,                      # разогрев lr (доля шагов), обрезка градиента, seed
    num_workers=2, cache_dir="cache", runs_dir="results/runs", out_dir=None,   # технические настройки
    pretrained=True, resume=True, stop_after=None,                # предобучение, возобновление, пауза для тестов
    bench_batch=32, bench_iters=10,                               # замер времени шага
)
# Не влияют на результат обучения -> не входят в имя запуска и проверку совместимости.
VOLATILE = {"out_dir", "cache_dir", "num_workers", "resume", "stop_after", "runs_dir",
            "bench_batch", "bench_iters"}

MODES = ("head", "full", "lora")
# Начальные сетки learning rate (по 4 значения на режим -> равный бюджет подбора).
# У head сетка сдвинута вниз после первого прохода (оптимум оказался на границе 3e-3).
LR_GRID = {
    "head": (1e-3, 3e-3, 1e-2, 3e-2),
    "full": (1e-5, 3e-5, 1e-4, 3e-4),
    "lora": (1e-4, 3e-4, 1e-3, 3e-3),
}
RANKS = (2, 4, 8, 16)   # ранги LoRA для сравнения
KS = (2, 5, 10)         # число фото на класс
SEEDS = (0, 1, 2)       # три повтора
LR_SEARCH_RANK = 8   # ранг LoRA при подборе learning rate
LR_SEARCH_SEED = 0   # подбор lr делается на одном seed (ограничение, его нужно указать в отчёте)


def full_cfg(**kw):
    """Конфигурация = значения по умолчанию, дополненные тем, что передали."""
    return {**DEFAULTS, **kw}


def key_cfg(cfg):
    """Часть конфигурации, определяющая РЕЗУЛЬТАТ (без технических настроек).
    Для head и full параметры LoRA не имеют смысла -> обнуляются, чтобы запуски не различались зря."""
    cfg = full_cfg(**cfg)
    key = {k: v for k, v in cfg.items() if k not in VOLATILE}
    if cfg["mode"] != "lora":  # параметры LoRA для других режимов не имеют значения
        for k in ("r", "alpha_ratio", "lora_dropout"):
            key[k] = None
    return key


def run_name(cfg):
    """Имя папки запуска: режим, k, ранг, lr, seed и короткий хэш ВСЕХ значимых настроек.
    Одинаковая конфигурация -> одинаковое имя -> готовый запуск не пересчитывается
    (так запуски k=10 переиспользуются между этапами rank и k)."""
    cfg = full_cfg(**cfg)
    h = hashlib.md5(json.dumps(key_cfg(cfg), sort_keys=True).encode()).hexdigest()[:6]
    r = f"_r{cfg['r']}" if cfg["mode"] == "lora" else ""
    return f"{cfg['mode']}_k{cfg['k']}{r}_lr{cfg['lr']:g}_s{cfg['seed']}_{h}"


# ---------- списки запусков по этапам ----------
def stage_lr(**common):
    """Этап 1: по 4 значения lr для каждого из 3 режимов, k=10, seed 0 (12 запусков)."""
    return [full_cfg(mode=m, k=10, r=LR_SEARCH_RANK, lr=lr, seed=LR_SEARCH_SEED, **common)
            for m in MODES for lr in LR_GRID[m]]


def stage_rank(sel, **common):
    """Этап 2: ранги 2/4/8/16 × 3 seed для LoRA при k=10 и выбранном на этапе 1 lr (12 запусков)."""
    return [full_cfg(mode="lora", k=10, r=r, lr=sel["lr"]["lora"], seed=s, **common)
            for r in RANKS for s in SEEDS]


def stage_k(sel, **common):
    """Этап 3: 3 режима × k∈{2,5,10} × 3 seed с выбранными lr и рангом (27 конфигураций)."""
    return [full_cfg(mode=m, k=k, r=sel["r"], lr=sel["lr"][m], seed=s, **common)
            for m in MODES for k in KS for s in SEEDS]


# ---------- чтение результатов и выбор по валидации ----------
def read_summary(cfg):
    """Читает summary.json запуска, если он завершён; иначе None."""
    cfg = full_cfg(**cfg)
    path = os.path.join(cfg["out_dir"] or os.path.join(cfg["runs_dir"], run_name(cfg)),
                        "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def selected_path(runs_dir):
    """selected.json лежит рядом с папкой runs (т.е. в results/)."""
    return os.path.join(os.path.dirname(os.path.normpath(runs_dir)), "selected.json")


def load_selected(runs_dir):
    p = selected_path(runs_dir)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_selected(runs_dir, sel):
    with open(selected_path(runs_dir), "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2, ensure_ascii=False)


def select_lr(**common):
    """Для каждого режима - learning rate с лучшей валидационной точностью (ничья - меньшая потеря).
    Здесь используются ТОЛЬКО валидационные метрики; тестовые в выборе не участвуют."""
    best = {}
    for cfg in stage_lr(**common):
        s = read_summary(cfg)
        if s is None:
            continue
        # Ключ сравнения: сначала выше точность, при равенстве - ниже потеря (поэтому минус).
        key = (s["best_val_acc"], -s["best_val_loss"])
        m = cfg["mode"]
        if m not in best or key > best[m][0]:
            best[m] = (key, cfg["lr"])
    missing = [m for m in ("head", "full", "lora") if m not in best]
    if missing:
        raise RuntimeError(f"Нет завершённых запусков подбора lr для режимов: {missing}")
    return {m: v[1] for m, v in best.items()}


def select_rank(lr_lora, **common):
    """Ранг с лучшей средней по seed валидационной точностью (ничья - меньший ранг)."""
    best_r, best_acc = None, -1.0
    for r in RANKS:   # ранги перебираются по возрастанию, поэтому при равенстве остаётся меньший
        accs = []
        for s in SEEDS:
            summ = read_summary(full_cfg(mode="lora", k=10, r=r, lr=lr_lora, seed=s, **common))
            if summ is not None:
                accs.append(summ["best_val_acc"])
        if accs and sum(accs) / len(accs) > best_acc + 1e-12:
            best_r, best_acc = r, sum(accs) / len(accs)
    if best_r is None:
        raise RuntimeError("Нет завершённых запусков этапа rank")
    return best_r
