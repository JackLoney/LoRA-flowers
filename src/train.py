"""Один запуск: обучение + оценка. Запуск: python src/train.py --mode lora --k 10 --r 8 --lr 1e-3 --seed 0

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ Центральный файл: берёт одну конфигурацию (режим, k, ранг, lr, seed), обучает  ║
║ модель, после каждой эпохи оценивает на валидации, останавливается по терпению,║
║ в конце считает итоговые метрики на тесте и сохраняет всё в папку запуска.     ║
║ Вызывается из run_all.py; можно запускать и отдельно из командной строки.      ║
╚════════════════════════════════════════════════════════════════════════════════╝

Сохраняется в results/runs/<имя запуска>/:
  config.json        полная конфигурация
  metrics.csv        метрики, потеря, lr, время - после каждой эпохи
  best.pt, last.pt   лучшее по валидации и последнее состояние (last - с оптимизатором,
                     расписанием, номером шага и состояниями генераторов -> возобновление)
  adapter.pt         только обучаемые веса лучшего состояния (для lora - адаптер + классификатор)
  summary.json       итог: точности, параметры, время, память, размеры файлов
  confusion.npy, per_class_acc.csv, top_confusions.csv
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  
import experiments as E  
import model as M  


def sync(device):
    """GPU работает асинхронно: чтобы корректно замерить время, надо дождаться конца вычислений."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def rng_state():
    """Снимок всех генераторов случайных чисел (нужен для точного возобновления обучения)."""
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
          "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    """Восстановление генераторов из снимка rng_state()."""
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def atomic_save(obj, path):
    """Сохраняет через временный файл, а потом переименовывает: если процесс оборвётся
    посреди записи, старый чекпоинт останется целым."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def make_optimizer(model, lr, wd):
    """AdamW только по обучаемым параметрам. Weight decay применяется к матрицам весов, но не к
    одномерным параметрам (bias, веса LayerNorm) - так принято для трансформеров."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:   # замороженные веса оптимизатор не трогает
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)


def make_scheduler(opt, total_steps, warmup_frac):
    """Расписание lr: короткий разогрев (линейный рост от ~0 до lr за warmup_frac шагов),
    потом плавное косинусное снижение до 0 к последнему шагу (total_steps = эпохи × шаги в эпохе)."""
    warm = max(1, int(total_steps * warmup_frac))

    def f(step):
        # Возвращает множитель к базовому lr на данном шаге.
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def evaluate(model, loader, device, num_classes=D.NUM_CLASSES):
    """Оценка на валидации или тесте. Возвращает потерю, общую точность, среднюю по классам
    и матрицу ошибок conf[истинный класс, предсказанный класс]."""
    model.eval()   # выключает dropout и т.п.
    loss_sum, n = 0.0, 0
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x = D.normalize(x, device)
        y = y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        # Трюк для матрицы ошибок: пару (истина, предсказание) кодируем одним числом
        # истина*102 + предсказание, считаем bincount и разворачиваем в квадрат 102x102.
        idx = y * num_classes + logits.argmax(1)
        conf += torch.bincount(idx, minlength=num_classes ** 2).view(num_classes, num_classes).cpu()
    per_class_total = conf.sum(1).clamp(min=1)               # число картинок каждого класса
    per_class = conf.diag().float() / per_class_total        # точность по каждому классу
    present = conf.sum(1) > 0
    return {
        "loss": loss_sum / n,
        "acc": conf.diag().sum().item() / n,                       # общая точность (доля верных)
        "mean_class_acc": per_class[present].mean().item(),        # среднее точностей по классам
        "confusion": conf.numpy(),
        "per_class_acc": per_class.numpy(),
        "n": n,
    }


def bench_train_step(model, device, batch_size, iters, lr, wd):
    """Время одного шага обучения (прямой + обратный проход + шаг оптимизатора) после прогрева,
    с синхронизацией GPU. Выполняется после оценки на копии оптимизатора; веса уже сохранены."""
    model.train()
    opt = make_optimizer(model, lr, wd)
    x = torch.randn(batch_size, 3, D.CROP, D.CROP, device=device)   # случайный батч: важен размер, не содержимое
    y = torch.randint(0, D.NUM_CLASSES, (batch_size,), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        opt.step()
    for _ in range(3):   # прогрев: первые шаги дольше (инициализация CUDA, кэши)
        step()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    sync(device)
    return (time.perf_counter() - t0) / iters


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def top_confusions(conf, k=15):
    """k самых частых ошибок (истинный класс -> предсказанный) из матрицы ошибок."""
    c = conf.copy()
    np.fill_diagonal(c, 0)   # диагональ - верные ответы, их убираем
    flat = np.argsort(c, axis=None)[::-1][:k]
    out = []
    for i in flat:
        t, p = divmod(int(i), c.shape[1])
        if c[t, p] > 0:
            out.append({"true_class": t, "pred_class": p, "count": int(c[t, p])})
    return out


def run(cfg):
    """Выполняет один запуск целиком. Возвращает summary (словарь итогов) или None при паузе."""
    cfg = E.full_cfg(**cfg)   # дополняем переданные настройки значениями по умолчанию
    out_dir = cfg["out_dir"] or os.path.join(cfg["runs_dir"], E.run_name(cfg))
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    # Если запуск уже завершён (есть summary.json) - ничего не делаем, просто возвращаем итог.
    if os.path.exists(summary_path) and cfg["resume"]:
        print(f"[skip] {out_dir}: уже завершён")
        with open(summary_path, encoding="utf-8") as f:
            return json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # ---------- данные ----------
    tr_x, tr_y = D.load_cache(cfg["cache_dir"], "train")
    va_x, va_y = D.load_cache(cfg["cache_dir"], "val")
    te_x, te_y = D.load_cache(cfg["cache_dir"], "test")
    # Подвыборка зависит от seed, но не от k -> вложенность S(2) ⊂ S(5) ⊂ S(10).
    sub = D.nested_subset_indices(tr_y.numpy(), cfg["k"], seed=cfg["seed"])
    train_ds = D.CachedDataset(tr_x, tr_y, sub, train=True)   # обучение: k картинок на класс, с аугментацией
    val_ds, test_ds = D.CachedDataset(va_x, va_y), D.CachedDataset(te_x, te_y)   # оценка: целиком, без аугментации
    bs = cfg["batch_size"]
    nw = cfg["num_workers"]
    ev_loader = lambda ds: DataLoader(ds, batch_size=256, shuffle=False, num_workers=nw)
    val_loader, test_loader = ev_loader(val_ds), ev_loader(test_ds)
    steps_per_epoch = math.ceil(len(train_ds) / bs)
    total_steps = steps_per_epoch * cfg["epochs"]   # расписание lr рассчитано на полный лимит эпох

    # ---------- модель ----------
    model = M.build_model(cfg["mode"], cfg["seed"], r=cfg["r"], alpha_ratio=cfg["alpha_ratio"],
                          lora_dropout=cfg["lora_dropout"], pretrained=cfg["pretrained"]).to(device)
    params = M.count_params(model)
    opt = make_optimizer(model, cfg["lr"], cfg["wd"])
    sched = make_scheduler(opt, total_steps, cfg["warmup_frac"])

    # ---------- возобновление ----------
    # st - «состояние обучения»: сколько эпох пройдено, лучшая валидация, счётчик терпения («bad»), история.
    last_path = os.path.join(out_dir, "last.pt")
    st = dict(epoch=0, step=0, best_acc=-1.0, best_loss=float("inf"), best_epoch=-1, bad=0,
              history=[], peak_mem=0, train_time=0.0)
    if cfg["resume"] and os.path.exists(last_path):
        # Запуск был прерван: подхватываем веса, оптимизатор, расписание, состояние и генераторы.
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if E.key_cfg(ck["cfg"]) != E.key_cfg(cfg):
            raise RuntimeError(f"last.pt в {out_dir} создан с другой конфигурацией")
        M.load_trainable(model, ck["trainable"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        st = ck["state"]
        set_rng_state(ck["rng"])
        print(f"[resume] {out_dir}: продолжаю с эпохи {st['epoch'] + 1}")
    else:
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        random.seed(cfg["seed"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"[run] {os.path.basename(out_dir)} | device={device} | params={params} | "
          f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    epochs_this_call = 0
    paused = False
    # ---------- обучение ----------
    # Цикл идёт, пока не исчерпан лимит эпох и не сработало терпение (patience эпох без улучшения валидации).
    while st["epoch"] < cfg["epochs"] and st["bad"] < cfg["patience"]:
        if cfg["stop_after"] is not None and epochs_this_call >= cfg["stop_after"]:
            paused = True   # искусственная пауза: нужна только тестам возобновления
            break
        ep = st["epoch"] + 1
        # Генератор порядка/аугментаций зависит только от (seed, epoch) -> возобновление точное.
        g = torch.Generator().manual_seed(cfg["seed"] * 100_003 + ep)
        loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                            generator=g, drop_last=False)
        model.train()
        sync(device)
        t0 = time.perf_counter()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = D.normalize(x, device), y.to(device)
            logits = model(x)                       # 1) прямой проход: предсказания
            loss = F.cross_entropy(logits, y)       # 2) потеря: насколько предсказания далеки от истины
            opt.zero_grad(set_to_none=True)
            loss.backward()                         # 3) обратный проход: градиенты обучаемых параметров
            if cfg["grad_clip"]:
                # защита от слишком больших скачков: общая норма градиента не больше grad_clip
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               cfg["grad_clip"])
            opt.step()                              # 4) шаг оптимизатора: обновление весов
            sched.step()                            # 5) расписание: подправить lr для следующего шага
            st["step"] += 1
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        sync(device)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        val = evaluate(model, val_loader, device)   # после эпохи - оценка на валидации
        sync(device)
        t_val = time.perf_counter() - t0

        row = dict(epoch=ep, step=st["step"], lr=opt.param_groups[0]["lr"],
                   train_loss=loss_sum / n, train_acc=correct / n,
                   val_loss=val["loss"], val_acc=val["acc"], val_mean_class_acc=val["mean_class_acc"],
                   train_time_s=t_train, val_time_s=t_val)
        st["history"].append(row)
        st["train_time"] += t_train
        if device.type == "cuda":
            # Замечание: пик памяти включает и оценку на валидации (батч 256), не только шаг обучения.
            st["peak_mem"] = max(st["peak_mem"], torch.cuda.max_memory_allocated())
        # «Лучше» = выше валидационная точность; при равенстве - ниже валидационная потеря.
        better = (val["acc"] > st["best_acc"] + 1e-12) or (
            abs(val["acc"] - st["best_acc"]) <= 1e-12 and val["loss"] < st["best_loss"])
        if better:
            st.update(best_acc=val["acc"], best_loss=val["loss"], best_epoch=ep, bad=0)   # терпение сбрасывается
            atomic_save({"trainable": M.trainable_state(model), "epoch": ep,
                         "cfg": cfg}, os.path.join(out_dir, "best.pt"))
        else:
            st["bad"] += 1   # ещё одна эпоха без улучшения
        st["epoch"] = ep
        epochs_this_call += 1
        # last.pt перезаписывается после КАЖДОЙ эпохи: по нему можно продолжить с любого места.
        atomic_save({"trainable": M.trainable_state(model), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "state": st, "rng": rng_state(), "cfg": cfg},
                    last_path)
        write_csv(os.path.join(out_dir, "metrics.csv"), st["history"], list(row.keys()))
        print(f"  ep {ep:2d} | train {row['train_loss']:.3f}/{row['train_acc']:.3f} | "
              f"val {row['val_loss']:.3f}/{row['val_acc']:.3f} | {t_train:.1f}s" +
              (" *" if better else ""))

    if paused:
        print(f"[pause] остановлено после {epochs_this_call} эпох (stop_after)")
        return None

    # ---------- итоговая оценка лучшего по валидации состояния ----------
    # Итог считается НЕ для последней эпохи, а для лучшей по валидации (best.pt).
    last_state = M.trainable_state(model)   # (эта переменная дальше не используется; на результат не влияет)
    best = torch.load(os.path.join(out_dir, "best.pt"), map_location="cpu", weights_only=False)
    M.load_trainable(model, best["trainable"])
    val = evaluate(model, val_loader, device)
    test = evaluate(model, test_loader, device)   # тест считается один раз, в самом конце, и только для отчёта
    np.save(os.path.join(out_dir, "confusion.npy"), test["confusion"])
    write_csv(os.path.join(out_dir, "per_class_acc.csv"),
              [{"class": i, "acc": float(a)} for i, a in enumerate(test["per_class_acc"])],
              ["class", "acc"])
    tc = top_confusions(test["confusion"])
    write_csv(os.path.join(out_dir, "top_confusions.csv"), tc, ["true_class", "pred_class", "count"])
    adapter = best["trainable"]
    torch.save(adapter, os.path.join(out_dir, "adapter.pt"))

    # Размер «полных весов» модели без адаптера (для сравнения с размером адаптера в таблице затрат).
    # (Проверка эквивалентности слитых весов LoRA делается не здесь, а в tests/smoke_test.py.)
    full_bytes = M.full_state_nbytes(model)
    step_time = bench_train_step(model, device, cfg["bench_batch"], cfg["bench_iters"],
                                 cfg["lr"], cfg["wd"])
    # summary.json - единственный файл, из которого aggregate.py строит все таблицы.
    summary = dict(
        run=os.path.basename(out_dir), mode=cfg["mode"], k=cfg["k"], r=cfg["r"] if cfg["mode"] == "lora" else None,
        lr=cfg["lr"], seed=cfg["seed"],
        n_train=len(train_ds), epochs_run=st["epoch"], best_epoch=st["best_epoch"],
        # early_stopped = «к концу счётчик терпения достиг предела» (на 30-й эпохе может совпасть с лимитом).
        updates=st["step"], early_stopped=st["bad"] >= cfg["patience"],
        best_val_acc=val["acc"], best_val_loss=val["loss"], val_mean_class_acc=val["mean_class_acc"],
        test_acc=test["acc"], test_mean_class_acc=test["mean_class_acc"], test_loss=test["loss"],
        params_total=params["total"], params_trainable=params["trainable"],
        params_lora=params["lora"], params_base=params["base_total"],
        train_time_s=st["train_time"], train_step_time_s=step_time,
        peak_mem_bytes=st["peak_mem"] if device.type == "cuda" else None,
        adapter_file_bytes=os.path.getsize(os.path.join(out_dir, "adapter.pt")),
        adapter_tensor_bytes=M.nbytes(adapter), full_weights_bytes=full_bytes,
        device=(torch.cuda.get_device_name(0) if device.type == "cuda" else f"cpu ({platform.processor() or platform.machine()})"),
        torch=torch.__version__, base_model=M.MODEL_NAME, pretrained=cfg["pretrained"],
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] val_acc={val['acc']:.4f} test_acc={test['acc']:.4f} "
          f"test_mean_class_acc={test['mean_class_acc']:.4f}")
    return summary


def parse():
    """Разбор аргументов командной строки: для каждой настройки из experiments.DEFAULTS
    автоматически создаётся аргумент --имя со значением по умолчанию оттуда."""
    p = argparse.ArgumentParser()
    for k, v in E.DEFAULTS.items():
        if k in ("resume", "pretrained"):
            continue
        if v is None:
            p.add_argument(f"--{k}", default=None)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--no_pretrained", action="store_true")
    a = vars(p.parse_args())
    a["resume"] = not a.pop("no_resume")
    a["pretrained"] = not a.pop("no_pretrained")
    if a["stop_after"] is not None:
        a["stop_after"] = int(a["stop_after"])
    return a


if __name__ == "__main__":
    run(parse())
