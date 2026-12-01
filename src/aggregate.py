"""Сбор результатов: таблицы (CSV + Markdown) и графики из results/runs/*/summary.json.
  python src/aggregate.py --runs_dir results/runs --out_dir results

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ Превращает папки запусков в то, что идёт в отчёт: усредняет результаты по seed,║
║ строит таблицы (results/tables) и графики (results/figures). Новых запусков не ║
║ делает - только читает готовые summary.json и metrics.csv.                     ║
╚════════════════════════════════════════════════════════════════════════════════╝

Таблицы:  lr_search, rank, k_curve, cost  (среднее ± std по seed, ddof=1)
Графики:  rank.png, k_curve.png, learning_curves.png
Для выбора настроек используется ТОЛЬКО валидация; тестовые метрики лишь отчитываются.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")   # рисовать в файл, без окна
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E  

# Категориальная палитра (слоты 1-3, валидирована на все пары), светлая поверхность.
# Один и тот же режим всегда одного цвета на всех графиках.
COLORS = {"head": "#2a78d6", "full": "#eb6834", "lora": "#1baf7a"}
LABELS = {"head": "Только классификатор", "full": "Полное дообучение", "lora": "LoRA (Q, K, V)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style():
    """Единый внешний вид графиков (цвета, сетка, шрифты)."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
    })


def load_runs(runs_dir):
    """Читает все summary.json в таблицу pandas: одна строка = один завершённый запуск."""
    rows = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def ms(series, pct=True, digits=2):
    """Форматирует «среднее ± стандартное отклонение» по seed (pct=True - в процентах).
    ddof=1: выборочное отклонение; при одном запуске отклонение не определено - выводится только среднее."""
    m, s = series.mean(), series.std(ddof=1) if len(series) > 1 else float("nan")
    k = 100 if pct else 1
    return f"{m * k:.{digits}f} ± {s * k:.{digits}f}" if len(series) > 1 else f"{m * k:.{digits}f}"


def save_table(df, out_dir, name):
    """Сохраняет таблицу в CSV (utf-8-sig, чтобы Excel правильно читал «±») и в Markdown, и печатает её."""
    df.to_csv(os.path.join(out_dir, "tables", f"{name}.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "tables", f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    print(f"\n## {name}\n{df.to_string(index=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "figures"), exist_ok=True)
    style()
    df = load_runs(a.runs_dir)
    if df.empty:
        raise SystemExit("Нет завершённых запусков")
    sel = E.load_selected(a.runs_dir)   # выбранные lr и ранг (из results/selected.json)
    print("Выбранные настройки:", sel)

    # ---- подбор lr (по валидации) ----
    # Запуски этапа 1: k=10, seed 0 (для LoRA - ранг 8). Таблица показывает, как lr влияет на валидацию.
    lr = df[(df.k == 10) & (df.seed == E.LR_SEARCH_SEED) & ((df["mode"] != "lora") | (df.r == E.LR_SEARCH_RANK))]
    lr_t = (lr[["mode", "lr", "best_val_acc", "best_val_loss", "best_epoch", "epochs_run"]]
            .sort_values(["mode", "lr"]).rename(columns={"best_val_acc": "val_acc", "best_val_loss": "val_loss"}))
    save_table(lr_t, a.out_dir, "lr_search")

    # ---- ранг ----
    # LoRA при k=10 и выбранном lr; группировка по рангу, статистика по 3 seed.
    if "lr" in sel:
        rk = df[(df["mode"] == "lora") & (df.k == 10) & (df.lr == sel["lr"]["lora"])]
        rows = []
        for r, g in rk.groupby("r"):
            rows.append({"r": int(r), "n_seeds": len(g), "val_acc, %": ms(g.best_val_acc),
                         "test_acc, %": ms(g.test_acc), "test_mean_class_acc, %": ms(g.test_mean_class_acc),
                         "params_LoRA": int(g.params_lora.iloc[0]), "params_trainable": int(g.params_trainable.iloc[0]),
                         "adapter+head, KB": f"{g.adapter_tensor_bytes.iloc[0] / 1024:.0f}",
                         "time, s": ms(g.train_time_s, False, 1), "epochs": ms(g.epochs_run, False, 1)})
        if rows:
            save_table(pd.DataFrame(rows), a.out_dir, "rank")
            fig, ax = plt.subplots(figsize=(5.6, 3.6))
            g = rk.groupby("r").test_acc.agg(["mean", "std"]).fillna(0) * 100
            ax.errorbar(g.index, g["mean"], yerr=g["std"], color=COLORS["lora"], marker="o", capsize=3)   # планки = разброс по seed
            ax.set_xscale("log", base=2); ax.set_xticks(g.index); ax.set_xticklabels(g.index.astype(int))
            ax.set_xlabel("ранг LoRA r"); ax.set_ylabel("точность на тесте, %")
            ax.set_title("Качество LoRA в зависимости от ранга (k = 10, среднее ± std по seed)")
            fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "figures", "rank.png"), dpi=200); plt.close(fig)

    # ---- объём данных ----
    # Для каждого режима берутся запуски с ЕГО выбранным lr (для LoRA - ещё и выбранный ранг).
    if "r" in sel and "lr" in sel:
        sub = []
        for m in E.MODES:
            q = df[(df["mode"] == m) & (df.lr == sel["lr"][m])]
            if m == "lora":
                q = q[q.r == sel["r"]]
            sub.append(q)
        kd = pd.concat(sub)
        rows = []
        for (m, k), g in kd.groupby(["mode", "k"]):
            rows.append({"mode": m, "k": int(k), "n_seeds": len(g), "val_acc, %": ms(g.best_val_acc),
                         "test_acc, %": ms(g.test_acc), "test_mean_class_acc, %": ms(g.test_mean_class_acc),
                         "epochs_run": ms(g.epochs_run, False, 1), "best_epoch": ms(g.best_epoch, False, 1),
                         "updates": ms(g.updates, False, 0)})
        if rows:
            save_table(pd.DataFrame(rows), a.out_dir, "k_curve")
            fig, ax = plt.subplots(figsize=(5.6, 3.6))
            for m in E.MODES:
                g = kd[kd["mode"] == m].groupby("k").test_acc.agg(["mean", "std"]).fillna(0) * 100
                if len(g):
                    ax.errorbar(g.index, g["mean"], yerr=g["std"], color=COLORS[m], marker="o", capsize=3,
                                label=LABELS[m])
            ax.set_xscale("log"); ax.set_xticks(list(E.KS)); ax.set_xticklabels(list(E.KS))
            ax.minorticks_off()
            ax.set_xlabel("изображений на класс k"); ax.set_ylabel("точность на тесте, %")
            ax.set_title("Качество и объём разметки (среднее ± std по seed)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=1.5, columnspacing=1.0, fontsize=8.5)
            fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "figures", "k_curve.png"), dpi=200); plt.close(fig)

        # ---- стоимость (k=10) ----
        # Параметры, время, память, размер весов - сравнение «цены» трёх способов.
        rows = []
        for m in E.MODES:
            g = kd[(kd["mode"] == m) & (kd.k == 10)]
            if len(g):
                rows.append({"mode": m, "params_total": int(g.params_total.iloc[0]),
                             "params_trainable": int(g.params_trainable.iloc[0]),
                             "updates": ms(g.updates, False, 0), "train_time, s": ms(g.train_time_s, False, 1),
                             "step_time, ms": ms(g.train_step_time_s * 1000, False, 1),
                             "peak_mem, MB": (f"{g.peak_mem_bytes.mean() / 2**20:.0f}"
                                              if g.peak_mem_bytes.notna().all() else "n/a"),
                             "trainable_weights, KB": f"{g.adapter_tensor_bytes.iloc[0] / 1024:.0f}",
                             "full_weights, MB": f"{g.full_weights_bytes.iloc[0] / 2**20:.1f}",
                             "device": g.device.iloc[0]})
        if rows:
            save_table(pd.DataFrame(rows), a.out_dir, "cost")

        # ---- кривые обучения (k=10, seed 0) ----
        # Берутся из metrics.csv запусков: потеря на обучении/валидации и точность на валидации по эпохам.
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        ok = False
        for m in E.MODES:
            q = kd[(kd["mode"] == m) & (kd.k == 10) & (kd.seed == 0)]
            if q.empty:
                continue
            mp = os.path.join(a.runs_dir, q.iloc[0].run, "metrics.csv")
            if not os.path.exists(mp):
                continue
            h = pd.read_csv(mp); ok = True
            axes[0].plot(h.epoch, h.train_loss, color=COLORS[m], label=LABELS[m])
            axes[0].plot(h.epoch, h.val_loss, color=COLORS[m], linestyle="--")
            axes[1].plot(h.epoch, h.val_acc * 100, color=COLORS[m], label=LABELS[m])
        if ok:
            axes[0].set_title("Потеря: обучение (сплошная), валидация (пунктир)")
            axes[1].set_title("Точность на валидации, %")
            from matplotlib.ticker import MaxNLocator
            for ax in axes:
                ax.set_xlabel("эпоха"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            axes[1].legend(loc="upper center", bbox_to_anchor=(-0.15, -0.2), ncol=3, fontsize=8.5)
            fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "figures", "learning_curves.png"), dpi=200)
        plt.close(fig)
    print("\nГотово:", os.path.join(a.out_dir, "tables"), "и", os.path.join(a.out_dir, "figures"))


if __name__ == "__main__":
    main()
