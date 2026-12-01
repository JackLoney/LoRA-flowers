"""Анализ ошибок одного запуска: матрица ошибок, слабые классы, частые путаницы, галерея ошибок.

╔══ РОЛЬ ФАЙЛА ═══════════════════════════════════════════════════════════════════╗
║ Отвечает на вопрос «ГДЕ модель ошибается». Берёт confusion.npy, который train.py║
║ сохранил для запуска, и превращает его в графики и таблицы. Для галереи заново  ║
║ прогоняет модель по тесту, чтобы показать настоящие ошибочные фотографии.       ║
╚═════════════════════════════════════════════════════════════════════════════════╝

  python src/confusion_report.py --run_dir results/runs/<папка запуска>
  python src/confusion_report.py --run_dir results/runs/<папка запуска> --names cat_to_name.json --gallery 4

Результаты - в <run_dir>/analysis/ (или --out_dir):
  confusion_offdiag.png   тепловая карта ошибок (диагональ скрыта: видно только путаницы)
  weakest_classes.png     классы с наименьшей точностью
  top_confusions.csv      самые частые пары «истинный класс -> предсказанный»
  weak_classes.csv        точность по классам, по возрастанию
  gallery.png             реальные ошибочные тестовые фото для самых частых пар (нужны модель и кэш; --gallery 0 отключает)
  predictions.npy         предсказания на тесте (для повторного использования)

Матрица confusion.npy: строки - истинные классы, столбцы - предсказанные (считается в train.evaluate).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np  
import pandas as pd  
import torch  

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  
import predict as P  

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE = "#2a78d6"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
    })


def cls_name(c, names):
    """Подпись класса: «номер (название)», если названия известны, иначе просто номер."""
    return f"{c} ({names[c]})" if c in names else str(c)


def top_pairs(conf, k):
    """k самых частых ошибочных пар (истина, предсказание, число случаев) из матрицы ошибок."""
    off = conf.copy()
    np.fill_diagonal(off, 0)   # убрать верные ответы
    rows = []
    for flat in np.argsort(off, axis=None)[::-1][:k]:
        t, p = divmod(int(flat), conf.shape[1])   # индекс в плоском массиве -> (строка, столбец)
        if off[t, p] > 0:
            rows.append((t, p, int(off[t, p])))
    return rows


@torch.no_grad()
def predict_test(model, images, device, bs=256):
    """Предсказанные классы для всех тестовых картинок (центральный кроп, как при оценке)."""
    o = (D.CACHE_SIZE - D.CROP) // 2
    out = []
    for i in range(0, len(images), bs):
        x = images[i:i + bs, :, o:o + D.CROP, o:o + D.CROP]
        out.append(model(D.normalize(x, device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def to_hwc(img_uint8):
    """Тензор [3,H,W] -> массив [H,W,3], как ждёт matplotlib."""
    return img_uint8.permute(1, 2, 0).numpy()


def make_gallery(pairs, images, labels, pred, names, out_path, per_row=3):
    """Галерея: для каждой пары - до 3 ошибочных фото (истина t, но предсказано p)
    и справа один верно распознанный пример предсказанного класса для сравнения."""
    o = (D.CACHE_SIZE - D.CROP) // 2
    crop = lambda j: to_hwc(images[j, :, o:o + D.CROP, o:o + D.CROP])
    fig, axes = plt.subplots(len(pairs), per_row + 1, figsize=(2.6 * (per_row + 1), 2.9 * len(pairs)), squeeze=False)
    for r, (t, p, n) in enumerate(pairs):
        wrong = np.flatnonzero((labels == t) & (pred == p))[:per_row]    # ошибки: истина t -> предсказано p
        ok = np.flatnonzero((labels == p) & (pred == p))                 # верно распознанные примеры класса p
        ref = ok[0] if len(ok) else np.flatnonzero(labels == p)[0]
        for c in range(per_row + 1):
            ax = axes[r][c]
            ax.axis("off")
            if c < per_row and c < len(wrong):
                ax.imshow(crop(wrong[c]))
                ax.set_title(f"истина: {cls_name(t, names)}\nпредсказано: {cls_name(p, names)}", fontsize=7.5, loc="left")
            elif c == per_row:
                ax.imshow(crop(ref))
                ax.set_title(f"для сравнения:\nнастоящий {cls_name(p, names)}", fontsize=7.5, loc="left", color=BLUE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--names", help="JSON с названиями классов (как в predict.py)")
    ap.add_argument("--out_dir")
    ap.add_argument("--top", type=int, default=15, help="сколько пар в таблицу")
    ap.add_argument("--gallery", type=int, default=4, help="сколько самых частых пар показать в галерее (0 - не строить)")
    ap.add_argument("--no_pretrained", action="store_true", help="только для отладки без интернета")
    a = ap.parse_args()
    style()
    out = a.out_dir or os.path.join(a.run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    names = P.load_names(a.names) if a.names else {}

    conf = np.load(os.path.join(a.run_dir, "confusion.npy"))   # матрица, сохранённая train.py
    n_cls = conf.shape[0]
    support = conf.sum(1)   # сколько тестовых картинок в каждом классе
    acc_cls = np.divide(np.diag(conf), support, out=np.zeros(n_cls), where=support > 0)   # точность по классам
    print(f"Тестовых изображений: {conf.sum()}, общая точность: {np.trace(conf) / conf.sum():.4f}, "
          f"средняя по классам: {acc_cls[support > 0].mean():.4f}")

    # ---- таблица частых путаниц ----
    pairs = top_pairs(conf, a.top)
    tab = pd.DataFrame([{"истинный класс": t, "название (истина)": names.get(t, ""), "предсказан класс": p,
                         "название (предсказано)": names.get(p, ""), "ошибок": n, "доля от класса, %": 100 * n / support[t],
                         "изображений в классе": int(support[t])} for t, p, n in pairs])
    tab.to_csv(os.path.join(out, "top_confusions.csv"), index=False, encoding="utf-8-sig")
    print("\nСамые частые путаницы:")
    print(tab.to_string(index=False))

    # ---- слабые классы ----
    # Осторожно: у классов с малым числом тестовых картинок (20–40) точность сильно «шумит».
    weak = pd.DataFrame({"класс": range(n_cls), "название": [names.get(c, "") for c in range(n_cls)],
                         "точность, %": 100 * acc_cls, "изображений": support.astype(int)}).sort_values("точность, %")
    weak.to_csv(os.path.join(out, "weak_classes.csv"), index=False, encoding="utf-8-sig")
    print("\nСамые слабые классы:")
    print(weak.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 5))
    w = weak.head(20).iloc[::-1]
    ax.barh([cls_name(int(c), names) for c in w["класс"]], w["точность, %"], color=BLUE, height=0.6)
    ax.set_xlabel("точность на тесте, %"); ax.set_xlim(0, 100)
    ax.set_title("20 классов с наименьшей точностью")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(out, "weakest_classes.png"), dpi=200); plt.close(fig)

    # ---- матрица ошибок без диагонали ----
    # Диагональ (верные ответы) и нули скрыты (NaN), чтобы видны были только ошибки.
    off = conf.astype(float).copy()
    np.fill_diagonal(off, np.nan)
    off[off == 0] = np.nan
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(off, cmap="Blues", vmin=0, interpolation="nearest")
    ax.set_xlabel("предсказанный класс"); ax.set_ylabel("истинный класс")
    ax.set_title("Ошибки классификации (верные ответы скрыты)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("число изображений")
    fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_offdiag.png"), dpi=200); plt.close(fig)

    # ---- галерея реальных ошибок ----
    if a.gallery > 0 and pairs:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg = P.load_model(a.run_dir, device, pretrained=not a.no_pretrained)
        images, labels = D.load_cache(a.cache_dir, "test")
        pred = predict_test(model, images, device)
        np.save(os.path.join(out, "predictions.npy"), pred)
        labels = labels.numpy()
        # самопроверка: предсказания должны воспроизводить матрицу ошибок из обучения
        conf2 = np.zeros_like(conf)
        np.add.at(conf2, (labels, pred), 1)
        same = np.array_equal(conf, conf2)
        print(f"\nПроверка: матрица ошибок по новым предсказаниям {'совпадает' if same else 'НЕ совпадает'} с сохранённой"
              + ("" if same else f" (расхождение в {int(np.abs(conf - conf2).sum() / 2)} изображениях; "
                                  "для GPU допустимы редкие различия из-за численных погрешностей)"))
        make_gallery(pairs[:a.gallery], images, labels, pred, names, os.path.join(out, "gallery.png"))
    print(f"\nГотово: {out}")


if __name__ == "__main__":
    main()
