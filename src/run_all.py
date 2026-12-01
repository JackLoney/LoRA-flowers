"""Оркестратор экспериментов. Запуски идемпотентны: завершённые пропускаются,
прерванные продолжаются с last.pt.

╔══ РОЛЬ ФАЙЛА ══════════════════════════════════════════════════════════════════╗
║ Это «кнопка запуска» всей работы. Он ничего не считает сам: берёт списки       ║
║ запусков из experiments.py, по очереди передаёт их в train.py, а после этапов  ║
║ lr и rank записывает лучший выбор в results/selected.json.                     ║
╚════════════════════════════════════════════════════════════════════════════════╝

  python src/run_all.py cache            # скачать Flowers102 и построить кэш
  python src/run_all.py lr               # этап 1: подбор learning rate (3 режима x 4 значения, k=10, seed 0)
  python src/run_all.py rank             # этап 2: ранг r in {2,4,8,16}, k=10, 3 seed
  python src/run_all.py k                # этап 3: k in {2,5,10} x 3 режима x 3 seed
  python src/run_all.py all              # всё по порядку
Опции: --dry_run (только список), --epochs N (для быстрой проверки), --runs_dir, --cache_dir.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  
import experiments as E  


def execute(cfgs, dry):
    """Выполняет список конфигураций по очереди (или только печатает его при dry=True)."""
    seen, uniq = set(), []
    for c in cfgs:                       # одинаковые запуски разных этапов выполняются один раз
        n = E.run_name(c)
        if n not in seen:
            seen.add(n)
            uniq.append(c)
    print(f"Запусков: {len(uniq)} (в списке {len(cfgs)})")
    if dry:
        for c in uniq:
            print("  ", E.run_name(c))
        return
    import train as T   # импорт здесь, чтобы --dry_run работал без torch
    for i, c in enumerate(uniq, 1):
        print(f"\n=== [{i}/{len(uniq)}] {E.run_name(c)}")
        T.run(c)   # завершённый запуск train.run сам пропустит, прерванный - продолжит


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["cache", "lr", "rank", "k", "all"])
    p.add_argument("--runs_dir", default="results/runs")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--data_root", default="data")
    p.add_argument("--epochs", type=int, default=E.DEFAULTS["epochs"])
    p.add_argument("--num_workers", type=int, default=E.DEFAULTS["num_workers"])
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    # Настройки, общие для всех запусков этого вызова.
    common = dict(runs_dir=a.runs_dir, cache_dir=a.cache_dir, epochs=a.epochs, num_workers=a.num_workers)
    stages = ["cache", "lr", "rank", "k"] if a.stage == "all" else [a.stage]

    for st in stages:
        if st == "cache":
            if not a.dry_run:
                D.build_cache(a.data_root, a.cache_dir)
        elif st == "lr":
            execute(E.stage_lr(**common), a.dry_run)
            if not a.dry_run:
                # После запусков: выбрать лучший lr по валидации и записать в selected.json.
                sel = E.load_selected(a.runs_dir)
                sel["lr"] = E.select_lr(**common)
                E.save_selected(a.runs_dir, sel)
                print("Выбранные lr:", sel["lr"])
        elif st == "rank":
            sel = E.load_selected(a.runs_dir)
            lr_lora = sel.get("lr", {}).get("lora") if sel else None   # lr LoRA берётся из этапа lr
            if lr_lora is None:
                if not a.dry_run:
                    raise SystemExit("Сначала выполните этап lr")
                lr_lora = E.LR_GRID["lora"][2]   # заглушка только для --dry_run
            execute(E.stage_rank({"lr": {"lora": lr_lora}}, **common), a.dry_run)
            if not a.dry_run:
                sel["r"] = E.select_rank(lr_lora, **common)
                E.save_selected(a.runs_dir, sel)
                print("Выбранный ранг:", sel["r"])
        elif st == "k":
            sel = E.load_selected(a.runs_dir)
            if "r" not in sel and not a.dry_run:
                raise SystemExit("Сначала выполните этапы lr и rank")
            sel.setdefault("r", 8)   # значения по умолчанию нужны только для --dry_run
            sel.setdefault("lr", {m: E.LR_GRID[m][1] for m in E.MODES})
            execute(E.stage_k(sel, **common), a.dry_run)


if __name__ == "__main__":
    main()
