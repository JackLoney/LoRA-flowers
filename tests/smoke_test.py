"""Проверки логики на синтетических данных (без интернета, без предобученных весов).
Запуск: python tests/smoke_test.py

╔══ РОЛЬ ФАЙЛА ════════════════════════════════════════════════════════════════════╗
║ Быстрые автоматические проверки, что механика проекта работает правильно:        ║
║ LoRA ничего не ломает на старте, параметры считаются верно, обучение возобновля- ║
║ ется точно, схема этапов даёт нужное число запусков. Тесты используют случайные  ║
║ картинки и модель без предобучения, поэтому качество (точность) здесь не важно - ║
║ проверяется только корректность кода.                                            ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import data as D  
import experiments as E 
import model as M  
import train as T 
from lora import LoRAQKV  


def make_fake_cache(cache_dir, per_class_train=2, per_class_eval=1):
    """Делает поддельный кэш: случайные картинки, по несколько штук на каждый из 102 классов."""
    os.makedirs(cache_dir, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    for split, per in (("train", per_class_train), ("val", per_class_eval), ("test", per_class_eval)):
        labels = torch.arange(D.NUM_CLASSES).repeat_interleave(per)
        imgs = torch.randint(0, 256, (len(labels), 3, D.CACHE_SIZE, D.CACHE_SIZE),
                             dtype=torch.uint8, generator=g)
        torch.save({"images": imgs, "labels": labels}, D.cache_path(cache_dir, split))


def test_nested_subsets():
    # Проверка: подвыборки вложены (2 ⊂ 5 ⊂ 10), имеют нужный размер, а другой seed даёт другой выбор.
    labels = np.repeat(np.arange(102), 10)
    s2, s5, s10 = (set(D.nested_subset_indices(labels, k, seed=3)) for k in (2, 5, 10))
    assert s2 < s5 < s10 and len(s2) == 204 and len(s5) == 510 and len(s10) == 1020
    assert set(D.nested_subset_indices(labels, 2, seed=4)) != s2   # seed меняет выбор
    print("ok  вложенные подвыборки")


def test_lora_identity_and_merge():
    # Две проверки LoRA: (1) при B=0 модель с LoRA даёт тот же ответ, что без неё;
    # (2) «слитые» веса (W + ΔW) дают тот же ответ, что отдельный адаптер.
    torch.manual_seed(0)
    m = M.build_model("lora", seed=0, r=4, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    base = M.build_model("head", seed=0, pretrained=False)
    # Тот же seed -> те же «исходные» веса (случайные, т.к. pretrained=False) и классификатор
    m.eval(); base.eval()
    with torch.no_grad():
        assert torch.allclose(m(x), base(x), atol=1e-5), "LoRA при B=0 должна совпадать с исходной моделью"
        # слияние: после ненулевой B эквивалентно qkv с W + delta
        for mod in m.modules():
            if isinstance(mod, LoRAQKV):
                torch.nn.init.normal_(mod.lora_B, std=0.05)   # сделать B ненулевой, чтобы поправка что-то значила
        y_lora = m(x)
        for blk in m.blocks:
            q = blk.attn.qkv
            merged = torch.nn.Linear(q.base.in_features, q.base.out_features)
            merged.weight.copy_(q.base.weight + q.delta_weight())
            merged.bias.copy_(q.base.bias)
            blk.attn.qkv = merged
        assert torch.allclose(m(x), y_lora, atol=1e-4), "слитые веса должны давать тот же выход"
    print("ok  LoRA: тождественность при B=0 и слияние весов")


def test_param_counts():
    # Проверка чисел параметров из отчёта и того, что заморожено, а что обучается.
    pc = {md: M.count_params(M.build_model(md, 0, r=8, pretrained=False)) for md in E.MODES}
    base_total = pc["head"]["total"]
    assert 5.4e6 < base_total < 5.6e6, base_total     # ~5,5 млн по заданию
    assert pc["head"]["trainable"] == 192 * 102 + 102   # веса + смещения классификатора
    assert pc["full"]["trainable"] == base_total
    assert pc["lora"]["lora"] == 13_824 * 8             # 3*r*(192+192) на блок * 12
    assert pc["lora"]["trainable"] == pc["head"]["trainable"] + pc["lora"]["lora"]
    assert pc["lora"]["base_total"] == base_total
    # заморозка: в lora у исходных весов requires_grad=False
    m = M.build_model("lora", 0, pretrained=False)
    for n, p in m.named_parameters():
        assert p.requires_grad == (("lora_" in n) or n.startswith("head")), n
    print(f"ok  число параметров: base={base_total:,}; head={pc['head']['trainable']:,}; "
          f"lora(r=8)={pc['lora']['lora']:,}")


def test_same_init_across_modes():
    # Проверка честности: при одном seed классификатор в трёх режимах стартует с одинаковых весов.
    hs = [M.build_model(md, 5, pretrained=False).head.weight for md in E.MODES]
    assert all(torch.equal(hs[0], h) for h in hs)
    print("ok  одинаковая инициализация классификатора во всех режимах")


def test_run_resume_and_outputs():
    # Самый важный тест: запуск целиком + возобновление после паузы даёт ТЕ ЖЕ результаты,
    # что и сплошной запуск; создаются все нужные файлы; повторный вызов завершённого запуска ничего не делает.
    tmp = tempfile.mkdtemp()
    try:
        cache = os.path.join(tmp, "cache")
        make_fake_cache(cache)
        common = dict(mode="lora", k=2, r=4, lr=1e-3, epochs=3, patience=5, batch_size=64,
                      pretrained=False, num_workers=0, cache_dir=cache, bench_iters=1, bench_batch=4,
                      seed=1)
        # (1) сплошной прогон
        a = T.run({**common, "out_dir": os.path.join(tmp, "a")})
        # (2) с паузой после 1 эпохи и возобновлением
        assert T.run({**common, "out_dir": os.path.join(tmp, "b"), "stop_after": 1}) is None
        b = T.run({**common, "out_dir": os.path.join(tmp, "b")})
        for k in ("best_val_acc", "best_val_loss", "test_loss", "updates", "best_epoch"):
            assert abs(a[k] - b[k]) < 1e-6, (k, a[k], b[k])
        ha = open(os.path.join(tmp, "a", "metrics.csv")).read().splitlines()
        hb = open(os.path.join(tmp, "b", "metrics.csv")).read().splitlines()
        assert len(ha) == len(hb) == 4
        for la, lb in zip(ha[1:], hb[1:]):   # сравнение train_loss/val_loss построчно (без времени)
            fa, fb = la.split(","), lb.split(",")
            assert np.allclose([float(v) for v in fa[3:8]], [float(v) for v in fb[3:8]], atol=1e-5), (la, lb)
        for f in ("config.json", "metrics.csv", "best.pt", "last.pt", "adapter.pt",
                  "summary.json", "confusion.npy", "per_class_acc.csv", "top_confusions.csv"):
            assert os.path.exists(os.path.join(tmp, "a", f)), f
        assert a["params_lora"] == 13_824 * 4 and a["updates"] == a["epochs_run"] * 4  # 204/64 -> 4 шага
        # (3) повторный вызов завершённого запуска ничего не делает
        assert T.run({**common, "out_dir": os.path.join(tmp, "a")})["run"] == a["run"]
        print(f"ok  запуск, метрики, возобновление (точное совпадение), файлы; "
              f"adapter={a['adapter_file_bytes']:,} B, full={a['full_weights_bytes']:,} B")
    finally:
        shutil.rmtree(tmp)


def test_modes_train():
    # Режимы head и full тоже запускаются, и число обучаемых параметров у них верное.
    tmp = tempfile.mkdtemp()
    try:
        cache = os.path.join(tmp, "cache")
        make_fake_cache(cache)
        for mode in ("head", "full"):
            s = T.run(dict(mode=mode, k=2, lr=1e-3, epochs=1, batch_size=64, pretrained=False,
                           num_workers=0, cache_dir=cache, bench_iters=1, bench_batch=4,
                           out_dir=os.path.join(tmp, mode)))
            exp = {"head": 192 * 102 + 102, "full": s["params_total"]}[mode]
            assert s["params_trainable"] == exp
        print("ok  режимы head и full запускаются")
    finally:
        shutil.rmtree(tmp)


def test_run_names_and_stages():
    # Схема этапов: сколько конфигураций в каждом этапе и что одинаковые запуски получают одно имя.
    assert len(E.stage_lr()) == 12 and len(E.stage_rank({"lr": {"lora": 1e-3}})) == 12
    sel = {"r": 8, "lr": {"head": 1e-2, "full": 1e-4, "lora": 1e-3}}
    ks = E.stage_k(sel)
    assert len(ks) == 27
    names = [E.run_name(c) for c in E.stage_lr() + E.stage_rank(sel) + ks]
    # запуски lora r=8 k=10 lr=1e-3 seed 0 из этапов rank и k - один и тот же запуск (переиспользуется)
    assert len(set(names)) < len(names)
    assert E.run_name(E.full_cfg(mode="head", r=2)) == E.run_name(E.full_cfg(mode="head", r=16))
    print("ok  этапы: 12 + 12 + 27 конфигураций, дубликаты переиспользуются")


if __name__ == "__main__":
    test_nested_subsets()
    test_lora_identity_and_merge()
    test_param_counts()
    test_same_init_across_modes()
    test_run_names_and_stages()
    test_modes_train()
    test_run_resume_and_outputs()
    print("\nВсе проверки пройдены")
