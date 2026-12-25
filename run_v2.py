"""İkinci tur: önceden eğitilmiş hafif öğrenci. Bir tohumun bütün deneylerini sırayla çalıştırır; oturum kapanırsa aynı
komut kaldığı yerden devam eder (run_seed.py ile aynı düzen, sonuçlar ayrı klasörlerde: runs_v2, results_v2).

Bütün ağlar xBD'nin dört özgün hasar derecesiyle eğitilir. Tek çıkarımdan iki sonuç alınır (evaluate_full.py): üç sınıf
(<model>.npz; az ve ağır hasarın olasılıkları toplanır) ve resmî dört sınıflı xView2 ölçütü (<model>_4.npz). Resmî ölçütün
karar ağırlıkları her model için doğrulama bölümünde seçilir (decision_weights.py -> <model klasörü>/decision.json).

  m1_ce        MobileNetV2 öğrenci (ImageNet), çapraz entropi          <- önerilen model
  m0_scratch   aynı ağ, rastgele başlatılmış                           (ön eğitimin etkisi)
  t2_convnext  ConvNeXt-Tiny Siyam ağ                                  (güçlü öğretmen)
  m2_kd        m1 + güçlü öğretmenden toplamsal KD (hasar ve bina)
  m4_coral     m1 + CORAL
  m3_kd_coral  m1 + KD + CORAL
  b1_fcsiam    FC-Siam-conc (Daudt vd., 2018)                         (yayımlanmış küçük ağlar; aynı eğitim ayarı,
  b2_tinycd    TinyCD (Codegoni vd., 2023)                             aynı çıkarım kuralı, yalnızca son katman uyarlandı)
  f1_fast      birinci turun Fast-SCNN öğrencisi, bu turun ayarıyla    (eğitim ayarının payı: mimari farkından ayrılır)
  f2_teacher   BayeSiamMTL yeniden kurulumu, bu turun ayarıyla          (aynı soru, Bayesyen öğretmen için; üç aşama)

--tune: eğitim ayarını bir kez, yalnızca doğrulama bölümünde seçer (güçlü veri artırma; iki kat uzun eğitim) ve
recipe.json'a yazar; sonraki bütün eğitimler onu kullanır. --retest: birinci turun modellerini (run_seed.py) aynı çıkarım
kuralıyla (--views --prior) yeniden sınar. --ensemble: eğitilmiş m1_ce ağlarını birlikte sınar; aynı 10 geçiş ağlara
bölünür (results_v2/topluluk). --unseen: eğitilmiş modelleri, uyarlamadan, xBD'de bulunmayan afetlerde sınar
(prepare_ebd.py çıktısı; results_v2_unseen, tablo: unseen_stats.py).

  python run_v2.py --seed 11 --store /content/drive/MyDrive/ODAK --tune
  python run_v2.py --seed 11 --store /content/drive/MyDrive/ODAK
  python run_v2.py --seed 11 --store /content/drive/MyDrive/ODAK --retest
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from odak.data import build_cache
from odak.metrics import scores_from_confusion

PRESETS = {"full": {"epochs": 30, "steps": 500, "batch": 16, "val": 10 ** 6, "T": 10, "Tsoft": 8, "Tteach": 100, "n": 8000},
           "smoke": {"epochs": 1, "steps": 2, "batch": 2, "val": 2, "T": 2, "Tsoft": 2, "Tteach": 2, "n": 40}}
COMMON = ["--opt", "adamw", "--sched", "cos", "--ema", 0.999, "--clip", 10]
STUDENT = [*COMMON, "--model", "mobilenet_v2", "--lr", 2e-3, "--enc-lr", 0.25]
KD = ["--kd-form", "ek", "--T", 1, "--kd-weight", 1, "--kd-bld", 1]
# ad: (başlık, train.py seçenekleri, KD kullanır mı)
RUNS = {"m1_ce": ("CE", [*STUDENT, "--head", "ce"], False),
        "t2_convnext": ("güçlü öğretmen", [*COMMON, "--model", "convnext_tiny", "--lr", 1e-3, "--enc-lr", 0.1, "--head", "ce"], False),
        "m2_kd": ("KD", [*STUDENT, "--head", "ce", *KD], True),
        "m4_coral": ("CORAL", [*STUDENT, "--head", "coral"], False),
        "m3_kd_coral": ("KD + CORAL", [*STUDENT, "--head", "coral", *KD], True),
        "m0_scratch": ("ön eğitimsiz", [*COMMON, "--model", "mobilenet_v2", "--scratch", "--lr", 2e-3, "--head", "ce"], False),
        "b1_fcsiam": ("FC-Siam-conc", [*COMMON, "--model", "fc_siam_conc", "--dropout", 0.2, "--lr", 2e-3, "--head", "ce"], False),
        "b2_tinycd": ("TinyCD", [*COMMON, "--model", "tinycd", "--lr", 2e-3, "--enc-lr", 0.25, "--head", "ce"], False),
        "f1_fast": ("Fast-SCNN, bu turun ayarı", [*COMMON, "--model", "fast", "--lr", 2e-3, "--head", "ce"], False)}
BAYES_LR = (1e-4, 1e-3)  # f2_teacher: 3. aşamanın öğrenme oranı bunlardan, doğrulama bölümünde seçilir
OLD = ["s1_baseline", "s2_kd_ce", "s4_coral", "s3_kd_coral", "teacher"]
GAIN = 0.3  # --tune: bir seçenek, doğrulama puanını en az bu kadar artırırsa benimsenir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--store", required=True, help="Kalıcı klasör (Drive)")
    ap.add_argument("--work", default="work", help="Hızlı yerel klasör")
    ap.add_argument("--prep", default="data/xbd_prep", help="prepare_xbd.py --classes 3 çıktısı (yalnızca --retest için)")
    ap.add_argument("--prep4", default="data/xbd_prep4", help="prepare_xbd.py --classes 4 çıktısı")
    ap.add_argument("--targets", default=None, help="Resmî test hedef maskeleri (<xbd>/test/targets)")
    ap.add_argument("--preset", choices=PRESETS, default="full")
    ap.add_argument("--only", nargs="*", default=None, help="Yalnızca bu modeller, verilen sırayla (ör. m1_ce); boşsa yalnızca hazırlık")
    ap.add_argument("--retest", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-only", choices=["temel", "guclu"], default=None, help="Tek bir ayarı eğitip doğrulamada ölç; seçimi sonraki --tune yapar")
    ap.add_argument("--ensemble", type=int, nargs="*", default=None, metavar="TOHUM", help="Bu tohumların m1_ce ağlarını birlikte sına")
    ap.add_argument("--unseen", default=None, metavar="EBD", help="prepare_ebd.py çıktısı; --ensemble ile birlikte de verilebilir")
    ap.add_argument("--unseen-out", default="results_v2_unseen", help="--unseen sonuçlarının depodaki klasörü")
    ap.add_argument("--per-event", type=int, default=300, help="--unseen: afet başına rastgele seçilen çift sayısı (0: hepsi)")
    ap.add_argument("--scratch", action="store_true", help="ImageNet ağırlığı indirme (yalnızca kod denemesi için)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    c, name = PRESETS[a.preset], f"seed{a.seed}"
    W, S, R = (os.path.join(a.work, "v2", name), os.path.join(a.store, "runs_v2", name), os.path.join(a.store, "results_v2", name))
    soft = os.path.join(W, "soft")
    prep4, cache4, prior = a.prep4, os.path.join(a.work, "cache4"), os.path.join(a.store, "prior.json")
    amp = ["--amp"] if torch.cuda.is_available() else []
    t_all = time.time()

    def sh(title, *cmd):
        print(f"\n=== [{time.strftime('%H:%M')}] tohum {a.seed} · {title}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, *map(str, cmd)], check=True)
        print(f"=== {title}: {(time.time() - t) / 60:.1f} dk", flush=True)

    if not os.path.exists(prior):  # bütün modeller ve tohumlar için tek sabit düzeltme; yalnızca eğitim bölümünden
        build_cache(prep4, cache4, ("train",))
        sh("sınıf oranları", "class_prior.py", "--prep", prep4, "--cache", cache4, "--out", prior, "--n", c["n"])
    if a.only == []:
        build_cache(prep4, cache4)
        return

    def test(tag, model, T, k=4, split="test", folder=R, prep=None, targets=a.targets, dec=None):
        out = os.path.join(folder, tag + ".npz")
        if os.path.exists(out + ".DONE"):
            print(f"✓ {split} {tag} (hazır)", flush=True)
            return out
        x2, files = [], model if isinstance(model, list) else [model]
        if k == 4 and split == "test" and targets:
            dec = dec or os.path.join(os.path.dirname(model) if files == [model] else folder, "decision.json")
            if not os.path.exists(dec):
                sh(f"karar ağırlıkları: {tag}", "decision_weights.py", "--model", *files, "--prep", prep4, "--out", dec, "--T", T, "--seed", a.seed, *amp)
            x2 = ["--targets", targets, "--decision", dec]
        sh(f"{'tam test' if split == 'test' else 'doğrulama'}: {tag}", "evaluate_full.py", "--model", *files, "--out", out,
           "--prep", prep or (prep4 if k == 4 else a.prep), "--split", split, "--T", T, "--views", "--prior", prior, "--seed", a.seed,
           *x2, *amp, *(["--save-every", 3000, "--per-event", a.per_event] if a.unseen else []))
        open(out + ".DONE", "w").write("ok")
        return out

    def fit(title, w, s, flags, epochs, soft_dir=None, script="train.py"):
        build_cache(prep4, cache4)
        sh(title, script, "--classes", 4, "--prep", prep4, "--cache", cache4, "--seed", a.seed, "--out", w, "--mirror", s, "--resume",
           "--epochs", epochs, "--steps-per-epoch", c["steps"], "--batch", c["batch"], "--max-val-batches", c["val"],
           "--workers", a.workers, *flags, *(["--soft", soft_dir] if soft_dir else []),
           *(["--scratch"] if a.scratch and script == "train.py" and "--scratch" not in flags else []), *amp)

    rec_path = os.path.join(a.store, "recipe.json")
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {"flags": [], "epochs": c["epochs"]}
    if a.tune or a.tune_only:
        if os.path.exists(rec_path):
            print(f"✓ eğitim ayarı seçilmiş: {rec}", flush=True)
            return

        def dene(ad, flags, epochs):
            w, s = os.path.join(a.work, "v2", "tune", ad), os.path.join(a.store, "runs_v2", "tune", ad)
            if not os.path.exists(os.path.join(s, "DONE")):
                fit(f"ayar denemesi: {ad}", w, s, [*RUNS["m1_ce"][1], *flags], epochs)
            z = np.load(test(ad, os.path.join(s, "best.pt"), c["T"], split="val", folder=os.path.join(a.store, "results_v2_tune")))
            return scores_from_confusion(z["cm_adj"].sum(0))

        if a.tune_only:
            dene(a.tune_only, ["--aug", "guclu"] if a.tune_only == "guclu" else [], c["epochs"])
            return
        best, olcum = {"ad": "temel", "flags": [], "epochs": c["epochs"], "puan": -1.0}, {}
        for ad in ("temel", "guclu", "uzun"):  # adım adım: her seçenek o ana kadarki en iyi ayarın üstüne eklenir
            flags = best["flags"] + (["--aug", "guclu"] if ad == "guclu" else [])
            epochs = best["epochs"] * (2 if ad == "uzun" else 1)
            r = dene(ad, flags, epochs)
            puan = (r["f1_weighted"] + r["f1_macro"]) / 2
            olcum[ad] = {**{f: r[f] for f in ("f1_weighted", "f1_macro", "f1_loc")}, "puan": puan, "flags": flags, "epochs": epochs,
                         "kazanc": puan - best["puan"] if ad != "temel" else 0.0, "benimsendi": puan > best["puan"] + (GAIN if best["puan"] >= 0 else 0)}
            print(f"    {ad}: ağırlıklı F1 {r['f1_weighted']:.2f} · makro F1 {r['f1_macro']:.2f} · bina {r['f1_loc']:.2f} · puan {puan:.2f}", flush=True)
            if olcum[ad]["benimsendi"]:
                best = {"ad": ad, "flags": flags, "epochs": epochs, "puan": puan}
        d = os.path.join(S, "m1_ce")  # kazanan, bu tohumun m1_ce modelidir; yeniden eğitilmez
        shutil.copytree(os.path.join(a.store, "runs_v2", "tune", best["ad"]), d, dirs_exist_ok=True)
        json.dump({**best, "olcum": olcum, "seed": a.seed}, open(rec_path, "w"), ensure_ascii=False, indent=1)
        print(f"\nSeçilen eğitim ayarı: {best['ad']} · seçenekler {best['flags'] or 'yok'} · {best['epochs']} epoch · {(time.time() - t_all) / 3600:.1f} saat")
        return

    # Görülmemiş afetler: aynı çıkarım kuralı, xBD'de seçilmiş aynı düzeltme ve karar ağırlıkları; yeni veride hiçbir ayar yapılmaz
    U = os.path.join(a.store, a.unseen_out)
    yeni = {k: {"prep": os.path.join(a.unseen, f"prep{k}"), "targets": os.path.join(a.unseen, "targets")} for k in (3, 4)} if a.unseen else {}
    if a.ensemble:
        ag, ort = [os.path.join(a.store, "runs_v2", f"seed{s}", "m1_ce", "best.pt") for s in a.ensemble], os.path.join(a.store, "results_v2", "topluluk")
        if a.unseen:
            test("m1_ens", ag, c["T"], folder=os.path.join(U, "topluluk"), dec=os.path.join(ort, "decision.json"), **yeni[4])
        else:
            test("m1_ens", ag, c["T"], folder=ort)
        return
    if a.unseen:
        for tag in a.only or ["m1_ce", "s1_baseline", "t2_convnext", "b1_fcsiam", "b2_tinycd"]:
            k = 3 if tag in OLD else 4
            d = os.path.join(a.store, "runs", name, tag) if k == 3 else os.path.join(S, tag)
            if os.path.exists(os.path.join(d, "DONE")):
                test(tag, os.path.join(d, "best.pt"), c["T"], k=k, folder=os.path.join(U, name), **yeni[k])
            else:
                print(f"Atlandı (eğitimi bitmemiş): {d}", flush=True)
        return

    if a.retest:
        for tag in a.only or OLD:
            d = os.path.join(a.store, "runs", name, "teacher_bayes" if tag == "teacher" else tag)
            if os.path.exists(os.path.join(d, "DONE")):
                test(tag, os.path.join(d, "best.pt"), c["Tteach"] if tag == "teacher" else c["T"], k=3)
            else:
                print(f"Atlandı (birinci turda bitmemiş): {d}", flush=True)
        return

    def bayes():
        """f2_teacher: BayeSiamMTL yeniden kurulumu, önerilen öğrencinin eğitim ayarıyla (dört derece, AdamW, kosinüs, EMA; her aşama
        öğrencininki kadar uzun). 3. aşamanın öğrenme oranı bir kez, doğrulama bölümünde seçilir: <store>/recipe_teacher.json."""
        def asama(ad, *flags):
            s = os.path.join(S, ad)
            if not os.path.exists(os.path.join(s, "DONE")):
                fit(f"{ad} (Bayesyen öğretmen, bu turun ayarı)", os.path.join(W, ad), s, flags, rec["epochs"], script="train_teacher.py")
            return os.path.join(s, "best.pt")

        seg = asama("f2_seg", "--stage", "seg", "--seg-data", "xbd", *COMMON, "--lr", 2e-3)
        det = asama("f2_det", "--stage", "det", "--init", seg, *COMMON, "--lr", 2e-3)
        son = lambda ad, lr: asama(ad, "--stage", "bayes", "--finetune-unet", "--init", det, *COMMON, "--opt", "adam", "--lr", lr)
        p, d = os.path.join(a.store, "recipe_teacher.json"), os.path.join(S, "f2_teacher")
        if not os.path.exists(p):
            def dene(lr):
                ad = f"f2_bayes_{lr:g}"
                z = np.load(test(f"{ad}_s{a.seed}", son(ad, lr), c["Tteach"], split="val", folder=os.path.join(a.store, "results_v2_tune")))
                r = scores_from_confusion(z["cm_adj"].sum(0))
                return {"lr": lr, "puan": (r["f1_weighted"] + r["f1_macro"]) / 2, **{f: r[f] for f in ("f1_weighted", "f1_macro", "f1_loc")}}

            with ThreadPoolExecutor(len(BAYES_LR)) as ex:
                olcum = list(ex.map(dene, BAYES_LR))
            best = max(olcum, key=lambda r: r["puan"])
            shutil.copytree(os.path.join(S, f"f2_bayes_{best['lr']:g}"), d, dirs_exist_ok=True)
            json.dump({"lr": best["lr"], "olcum": olcum, "seed": a.seed}, open(p, "w"), ensure_ascii=False, indent=1)
            print(f"Öğretmenin 3. aşaması: öğrenme oranı {best['lr']:g} · {olcum}", flush=True)
        return son("f2_teacher", json.load(open(p))["lr"])

    for run in [*RUNS, "f2_teacher"] if a.only is None else a.only:
        if run == "f2_teacher":
            test(run, bayes(), c["Tteach"])
            continue
        title, flags, kd = RUNS[run]
        w, s = os.path.join(W, run), os.path.join(S, run)
        if os.path.exists(os.path.join(s, "DONE")):
            print(f"✓ {run} ({title}, hazır)", flush=True)
        else:
            if kd and not os.path.exists(os.path.join(soft, "DONE")):
                sh("yumuşak etiketler", "make_soft_labels.py", "--teacher", os.path.join(S, "t2_convnext", "best.pt"), "--prep", prep4,
                   "--out", soft, "--T", c["Tsoft"], "--sparse", "--bld", "--views", "--mirror", os.path.join(S, "soft"), "--seed", a.seed, *amp)
            fit(f"{run} ({title})", w, s, [*flags, *rec["flags"]], c["epochs"] if run == "t2_convnext" else rec["epochs"], soft if kd else None)
        test(run, os.path.join(S, run, "best.pt"), c["T"])
    if all(os.path.exists(os.path.join(S, r, "DONE")) for r in RUNS if RUNS[r][2]):
        shutil.rmtree(soft, ignore_errors=True)
        shutil.rmtree(os.path.join(S, "soft"), ignore_errors=True)  # Drive'daki ara dosyalar (yeniden üretilebilir)
    print(f"\nTOHUM {a.seed} · {'İKİNCİ TUR' if a.only is None else ' '.join(a.only)} BİTTİ · bu oturumda {(time.time() - t_all) / 3600:.1f} saat")


if __name__ == "__main__":
    main()
