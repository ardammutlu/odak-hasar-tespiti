"""Kurulumun ve yayımlanan dosyaların denetimi. Eğitim, indirme ve GPU gerektirmez; dizüstü bilgisayarda yaklaşık bir dakika sürer.
Self-test of the installation and the released files: no training, no download, no GPU; about one minute on a laptop.

Kullanım / usage:  python self_test.py
Çıkış kodu, bütün denetimler geçerse 0'dır. / The exit code is 0 if every check passes.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

KOK = os.path.dirname(os.path.abspath(__file__))
os.chdir(KOK)
from evaluate_roads import CITIES, OLD, cover_ratio, load  # noqa: E402
from odak.checkpoint import load_model  # noqa: E402
from odak.field import apply, fit  # noqa: E402
from odak.inference import adjust_prior, predict_image, preprocess, prior_weights  # noqa: E402
from odak.metrics import confusion4, scores_from_confusion, xview2_counts, xview2_scores  # noqa: E402
from odak.model import count_gmacs, count_params, set_mc  # noqa: E402

SONUC = []


def denet(ad: str, tamam: bool, ayrinti: str = "") -> None:
    SONUC.append(bool(tamam))
    print(f"{'OK  ' if tamam else 'HATA'}  {ad}{': ' + ayrinti if ayrinti else ''}", flush=True)


def oku(ad: str, t: str) -> np.ndarray:
    return np.asarray(Image.open(f"data/examples/{ad}_{t}_disaster.png").convert("RGB"))


def model():
    """Yayımlanan ağırlıklar: makaledeki parametre ve işlem sayısı."""
    net, meta = load_model("checkpoints/student_v2.pt", merge=True)
    p, g = count_params(net) / 1e6, count_gmacs(net)
    denet("ağırlıklar / weights", meta["trained"] and abs(p - 0.682) < 0.002 and abs(g - 0.429) < 0.002, f"{p:.3f} M, {g:.3f} GMAC")
    return net


def sahneler(net) -> None:
    """xBD'nin test bölümünden üç örnek sahne: F1, kayıtlı değerden (üç çalıştırmanın ortalaması) en çok 3 puan ayrılabilir."""
    from prepare_xbd import rasterize
    w = prior_weights("checkpoints/prior.json")
    torch.manual_seed(0)
    np.random.seed(0)
    for ad, bek in json.load(open("results/self_test.json")).items():
        gt = rasterize(f"data/examples/{ad}_post_disaster.json")[1]
        r = predict_image(net, oku(ad, "pre"), oku(ad, "post"), T=10, stride=256, batched=True, views=True, prior=w)
        f = scores_from_confusion(confusion4(gt, r["label"]))
        denet(f"sahne / scene {ad}", abs(f["f1_weighted"] - bek) <= 3, f"ağırlıklı F1 / weighted F1 {f['f1_weighted']:.1f} (kayıtlı / stored {bek:.1f})")


def duzeltmeler() -> None:
    """Sınıf oranı düzeltmesi (Eşitlik 5) ve saha bildirimleriyle ayar (Eşitlik 6)."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), 5000).T
    q = adjust_prior(p, [1, 0.3, 0.2])
    el = p[:, 0] * [1, 0.3, 0.2] / (p[:, 0] * [1, 0.3, 0.2]).sum()
    denet("sınıf oranı düzeltmesi / class-prior correction", np.allclose(q[:, 0], el) and np.allclose(q.sum(0), 1) and np.allclose(adjust_prior(p, [1, 1, 1]), p))
    L = np.log(p.T)
    bos = apply(p, fit(L[:0], np.zeros(0, int)))
    denet("bildirim yoksa harita aynı kalır / no reports, same map", np.allclose(bos, p, atol=1e-5))
    y = np.where(rng.random(5000) < 0.7, 2, p.argmax(0))  # olayda yıkık payı ağın sandığından çok daha yüksek
    yeni = apply(p, fit(L[:50], y[:50]))
    once, sonra = (p.argmax(0) == y).mean(), (yeni.argmax(0) == y).mean()
    denet("50 bildirim haritayı düzeltir / 50 reports repair the map", sonra > once + 0.1, f"doğruluk / accuracy {100 * once:.0f}% -> {100 * sonra:.0f}%")


def puanlayici() -> None:
    """Resmî xView2 puanı: elle hesaplanan küçük örnek (100 bina pikseli, her derece 25; 'yıkık'ların 5'i bina olarak kaçırılmış)."""
    hedef = np.repeat([0, 1, 2, 3, 4], [100, 25, 25, 25, 25])
    n = xview2_counts(hedef, hedef, hedef)
    denet("kusursuz harita / perfect map", abs(xview2_scores(n)["score"] - 100) < 1e-3)
    tahmin = hedef.copy()
    tahmin[-5:] = 0
    s = xview2_scores(xview2_counts(tahmin, hedef, hedef))
    bina, yikik = 2 * 95 / (2 * 95 + 5), 2 * 20 / (2 * 20 + 5)
    denet("kaçırılan bina / missed building", abs(s["score"] - 100 * (0.3 * bina + 0.7 * 4 / (3 + 1 / yikik))) < 1e-2, f"{s['score']:.2f}")
    derece = np.where(hedef > 0, hedef, 1)
    t = xview2_scores(xview2_counts(tahmin, hedef, hedef, derece))
    denet("aynı harita, MambaBDA sayımı / same map, MambaBDA's count", abs(t["damage"] - 100) < 1e-3 and abs(t["loc"] - 100 * bina) < 1e-3, f"{t['score']:.2f}")


def yol_kurali() -> None:
    """Makalenin yol tablosu: 163 gerçek kapanmanın ilk ayarla 28'i, öbür dört kentte seçilen ayarla 119'u bulunur."""
    kayit = json.load(open("results/road_validation.json"))
    yeni = eski = n = 0
    for c in CITIES:
        d, k = load(c, "data/roads"), kayit["cities"][c]
        s = k["chosen"]
        kapali = np.flatnonzero(d["y"])  # yakalama için yalnızca kapalı parçalar yeter
        L, W = [d["lines"][i] for i in kapali], d["w"][kapali]
        yeni += int((cover_ratio(L, W, d["polys"], d["cls"], s["buf_damaged"], s["buf_destroyed"]) > s["thr"]).sum())
        eski += int((cover_ratio(L, W, d["polys"], d["cls"], *OLD) > 50).sum())
        n += len(kapali)
    denet("yol kuralı / road rule", (n, eski, yeni) == (163, 28, 119), f"{n} kapanma / closures, ilk ayar / initial {eski}, ayarlı / calibrated {yeni}")


def telefon(net) -> None:
    """Telefon sayfasındaki ONNX ağı ile PyTorch ağı: binalı bir karoda 30'ar dropout geçişinin ortalaması aynı olmalıdır."""
    import onnxruntime as ort
    s = ort.InferenceSession("mobile/student.onnx", providers=["CPUExecutionProvider"])
    x, y = (preprocess(oku("santa-rosa-wildfire_00000089", t)[256:512, 256:512]) for t in ("pre", "post"))
    o = [s.run(None, {"pre": x.numpy(), "post": y.numpy()}) for _ in range(30)]
    set_mc(net, True)
    p = [net(x, y) for _ in range(30)]
    set_mc(net, False)
    a = np.concatenate([np.mean([v[0].reshape(1, -1) for v in o], 0), np.mean([v[1].reshape(3, -1) for v in o], 0)])
    b = np.concatenate([np.mean([v[0].sigmoid().numpy().reshape(1, -1) for v in p], 0), np.mean([v[1].softmax(1).numpy().reshape(3, -1) for v in p], 0)])
    fark = np.abs(a - b).mean()
    denet("telefon ağı / phone network (ONNX)", a[0].max() > 0.9 and fark < 0.01, f"ortalama fark / mean difference {fark:.4f}, en yüksek bina olasılığı / highest building probability {a[0].max():.2f}")


if __name__ == "__main__":
    t0 = time.time()
    torch.set_grad_enabled(False)
    net = model()
    sahneler(net)
    duzeltmeler()
    puanlayici()
    yol_kurali()
    telefon(net)
    print(f"\n{sum(SONUC)}/{len(SONUC)} denetim geçti / checks passed, {time.time() - t0:.0f} s")
    sys.exit(0 if all(SONUC) else 1)
