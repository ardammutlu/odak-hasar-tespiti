"""Öğrenci modeli MC Dropout AÇIK olarak ONNX'e aktarır (telefon / onnxruntime-web için).

Normal ONNX aktarımı dropout'u kaldırır. Burada McDropout `torch.rand_like` ile yazıldığı için
grafikte RandomUniformLike düğümü kalır: her çalıştırma farklı bir MC örneği üretir.
BatchNorm ise eval modunda (sabit istatistik) kalır.

Çıktılar başlıktan (CE ya da CORAL) bağımsızdır: building [1,1,H,W] bina olasılığı, damage [1,3,H,W] sınıf olasılıkları.
--prior verilirse sınıf oranı düzeltmesinin ağırlıkları <çıktı>.json dosyasına yazılır; telefon sayfası bunu
geçişlerin ortalamasını aldıktan sonra uygular.

Kullanım:  python export_onnx.py [--ckpt checkpoints/student_v2.pt] [--prior checkpoints/prior.json] [--out mobile/student.onnx]
"""
import argparse
import json
import os

import numpy as np
import torch

from odak.checkpoint import load_model
from odak.inference import prior_weights, to_class_probs
from odak.model import count_params, set_mc


class Olasilik(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pre, post):
        b, d = self.model(pre, post)
        return torch.sigmoid(b), to_class_probs(d)


def main():
    ap = argparse.ArgumentParser()
    var = lambda p: p if os.path.exists(p) else None
    ap.add_argument("--ckpt", default=var("checkpoints/student_v2.pt") or var("checkpoints/student.pt"))
    ap.add_argument("--prior", default=var("checkpoints/prior.json"))
    ap.add_argument("--out", default="mobile/student.onnx")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    model, meta = load_model(args.ckpt, "cpu", merge=True)
    if meta.get("arch") != "student" or meta.get("classes", 3) != 3:
        raise SystemExit("Telefon sayfası 3 sınıflı bir öğrenci modeli bekler.")
    model.eval()
    set_mc(model, True)
    x = torch.randn(1, 3, args.size, args.size)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kw = dict(input_names=["pre", "post"], output_names=["building", "damage"], opset_version=17, do_constant_folding=True)
    net = Olasilik(model).eval()
    try:
        torch.onnx.export(net, (x, x), args.out, dynamo=False, **kw)
    except TypeError:  # eski torch sürümleri
        torch.onnx.export(net, (x, x), args.out, **kw)
    yan = os.path.splitext(args.out)[0] + ".json"
    w = prior_weights(args.prior).tolist() if args.prior else [1, 1, 1]
    json.dump({"w": w, "net": meta.get("net", "fast_scnn"), "head": meta.get("head"), "trained": bool(meta["trained"])}, open(yan, "w"))

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    feed = {"pre": x.numpy(), "post": x.numpy()}
    a, b = sess.run(None, feed), sess.run(None, feed)
    n = 40  # dropout rastgele olduğundan PyTorch ile yalnızca çok geçişin ortalaması karşılaştırılabilir
    with torch.no_grad():
        pt = np.mean([net(x, x)[1].numpy() for _ in range(n)], 0)
    on = np.mean([sess.run(None, feed)[1] for _ in range(n)], 0)
    diff = float(np.abs(a[1] - b[1]).max())
    print(f"Kaydedildi: {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB), parametre: {count_params(model) / 1e6:.2f} M, düzeltme: {w}")
    print(f"Eğitilmiş ağırlık: {'evet' if meta['trained'] else 'HAYIR (rastgele)'}")
    print(f"Çıktılar: building {a[0].shape}, damage {a[1].shape}, sınıf toplamı 1: {np.allclose(a[1].sum(1), 1, atol=1e-5)}")
    print(f"MC kontrolü: iki çalıştırma arasındaki fark {diff:.4g} ({'dropout aktif ✓' if diff > 0 else 'dropout AKTİF DEĞİL ✗'})")
    print(f"PyTorch ile fark ({n} geçişin ortalaması): ortalama {np.abs(pt - on).mean():.4f}, en çok {np.abs(pt - on).max():.4f}")


if __name__ == "__main__":
    main()
