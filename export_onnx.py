"""Öğrenci modeli MC Dropout AÇIK olarak ONNX'e aktarır (telefon / onnxruntime-web için).

Normal ONNX aktarımı dropout'u kaldırır. Burada McDropout `torch.rand_like` ile yazıldığı için
grafikte RandomUniformLike düğümü kalır: her çalıştırma farklı bir MC örneği üretir.
BatchNorm ise eval modunda (sabit istatistik) kalır.

Kullanım:  python export_onnx.py [--ckpt checkpoints/student.pt] [--out mobile/student.onnx]
"""
import argparse
import os

import numpy as np
import torch

from odak.model import count_params, set_mc

ap = argparse.ArgumentParser()
default_ckpt = "checkpoints/student.pt"
ap.add_argument("--ckpt", default=default_ckpt if os.path.exists(default_ckpt) else None)
ap.add_argument("--out", default="mobile/student.onnx")
ap.add_argument("--size", type=int, default=256)
args = ap.parse_args()

from odak.checkpoint import load_model  # noqa: E402

model, meta = load_model(args.ckpt, "cpu")
trained = meta["trained"]
if meta.get("arch") != "student" or meta.get("head") != "coral":
    raise SystemExit("Telefon sayfası CORAL başlıklı öğrenci modeli bekler (train.py --head coral).")
model.eval()
set_mc(model, True)
x = torch.randn(1, 3, args.size, args.size)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
kw = dict(input_names=["pre", "post"], output_names=["building", "damage"], opset_version=17,
          do_constant_folding=True)
try:
    torch.onnx.export(model, (x, x), args.out, dynamo=False, **kw)
except TypeError:  # eski torch sürümleri
    torch.onnx.export(model, (x, x), args.out, **kw)

import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
feed = {"pre": x.numpy(), "post": x.numpy()}
a = sess.run(None, feed)
b = sess.run(None, feed)
diff = float(np.abs(a[1] - b[1]).max())
print(f"Kaydedildi: {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB), parametre: {count_params(model) / 1e6:.2f} M")
print(f"Eğitilmiş ağırlık: {'evet' if trained else 'HAYIR (rastgele)'}")
print(f"Çıktılar: building {a[0].shape}, damage {a[1].shape}")
print(f"MC kontrolü — iki çalıştırma arasındaki fark: {diff:.4g} ({'dropout aktif ✓' if diff > 0 else 'dropout AKTİF DEĞİL ✗'})")
