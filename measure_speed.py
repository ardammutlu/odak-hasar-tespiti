"""Tek 256x256 karoda gecikme (medyan ms) ve saniyedeki karo sayısı: tek geçiş, ardışık MC ve tek yığında MC.

  python measure_speed.py --ckpt teacher=runs/seed11/teacher_bayes/best.pt s1_baseline=... m1_ce=... --out results/speed.json
"""
import argparse
import json
import os
import platform

import torch

from odak.checkpoint import load_model
from odak.inference import benchmark
from odak.model import count_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="ad=yol")
    ap.add_argument("--devices", nargs="+", default=["mps", "cpu"])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": platform.platform(), "torch": torch.__version__, "models": {}}
    for item in a.ckpt:
        name, path = item.split("=", 1)
        for dev in a.devices:
            model, meta = load_model(path, dev)
            assert meta["trained"], path
            T = 100 if meta["arch"] == "teacher" else 10
            if T == 100 and dev == "cpu":
                continue  # öğretmen yalnızca GPU'da ölçülür
            n = max(a.runs // 3, 5) if T == 100 else a.runs
            r = {"T": T, "params": count_params(model), "one": benchmark(model, 1, a.runs)["ms_median"],
                 "seq": benchmark(model, T, n)["ms_median"], "batch": benchmark(model, T, n, batched=True)["ms_median"]}
            r["fps"] = 1000 / min(r["batch"], r["seq"])
            out["models"].setdefault(name, {})[dev] = r
            print(name, dev, {k: round(v, 2) for k, v in r.items()}, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
