"""Görülmemiş olay sınaması: xBD ile eğitilen model, 6 Şubat 2023 depremlerinin görüntülerinde hiçbir uyarlama yapılmadan.

1) Bina: her OSM ayak izinde sınıf olasılıklarının ortalaması alınır, sınıf oranı düzeltilir ve en olası sınıf seçilir.
   Uzman derecesi olan binalarda "yıkık" ayrımının AUC, yakalama ve isabeti hesaplanır.
2) Yol: yol riski kuralı (12,5 m, R > %25) uzman hasarı yerine modelin yıkık dediği binalarla çalıştırılır; uzmanların
   işaretlediği kapalı yollarla karşılaştırılır.
3) Rota: yıkık binalara giden rotaların kapalı bir yoldan geçme payı (evaluate_roads.py ile aynı deney, görüntü penceresinde).
Bu veride hiçbir ayar yapılmaz. %95 aralıkları 500 m'lik hücrelerin bootstrap'iyle hesaplanır.

  python evaluate_event.py --ckpt runs_v2/seed11/m1_ce/best.pt runs_v2/seed22/m1_ce/best.pt --prior prior.json --out results/event_m1.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import cv2
import numpy as np
import shapely
import torch
from PIL import Image

from evaluate_roads import auc, avg_precision, cover_ratio, load, route_test
from odak.adapt import EventAdapter, event_tiles
from odak.checkpoint import load_model
from odak.inference import MEAN, STD, VIEWS, adjust_prior, orient, pick_device, prior_weights, to_class_probs, to_tiles, unorient
from odak.model import set_mc

Image.MAX_IMAGE_PIXELS = None
BUF, THR = 12.5, 25  # evaluate_roads.py: beş kentin tamamında seçilen kural


@torch.no_grad()
def predict(model, pre, post, T=10, tile=256, step=128, bs=16):
    """Büyük görüntüde olasılık haritası [4,H,W] uint8 (bina ve üç sınıf, 0-255): yarı örtüşen karolar, kenara doğru azalan
    ağırlık, her MC geçişinde başka bir yön. Bellekte yalnızca bir karo yüksekliğinde şerit tutulur."""
    dev, K = next(model.parameters()).device, getattr(model, "num_classes", 3)
    H, W = pre.shape[:2]
    pos = lambda n: list(range(0, n - tile + 1, step)) + ([n - tile] if (n - tile) % step else [])
    v = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    win = torch.from_numpy(np.outer(v, v) / v.max() ** 2).to(dev)
    mean, std = (torch.tensor(np.asarray(q, np.float32), device=dev).view(1, 3, 1, 1) for q in (MEAN, STD))
    norm = lambda a: (torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float() / 255 - mean) / std
    out, acc = np.zeros((K + 1, H, W), np.uint8), torch.zeros(K + 2, tile, W)
    model.eval()
    set_mc(model, T > 1)
    ys = pos(H)
    for r, y in enumerate(ys):
        xs = [x for x in pos(W) if min(pre[y:y + tile, x:x + tile].max(), post[y:y + tile, x:x + tile].max()) > 8]
        for i in range(0, len(xs), bs):
            a, b = (norm(np.stack([im[y:y + tile, x:x + tile] for x in xs[i:i + bs]])) for im in (pre, post))
            B = C = 0
            for t in range(T):
                k, f = VIEWS[t % len(VIEWS)]
                s, d = model(orient(a, k, f), orient(b, k, f))
                B = B + unorient(torch.sigmoid(s[:, :1].float()), k, f) / T
                C = C + unorient(to_class_probs(d.float(), K), k, f) / T
            o = (torch.cat([B, C, torch.ones_like(B)], 1) * win).cpu()
            for q, x in zip(o, xs[i:i + bs]):
                acc[:, :, x:x + tile] += q
        n = (ys[r + 1] if r + 1 < len(ys) else H) - y
        out[:, y:y + n] = (acc[:-1, :n] / acc[-1:, :n].clamp_min(1e-6) * 255).round().clamp(0, 255).byte().numpy()
        acc = torch.cat([acc[:, n:], torch.zeros(K + 2, n, W)], 1) if n < tile else acc * 0
    set_mc(model, False)
    return out


def building_probs(P, polys, box, gsd):
    """Her ayak izinde sınıf olasılıklarının ortalaması [n, K]."""
    Z = np.zeros((len(polys), len(P) - 1))
    for i, xy in enumerate(polys):
        p = np.stack([(xy[:, 0] - box[0]) / gsd, (box[3] - xy[:, 1]) / gsd], 1)
        lo, hi = np.floor(p.min(0)).astype(int), np.ceil(p.max(0)).astype(int) + 1
        m = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        cv2.fillPoly(m, [np.round(p - lo).astype(np.int32)], 1)
        Z[i] = P[1:, lo[1]:hi[1], lo[0]:hi[0]][:, m > 0].mean(1) / 255
    return Z


def ci(f, cell, n=2000, seed=0):
    """f(indeks) ölçütünün hücre bootstrap'i ile %95 aralığı."""
    u, inv = np.unique(cell, axis=0, return_inverse=True)
    idx = [np.flatnonzero(inv.ravel() == i) for i in range(len(u))]
    r = np.random.default_rng(seed)
    v = [f(np.concatenate([idx[k] for k in r.integers(0, len(u), len(u))])) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5]).round(3).tolist()


def measure(e, roads, Z, w):
    """Z [n,3]: ayak izi başına ham sınıf olasılıkları."""
    q = adjust_prior(Z.T, w).T
    dec, grade = q.argmax(1) + 1, np.array([b["grade"] for b in e["buildings"]])
    xy = [np.asarray(b["xy"]) for b in e["buildings"]]
    g = grade > 0
    y, s, d = grade[g] == 3, q[g, 2], dec[g] == 3
    cell = np.floor(np.array([p.mean(0) for p in xy])[g] / 500)
    pr = lambda i: (2 * (y[i] & d[i]).sum() / max(y[i].sum() + d[i].sum(), 1))
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (grade[g] - 1, dec[g] - 1), 1)
    B = {"n": int(g.sum()), "grades": np.bincount(grade[g], minlength=4)[1:].tolist(), "confusion": cm.tolist(),
         "auc": round(auc(y, s), 3), "auc_ci": ci(lambda i: auc(y[i], s[i]), cell),
         "auc_any": round(auc(grade[g] >= 2, 1 - q[g, 0]), 3),
         "recall": round(100 * (y & d).sum() / y.sum(), 1), "precision": round(100 * (y & d).sum() / max(d.sum(), 1), 1),
         "f1": round(100 * pr(np.arange(len(y))), 1), "f1_ci": [round(100 * v, 1) for v in ci(pr, cell)],
         "n_destroyed_all": int((dec == 3).sum()), "n_all": len(dec),
         # Etiket gerektirmeyen öz denetim: bütün ayak izlerinde ortalama güven ve tahmin edilen sınıf payları (event_selfcheck.py)
         "confidence": round(100 * float(q.max(1).mean()), 1), "shares": (100 * q.mean(0)).round(1).tolist(),
         "confidence_graded": round(100 * float(q[g].max(1).mean()), 1), "accuracy_graded": round(100 * cm.trace() / cm.sum(), 1)}
    x0, y0, x1, y1 = e["box"]
    keep = np.array([shapely.box(x0 + 30, y0 + 30, x1 - 30, y1 - 30).contains(l) for l in roads["lines"]])
    sub = {**roads, "segments": [t for t, k in zip(roads["segments"], keep) if k], "lines": [t for t, k in zip(roads["lines"], keep) if k],
           **{k: roads[k][keep] for k in ("w", "y", "len")}}
    in_box = np.array([shapely.box(x0, y0, x1, y1).contains(p.centroid) for p in roads["polys"]])
    sub["polys"], sub["cls"] = [p for p, k in zip(roads["polys"], in_box) if k], roads["cls"][in_box]
    poly = [shapely.Polygon(p).buffer(0) for p in xy]
    R = {"expert": cover_ratio(sub["lines"], sub["w"], sub["polys"], sub["cls"], 0, BUF),
         "model": cover_ratio(sub["lines"], sub["w"], poly, np.where(dec == 3, 3, 1), 0, BUF)}
    yy, L = sub["y"], sub["len"]
    out = {"n_segments": int(len(yy)), "km": round(L.sum() / 1000, 1), "n_blocked": int(yy.sum())}
    for k, r in R.items():
        f = r > THR
        out[k] = {"auc": round(auc(yy, r), 3), "ap": round(avg_precision(yy, r), 3), "hit": int((yy & f).sum()),
                  "recall": round(100 * (yy & f).sum() / yy.sum(), 1), "precision": round(100 * (yy & f).sum() / max(f.sum(), 1), 1),
                  "length_pct": round(100 * L[f].sum() / L.sum(), 2), "n_flagged": int(f.sum())}
    out["routes"] = route_test(sub, {"shortest": None, "expert": R["expert"] > THR, "model": R["model"] > THR})
    return {"buildings": B, "roads": out}, (y, s, d, cell)


def pooled(raw, n=2000, seed=0):
    """Tohumlar ve 500 m'lik hücreler birlikte örneklenir: tohum ortalamalarının %95 aralığı."""
    y, cell = raw[0][0], raw[0][3]
    u, inv = np.unique(cell, axis=0, return_inverse=True)
    idx, r = [np.flatnonzero(inv.ravel() == i) for i in range(len(u))], np.random.default_rng(seed)
    F = {"auc": lambda y, s, d: 100 * auc(y, s), "recall": lambda y, s, d: 100 * (y & d).sum() / max(y.sum(), 1),
         "precision": lambda y, s, d: 100 * (y & d).sum() / max(d.sum(), 1),
         "f1": lambda y, s, d: 200 * (y & d).sum() / max(y.sum() + d.sum(), 1)}
    B = {k: [] for k in F}
    for _ in range(n):
        i, q = np.concatenate([idx[k] for k in r.integers(0, len(u), len(u))]), r.integers(0, len(raw), len(raw))
        for k, f in F.items():
            B[k].append(np.mean([f(y[i], raw[j][1][i], raw[j][2][i]) for j in q]))
    return {k: {"mean": float(np.mean([f(y, s, d) for _, s, d, _ in raw])), "ci95": np.nanpercentile(B[k], [2.5, 97.5]).tolist()}
            for k, f in F.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="Aynı modelin tohumları")
    ap.add_argument("--probs", nargs="*", default=[], help="<AOI>=<npz>: hazır olasılık haritası (P [4,H,W] uint8); tek tohum")
    ap.add_argument("--event", default="data/event")
    ap.add_argument("--raw", default="data/event_raw")
    ap.add_argument("--roads", default="data/roads")
    ap.add_argument("--prior", required=True, help="class_prior.py çıktısı")
    ap.add_argument("--aoi", nargs="*", default=["AOI04", "AOI05"])
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--adapt", type=float, default=0.0, help="Kente etiketsiz uyarlama (odak/adapt.py); 0: kapalı")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-probs", default=None, help="Olasılık haritalarının yazılacağı klasör (şekil için)")
    ap.add_argument("--footprints", default=None, help="Ayak izi olasılıklarının klasörü: varsa okunur (ağ yeniden çalışmaz), yoksa yazılır")
    a = ap.parse_args()
    w, probs, res = prior_weights(a.prior), dict(p.split("=", 1) for p in a.probs), {}
    for aoi in a.aoi:
        e = json.loads(gzip.open(os.path.join(a.event, f"{aoi}.json.gz"), "rb").read())
        roads, polys = load(aoi, a.roads), [np.asarray(b["xy"]) for b in e["buildings"]]
        # İki karar kuralı: sınıf oranı düzeltmesiyle (ana sonuç) ve düzeltmesiz ("ham")
        K = {"adj": (w, [], []), "ham": (np.ones(3), [], [])}
        for i, ck in enumerate(a.ckpt or [None]):
            fz = os.path.join(a.footprints, f"{aoi}_{i}.npz") if a.footprints else None
            hazir = np.load(fz) if fz and os.path.exists(fz) else None
            if hazir is not None:
                assert str(hazir["ckpt"]) == str(ck) and int(hazir["T"]) == a.T, fz
            elif ck:
                model, meta = load_model(ck, a.device or pick_device(), merge=True)
                assert meta["trained"], ck
                pre, post = (np.asarray(Image.open(os.path.join(a.raw, f"{aoi}_{k}.jpg")).convert("RGB")) for k in ("pre", "post"))
                if a.adapt:
                    pos = [(y, x) for y in range(0, pre.shape[0] - 255, 256) for x in range(0, pre.shape[1] - 255, 256)]
                    kes = lambda i: [to_tiles(im[pos[i][0]:pos[i][0] + 256, pos[i][1]:pos[i][1] + 256]) for im in (pre, post)]
                    EventAdapter(model, a.adapt).fit(event_tiles(kes, np.arange(len(pos))))
                torch.manual_seed(0)
                t0 = time.time()
                P = predict(model, pre, post, a.T)
                print(f"{e['name']} · {ck}: {time.time() - t0:.0f} sn", flush=True)
                if a.save_probs:
                    os.makedirs(a.save_probs, exist_ok=True)
                    np.savez_compressed(os.path.join(a.save_probs, f"{aoi}_{len(K['adj'][1])}.npz"), P=P)
            else:
                P = np.load(probs[aoi])["P"]
            if hazir is not None:
                Z = hazir["Z"].astype(np.float64)
            else:
                Z = building_probs(P, polys, e["box"], e["gsd"])
                del P
                if fz:
                    os.makedirs(a.footprints, exist_ok=True)
                    np.savez_compressed(fz, Z=Z.astype(np.float32), ckpt=str(ck), T=a.T)
            for ad, (kw, runs, raw) in K.items():
                r, q = measure(e, roads, Z, kw)
                runs.append(r)
                raw.append(q)
                b, m, x = r["buildings"], r["roads"]["model"], r["roads"]["expert"]
                q = r["roads"]["routes"]
                print(f"{e['name']} ({'düzeltmeli' if ad == 'adj' else 'düzeltmesiz'}): {b['n']} dereceli bina {b['grades']} · yıkık AUC {b['auc']} "
                      f"{b['auc_ci']} · yakalama %{b['recall']} isabet %{b['precision']} F1 %{b['f1']} {b['f1_ci']}\n  yol: kapalı "
                      f"{r['roads']['n_blocked']} · model AUC {m['auc']} bulunan {m['hit']} isabet %{m['precision']} uzunluk %{m['length_pct']} · "
                      f"uzman AUC {x['auc']} bulunan {x['hit']} isabet %{x['precision']} uzunluk %{x['length_pct']}\n  kapalı yoldan geçen rota: "
                      f"en kısa %{q['shortest']['blocked_pct']} · model %{q['model']['blocked_pct']} (uzama %{q['model']['detour_pct']}) · "
                      f"uzman %{q['expert']['blocked_pct']}", flush=True)
        o = {ad: {"buildings": pooled(raw), "runs": runs} for ad, (_, runs, raw) in K.items()}
        res[aoi] = {"name": e["name"], **o["adj"], "ham": o["ham"]}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"ckpt": a.ckpt, "T": a.T, "adapt": a.adapt, "w": w.tolist(), "cities": res}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
