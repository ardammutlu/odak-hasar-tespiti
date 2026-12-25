"""Tam test seti değerlendirmesi. evaluate.py'den farkı: görüntü başına istatistik saklar; böylece güven
aralığı, afet bazında sonuç ve eşleştirilmiş karşılaştırma sonradan (journal_stats.py) hesaplanabilir.
ECE/NLL örneklenmez, bütün geçerli bina piksellerinden hesaplanır.

Dört dereceyle eğitilmiş modelde tek çıkarımdan iki dosya yazılır: <out> üç sınıf (az ve ağır hasarın olasılıkları ve
etiketleri birleştirilir), <out>_4.npz dört derece (--targets verilirse resmî xView2 puanının sayımlarıyla; --decision
verilirse decision_weights.py ağırlıklarıyla alınan karar da sayılır).

--adapt 0.5: her afetten önce normalleştirme istatistikleri o afetin etiketsiz görüntülerinden yeniden ölçülür (odak/adapt.py).
Hangi görüntülerin kullanıldığı sabittir; etiket hiç okunmaz.

  python evaluate_full.py --model runs/x/best.pt --out results/journal/seed11/s1.npz --T 10
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from odak.adapt import EventAdapter, event_tiles
from odak.checkpoint import load_model
from odak.inference import adjust_prior, from_tiles, mc_mean, merge_damaged, object_decision, pick_device, prior_weights, to_tiles
from odak.metrics import confusion4, xview2_counts

BINS = 15
NU = 200  # belirsizlik kutusu (karekök ölçekte: küçük değerler ayrışsın)
UNC = ("H", "MI", "H_ham", "bina_H", "bina_MI", "tam_H")
MERGE = np.arange(256, dtype=np.uint8)  # dört derece -> üç sınıf etiketi
MERGE[[2, 3]], MERGE[4] = 2, 3


def empty(N, K, adj, x2, dec):
    """Görüntü başına saklanan istatistikler; adj: sınıf oranı düzeltmesinden sonra aynı ölçütler, x2: resmî puanın sayımları,
    dec: karar ağırlıklarıyla alınan karar (yalnızca resmî puan için). x2t: hasar, kaçırılan binalar dâhil bütün bina piksellerinde
    sayılır (MambaBDA'nın kodundaki sayım); x2n, x2tn: aynı iki sayım, bina bazında karar."""
    R = {"cm": np.zeros((N, K + 1, K + 1), np.int64),       # satır: gerçek, sütun: tahmin (piksel kararı)
         "cm_obj": np.zeros((N, K + 1, K + 1), np.int64),   # aynı olasılıklar, bina bazında karar
         "bins": np.zeros((N, BINS, 3)),            # adet, güven toplamı, doğru sayısı
         "bins_k": np.zeros((N, K, BINS, 3)),       # aynısı, her sınıfın olasılığı için
         "unc": np.zeros((N, len(UNC), 2, NU), np.int64),  # belirsizlik histogramları: doğru, yanlış
         "nll": np.zeros(N), "done": np.zeros(N, bool)}
    if adj:
        R.update(cm_adj=np.zeros((N, K + 1, K + 1), np.int64), bins_adj=np.zeros((N, BINS, 3)), bins_k_adj=np.zeros((N, K, BINS, 3)),
                 nll_adj=np.zeros(N))
    if x2:
        R.update({ad + ek: np.zeros((N, 5, 3), np.int64) for ek, v in (("", True), ("_adj", adj), ("_dec", dec)) if v
                  for ad in (("x2", "x2t", "x2n", "x2tn") if ek == "_dec" else ("x2", "x2t"))})
    return R


def calibration(p, y):
    """p [K,n] olasılık, y [n] gerçek sınıf -> güvenilirlik kutuları (adet, olasılık toplamı, gerçekleşen sayısı) ve NLL toplamı.
    İlk dizi [BINS,3] tahmin edilen sınıfın güveni içindir (ECE), ikincisi [K,BINS,3] her sınıfın olasılığı için (sınıf bazlı ECE).
    İkincisi gerekir: model bir sınıfı sürekli abartsa bile ilk ölçüt küçük çıkabilir."""
    def bins(q, hit):
        j = np.clip(np.ceil(q * BINS).astype(int) - 1, 0, BINS - 1)  # (alt, üst] aralıkları
        return np.stack([np.bincount(j, minlength=BINS), np.bincount(j, q, BINS), np.bincount(j, hit, BINS)], 1)
    return (bins(p.max(0), p.argmax(0) == y), np.stack([bins(q, y == k) for k, q in enumerate(p)]),
            -np.log(p[y, np.arange(len(y))] + 1e-12).sum())


def uncertainty(b, c, ham, eh, gt, K):
    """Belirsizlik hataları gösteriyor mu? Her ölçü için doğru ve yanlış kararların belirsizlik histogramı [len(UNC), 2, NU].
    b bina olasılığı, c düzeltilmiş ve ham düzeltmesiz sınıf olasılıkları [K,H,W], eh geçişlerin entropi ortalaması, gt gerçek (0..K, 255).
      H, MI, H_ham     gerçek bina pikselleri, hasar sınıfı hatası (entropi, karşılıklı bilgi, düzeltmesiz entropi)
      bina_H, bina_MI  bitişik ve aynı dereceli bina alanları (en az 16 piksel): olasılık ortalamasından tek karar
      tam_H            gerçek bina pikselleri, kaçırılan binalar da hata: arka plan + K sınıfın birleşik entropisi"""
    ent = lambda p: -(p * np.log(np.maximum(p, 1e-12))).sum(0)
    out, m = np.zeros((len(UNC), 2, NU), np.int64), (gt >= 1) & (gt <= K)
    if not m.any():
        return out

    def add(j, u, err, k=K):
        q = np.clip((np.sqrt(np.clip(u / np.log(k), 0, 1)) * NU).astype(int), 0, NU - 1)
        out[j] = [np.bincount(q[~err], minlength=NU), np.bincount(q[err], minlength=NU)]

    y, p, r, pb, e = gt[m].astype(np.int64) - 1, c[:, m], ham[:, m], b[m], eh[m]
    mi = np.maximum(ent(r) - e, 0)
    wrong = p.argmax(0) != y
    add(0, ent(p), wrong)
    add(1, mi, wrong)
    add(2, ent(r), r.argmax(0) != y)
    joint = np.concatenate([1 - pb[None], pb * p])
    add(5, ent(joint), wrong | (pb <= 0.5), K + 1)
    lab, n = np.zeros(gt.shape, np.int32), 0
    for k in range(1, K + 1):
        q, z = cv2.connectedComponents((gt == k).astype(np.uint8))
        lab += np.where(z > 0, z + n, 0)
        n += q - 1
    i = lab[m] - 1
    area = np.bincount(i, minlength=n)
    ok = area >= 16
    if ok.any():
        mean = lambda v: np.bincount(i, v, n)[ok] / area[ok]
        P, Y = np.stack([mean(v) for v in p]), np.round(mean(y)).astype(int)
        w = P.argmax(0) != Y
        add(3, ent(P), w)
        add(4, mean(mi), w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="Birden çok dosya verilirse geçişler ağlara sırayla dağıtılır")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--split", default="test")
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--prior", default=None, help="class_prior.py çıktısı; verilirse düzeltilmiş olasılıkların sonuçları da saklanır (*_adj)")
    ap.add_argument("--views", action="store_true", help="Her MC geçişinde farklı yön ve karo ızgarası (hesap yükü aynı)")
    ap.add_argument("--targets", default=None, help="Resmî hedef maskeleri (<xbd>/test/targets); 4 sınıflı modelde xView2 puanının sayımları da saklanır")
    ap.add_argument("--decision", default=None, help="decision_weights.py çıktısı; yalnızca resmî puan için ek karar")
    ap.add_argument("--adapt", type=float, default=0.0, help="Afete etiketsiz uyarlama: afetin kendi istatistiklerinin payı (0: kapalı)")
    ap.add_argument("--per-event", type=int, default=0, help="Afet başına en çok bu kadar görüntü (sabit tohumla rastgele); 0: hepsi")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or pick_device()
    model, meta = load_model(a.model, device)
    if not meta["trained"]:
        raise SystemExit("Ağırlık bulunamadı: " + " ".join(a.model))
    rows = sorted((r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == a.split),
                  key=lambda r: r["stem"])
    events = np.array([r["disaster"] for r in rows])
    if a.per_event:
        rng = np.random.default_rng(0)
        keep = sorted(i for u in np.unique(events) for i in rng.permutation(np.flatnonzero(events == u))[:a.per_event])
        rows, events = [rows[i] for i in keep], events[keep]
    stems = np.array([r["stem"] for r in rows])
    N, K = len(rows), meta.get("classes", 3)
    if a.targets and K != 4:
        ap.error("--targets 4 sınıflı model ister (train.py --classes 4)")
    wd = np.array(json.load(open(a.decision))["w"], np.float32) if a.decision and a.targets else None
    paths = {K: a.out} if K == 3 else {3: a.out, 4: a.out[:-4] + "_4.npz"}
    fresh = lambda: {k: empty(N, k, bool(a.prior), k == 4 and bool(a.targets), wd is not None) for k in paths}
    R = fresh()
    w = {k: prior_weights(a.prior, k) for k in paths} if a.prior else {}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if all(map(os.path.exists, paths.values())):
        try:
            old = {k: np.load(p) for k, p in paths.items()}
            if all(np.array_equal(o["stems"], stems) and int(o["T"]) == a.T and bool(o.get("views", False)) == a.views
                   and float(o.get("adapt", 0)) == a.adapt for o in old.values()):
                R = {k: {f: old[k][f].copy() for f in R[k]} for k in R}
                for z in R.values():  # iki dosyanın kaydı arasında kesilmiş olabilir
                    z["done"] = np.logical_and.reduce([q["done"] for q in R.values()])
                print(f"Devam: {int(R[3]['done'].sum())}/{N} hazır")
        except Exception:
            print("Eski dosya okunamadı, baştan başlanıyor")
            R = fresh()

    def save():
        for k, p in paths.items():
            with open(p, "wb") as f:
                np.savez_compressed(f, stems=stems, disaster=[r["disaster"] for r in rows],
                                    region=[r.get("region", r["stem"]) for r in rows], T=a.T, views=a.views, adapt=a.adapt, **R[k])

    def read(i):
        r = rows[i]
        rd = lambda s: to_tiles(cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")),
                                             cv2.COLOR_BGR2RGB))
        return i, rd("pre"), rd("post"), cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)

    adapter = EventAdapter(model, a.adapt) if a.adapt else None

    todo = [i for i in range(N) if not R[3]["done"][i]]
    if a.adapt:
        todo.sort(key=lambda i: (events[i], i))
    current = None
    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:
        ahead = [ex.submit(read, i) for i in todo[:4]]
        for n in range(len(todo)):
            i, pre, post, gt = ahead.pop(0).result()
            if n + 4 < len(todo):
                ahead.append(ex.submit(read, todo[n + 4]))
            if a.adapt and events[i] != current:
                current = events[i]
                n_tile = adapter.fit(event_tiles(lambda j: read(j)[1:3], np.flatnonzero(events == current)))
                print(f"{current}: {n_tile} karoyla uyarlandı", flush=True)
            torch.manual_seed(a.seed * 100_003 + i)  # görüntü başına tohum: devam edilince de aynı sonuç
            H, W = gt.shape
            m = (gt >= 1) & (gt <= K)
            t = pre.shape[-1]
            must = torch.from_numpy(m.reshape(H // t, t, W // t, t).any((1, 3)).ravel())
            b, c, eh = mc_mean(model, pre, post, a.T, a.amp, must, (H // t, W // t) if a.views else None, entropy=True)
            b, c, eh = [from_tiles(v if v.ndim == 4 else v[:, None], H, W).cpu().numpy() for v in (b, c, eh)]
            b = b[0]
            for k, z in R.items():
                g, q, e = (gt, c, eh[0]) if k == K else (MERGE[gt], merge_damaged(c), eh[1])
                fixed = adjust_prior(q, w[k]) if a.prior else q
                z["cm_obj"][i] = confusion4(g, object_decision(b, q), k + 1)
                z["unc"][i] = uncertainty(b, fixed, q, e, g, k)
                karar = {"": q}
                if a.prior:
                    karar["_adj"] = fixed
                if wd is not None and k == K:
                    karar["_dec"] = q * wd.reshape(K, 1, 1)
                for ek, p in karar.items():
                    pred = np.where(b > 0.5, p.argmax(0) + 1, 0)
                    if "x2" + ek in z:
                        tg = [cv2.imread(os.path.join(a.targets, f"{rows[i]['stem']}_{s}_disaster_target.png"), 0) for s in ("pre", "post")]
                        her = p.argmax(0) + 1  # her pikselin derecesi, bina tahmininden bağımsız
                        z["x2" + ek][i], z["x2t" + ek][i] = xview2_counts(pred, *tg), xview2_counts(pred, *tg, her)
                        if "x2n" + ek in z:
                            o = object_decision(b, p)
                            z["x2n" + ek][i], z["x2tn" + ek][i] = xview2_counts(o, *tg), xview2_counts(o, *tg, np.where(o > 0, o, her))
                    if "cm" + ek in z:
                        z["cm" + ek][i] = confusion4(g, pred, k + 1)
                        if m.any():
                            z["bins" + ek][i], z["bins_k" + ek][i], z["nll" + ek][i] = calibration(p[:, m], g[m].astype(np.int64) - 1)
                z["done"][i] = True
            if (n + 1) % a.save_every == 0:
                save()
            if (n + 1) % 50 == 0 or n + 1 == len(todo):
                el = (time.time() - t0) / (n + 1)
                print(f"{n + 1}/{len(todo)} · {el:.2f} sn/görüntü · kalan ≈ {el * (len(todo) - n - 1) / 60:.0f} dk", flush=True)
    save()
    print("Bitti:", a.out)


if __name__ == "__main__":
    main()
