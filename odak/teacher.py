"""Öğretmen: BayeSiamMTL'in makaledeki tanımından yeniden kurulumu (Hertel vd., 2025).

Makale kodu yayımlanmadığı için mimari, makaledeki açıklamadan (Bölüm 3.1, 3.5, Şekil 1, Tablo 3)
kurulmuştur:
  * İki ağırlık paylaşımlı, DETERMİNİSTİK UNet -> afet öncesi/sonrası bina ayak izi bölütlemesi.
  * Bayesyen Siyam fark tabanlı kod çözücü -> enkoder gizli tensörlerinin bottleneck seviyesinde
    eleman bazlı farkı alınır, orijinal çözünürlüğe yukarı örneklenir, softmax ile sınıflandırılır.
  * Bayesyen katmanlar BayesianTorch (Flipout) ile; Deney 3: deterministik modelden MOPED (δ=0.5)
    ile başlatılıp ince ayar. Önsel N(0,1). 100 MC örneği.
  * Çıktı, afet öncesi bina ayak iziyle maskelenir.

Makalede belirtilmeyen ve bizim seçtiğimiz ayrıntılar (makalede "Sınırlılıklar"da yazın):
  * UNet derinliği/kanal sayısı (toplam deterministik parametre ≈ makaledeki 2.7 M'ye yakın seçildi),
  * kod çözücüde bottleneck farkına ek olarak ara seviye fark atlamaları (skip) kullanımı,
  * KL ölçekleme katsayısı (minibatch ELBO: KL / N, N = eğitim karosu sayısı),
  * Bayesyen'e çevrilen kısım: kod çözücünün tamamı (makalede +0.6 M parametre; bizde daha fazla).

head='ce4': [arka plan, hasarsız, hasarlı, yıkık] softmax (makaleye sadık, xBD'de 'Invalid' yok); classes=4 ise xBD'nin dört
özgün derecesiyle beş kanal.
head='coral': güncellenmiş öğretmen (önerimiz): yalnızca bina piksellerinde CORAL.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Bina bölütleme UNet'i. enc() ara özellikleri de döndürür (kod çözücü bunları kullanır)."""

    def __init__(self, ch=(16, 32, 64, 128, 192)):
        super().__init__()
        self.ch = ch
        self.downs = nn.ModuleList([DoubleConv(3, ch[0])] + [DoubleConv(a, b) for a, b in zip(ch[:-1], ch[1:])])
        self.ups = nn.ModuleList([nn.Conv2d(b, a, 1) for a, b in zip(ch[:-1], ch[1:])][::-1])
        self.dec = nn.ModuleList([DoubleConv(2 * a, a) for a in ch[:-1]][::-1])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def enc(self, x):
        feats = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        return feats

    def seg(self, feats):
        x = feats[-1]
        for up, dec, skip in zip(self.ups, self.dec, feats[-2::-1]):
            x = up(F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False))
            x = dec(torch.cat([x, skip], 1))
        return self.out(x)


class DiffDecoder(nn.Module):
    """Siyam fark tabanlı hasar kod çözücüsü (Bayesyen'e dönüştürülecek kısım)."""

    def __init__(self, ch=(16, 32, 64, 128, 192), out_ch=4, head="ce4"):
        super().__init__()
        self.head = head
        self.bottleneck = DoubleConv(ch[-1], ch[-1])
        self.ups = nn.ModuleList([nn.Conv2d(b, a, 1) for a, b in zip(ch[:-1], ch[1:])][::-1])
        self.dec = nn.ModuleList([DoubleConv(2 * a, a) for a in ch[:-1]][::-1])
        if head == "coral":
            self.score = nn.Conv2d(ch[0], 1, 1, bias=False)
            self.b0 = nn.Parameter(torch.tensor(0.5))
            self.gap = nn.Parameter(torch.zeros(1))
        else:
            self.out = nn.Conv2d(ch[0], out_ch, 1)

    def forward(self, fpre, fpost):
        x = self.bottleneck((fpre[-1] - fpost[-1]).abs())
        for up, dec, a, b in zip(self.ups, self.dec, fpre[-2::-1], fpost[-2::-1]):
            x = up(F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False))
            x = dec(torch.cat([x, (a - b).abs()], 1))
        if self.head == "coral":
            b = torch.stack([self.b0, self.b0 - F.softplus(self.gap[0]) - 1e-3])
            return self.score(x) + b.view(1, -1, 1, 1)
        return self.out(x)


class BayeSiamTeacher(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128, 192), head="ce4", classes=3):
        super().__init__()
        assert head == "ce4" or classes == 3, "CORAL başlığı yalnızca üç sınıflı"
        self.head, self.num_classes = head, classes
        self.unet = UNet(ch)
        self.decoder = DiffDecoder(ch, classes + 1, head)
        self.bayesian = False

    def forward(self, pre, post):
        fpre, fpost = self.unet.enc(pre), self.unet.enc(post)
        return self.unet.seg(fpre), self.decoder(fpre, fpost)

    def make_bayesian(self, moped=True, delta=0.5, prior_sigma=1.0, rho_init=-3.0):
        """Kod çözücüyü BayesianTorch Flipout katmanlarına çevirir (MOPED: mevcut ağırlıklardan başlatma)."""
        from bayesian_torch.models.dnn_to_bnn import dnn_to_bnn

        dnn_to_bnn(self.decoder, {
            "prior_mu": 0.0, "prior_sigma": prior_sigma, "posterior_mu_init": 0.0,
            "posterior_rho_init": rho_init, "type": "Flipout", "moped_enable": moped, "moped_delta": delta,
        })
        self.bayesian = True
        return self

    def kl(self):
        from bayesian_torch.models.dnn_to_bnn import get_kl_loss

        return get_kl_loss(self.decoder) if self.bayesian else torch.zeros((), device=next(self.parameters()).device)

    @torch.no_grad()
    def forward_mc(self, pre, post, T: int, chunk: int = 25):
        """Deterministik UNet bir kez, Bayesyen kod çözücü T kez (Flipout: batch içindeki her
        örnek bağımsız ağırlık örneği alır, bu yüzden T kopya tek batch'te güvenle çalışır)."""
        fpre, fpost = self.unet.enc(pre), self.unet.enc(post)
        seg = self.unet.seg(fpre)
        outs = []
        for s in range(0, T, chunk):
            n = min(chunk, T - s)
            rep = lambda fs: [f.expand(n, -1, -1, -1) for f in fs]
            outs.append(self.decoder(rep(fpre), rep(fpost)))
        return seg.expand(T, -1, -1, -1), torch.cat(outs)
