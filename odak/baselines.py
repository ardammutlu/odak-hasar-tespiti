"""Karşılaştırma için yayımlanmış iki küçük değişim tespiti ağı. Makaleleri ve yazarlarının açık kodu izlenerek yeniden yazılmıştır.

  fc_siam_conc  Daudt, Le Saux ve Boulch (2018), ICIP, doi:10.1109/ICIP.2018.8451652. İki görüntü aynı UNet kodlayıcıdan geçer;
                atlama bağlantıları iki görüntünün özniteliklerini birlikte taşır. Ön eğitim yoktur.
  tinycd        Codegoni, Lombardi ve Ferrari (2023), Neural Computing and Applications 35:8471-8486. ImageNet ile önceden
                eğitilmiş EfficientNet-B4'ün ilk dört bloğu; iki görüntünün kanalları gruplu evrişimle karıştırılır, kaba
                ölçekteki öznitelikler ince ölçeklerden gelen tek kanallı maskelerle çarpılarak büyütülür.

İki ağ da "değişti / değişmedi" için tasarlanmıştır. Burada yalnızca son katmanları değişmiştir: bir bina çıktısı ve K hasar
derecesi verirler. Böylece önerilen ağla aynı kayıp, aynı eğitim ayarı ve aynı çıkarım kuralıyla ölçülürler. MC geçişleri
FC-Siam-conc'ta ağın kendi dropout katmanlarını (0,2) kullanır; TinyCD'de dropout olmadığından son sınıflandırıcının önüne
önerilen ağdaki gibi bir katman (0,1) eklenmiştir.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import McDropout


class FCSiamConc(nn.Module):
    head = "ce"

    def __init__(self, num_classes=3, dropout=0.2, pretrained=False):
        super().__init__()
        self.num_classes = num_classes
        blok = lambda *c: nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True), McDropout(dropout))
                                          for a, b in zip(c, c[1:])])
        self.down = nn.ModuleList([blok(3, 16, 16), blok(16, 32, 32), blok(32, 64, 64, 64), blok(64, 128, 128, 128)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(k, k, 3, 2, 1, output_padding=1) for k in (128, 64, 32, 16)])
        self.dec = nn.ModuleList([blok(384, 128, 128, 64), blok(192, 64, 64, 32), blok(96, 32, 16), blok(48, 16)])
        self.out = nn.Conv2d(16, 1 + num_classes, 3, padding=1)

    def forward(self, pre, post):
        n, x, f = pre.shape[0], torch.cat([pre, post]), []
        for s in self.down:
            x = s(x)
            f.append(x)
            x = F.max_pool2d(x, 2)
        x = x[n:]  # kod çözücü sonraki görüntünün en derin özniteliklerinden başlar
        for up, dec, g in zip(self.up, self.dec, f[::-1]):
            x = dec(torch.cat([up(x), g[:n], g[n:]], 1))
        y = self.out(x)
        return y[:, :1], y[:, 1:]


class Mix(nn.Module):
    """İki görüntünün aynı numaralı kanalları yan yana dizilir, her çift kendi grubunda 3x3 evrişimle birleşir."""

    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1, groups=c), nn.PReLU(), nn.InstanceNorm2d(c))

    def forward(self, a, b):
        return self.f(torch.stack((a, b), 2).flatten(1, 2))


def pointwise(*c, last=True):
    """Ardışık 1x1 evrişim + PReLU; last=False ise son katman doğrusaldır."""
    k = [m for a, b in zip(c, c[1:]) for m in (nn.Conv2d(a, b, 1), nn.PReLU())]
    return nn.Sequential(*(k if last else k[:-1]))


class TinyCD(nn.Module):
    head = "ce"

    def __init__(self, num_classes=3, dropout=0.1, pretrained=True):
        super().__init__()
        import torchvision.models as tv
        self.num_classes = num_classes
        w = tv.get_weight("EfficientNet_B4_Weights.IMAGENET1K_V1") if pretrained else None
        self.encoder = nn.ModuleList(tv.efficientnet_b4(weights=w).features[:4])  # 1/2 (48), 1/2 (24), 1/4 (32), 1/8 (56 kanal)
        self.mix = nn.ModuleList([Mix(c) for c in (3, 24, 32, 56)])
        self.mask = nn.ModuleList([pointwise(3, 10, 5, 1), pointwise(24, 12, 6, 1), pointwise(32, 16, 8, 1)])
        self.up = nn.ModuleList([nn.Sequential(nn.Conv2d(a, a, 3, padding=1, groups=a), nn.PReLU(), nn.InstanceNorm2d(a),
                                               nn.Conv2d(a, b, 1), nn.PReLU(), nn.InstanceNorm2d(b)) for a, b in ((56, 64), (64, 64), (64, 32))])
        self.drop, self.out = McDropout(dropout), pointwise(32, 16, 8, 1 + num_classes, last=False)

    def forward(self, pre, post):
        n, x, z = pre.shape[0], torch.cat([pre, post]), [self.mix[0](pre, post)]
        for i, s in enumerate(self.encoder):
            x = s(x)
            if i:
                z.append(self.mix[i](x[:n], x[n:]))
        x = z.pop()
        for up, g, mask in zip(self.up, z[::-1], list(self.mask)[::-1]):
            x = up(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True) * mask(g))
        y = self.out(self.drop(x))
        return y[:, :1], y[:, 1:]


BASELINES = {"fc_siam_conc": FCSiamConc, "tinycd": TinyCD}
