"""Siyam (Siamese) Fast-SCNN öğrenci modeli.

- Ağırlık paylaşımlı enkoder afet öncesi (pre) ve sonrası (post) karoları işler.
- Bina kolu: pre özelliklerinden bina maskesi (1 logit).
- Hasar kolu: |F_pre - F_post| fark özellikleri + post özellikleri -> CORAL başlığı
  (K-1 = 2 sıralı eşik logiti: P(y>Hasarsız), P(y>Hasarlı)).
- McDropout: çıkarımda da açık tutulabilen dropout (MC Dropout). torch.rand_like ile
  yazıldığı için ONNX'e RandomUniformLike olarak aktarılır ve telefonda da rastgele çalışır.

Giriş boyutu 256x256 (32'nin katı olmalı; PPM havuz boyutları 1/2/4/8, 8x8 bottleneck'i böler).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class DSConv(nn.Sequential):
    """Derinlemesine ayrılabilir konvolüsyon."""

    def __init__(self, cin, cout, stride=1):
        super().__init__(ConvBNReLU(cin, cin, 3, stride, groups=cin), ConvBNReLU(cin, cout, 1))


class LinearBottleneck(nn.Module):
    def __init__(self, cin, cout, t=6, stride=1):
        super().__init__()
        hid = cin * t
        self.use_res = stride == 1 and cin == cout
        self.block = nn.Sequential(
            ConvBNReLU(cin, hid, 1),
            ConvBNReLU(hid, hid, 3, stride, groups=hid),
            nn.Conv2d(hid, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class PPM(nn.Module):
    """Piramit havuzlama. Havuz boyutları 8x8 bottleneck'i tam bölecek şekilde seçildi
    (ONNX'te AdaptiveAvgPool bölünemeyen boyutlarda aktarılamaz)."""

    def __init__(self, cin, cout, bins=(1, 2, 4, 8)):
        super().__init__()
        inter = cin // 4
        self.stages = nn.ModuleList(
            [nn.Sequential(nn.AdaptiveAvgPool2d(b), ConvBNReLU(cin, inter, 1)) for b in bins]
        )
        self.out = ConvBNReLU(cin + inter * len(bins), cout, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = [x] + [F.interpolate(s(x), (h, w), mode="bilinear", align_corners=False) for s in self.stages]
        return self.out(torch.cat(feats, 1))


class FFM(nn.Module):
    """Özellik birleştirme: düşük çözünürlüklü (1/32) ve yüksek çözünürlüklü (1/8) dallar."""

    def __init__(self, c_high, c_low, cout):
        super().__init__()
        self.low_dw = ConvBNReLU(c_low, c_low, 3, groups=c_low)
        self.low_pw = nn.Sequential(nn.Conv2d(c_low, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.high = nn.Sequential(nn.Conv2d(c_high, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, high, low):
        low = F.interpolate(low, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return F.relu(self.high(high) + self.low_pw(self.low_dw(low)))


class McDropout(nn.Module):
    """Kanal bazlı dropout; `mc=True` iken eval modunda da aktif kalır (MC Dropout)."""

    def __init__(self, p=0.1):
        super().__init__()
        self.p = p
        self.mc = False

    def forward(self, x):
        if not (self.training or self.mc) or self.p <= 0:
            return x
        keep = (torch.rand_like(x[:, :, :1, :1]) >= self.p).to(x.dtype)
        return x * keep / (1.0 - self.p)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Learning to downsample -> 1/8, 64 kanal
        self.lds = nn.Sequential(ConvBNReLU(3, 32, 3, 2), DSConv(32, 48, 2), DSConv(48, 64, 2))
        # Global feature extractor -> 1/32, 128 kanal
        self.gfe = nn.Sequential(
            LinearBottleneck(64, 64, 6, 2), LinearBottleneck(64, 64), LinearBottleneck(64, 64),
            LinearBottleneck(64, 96, 6, 2), LinearBottleneck(96, 96), LinearBottleneck(96, 96),
            LinearBottleneck(96, 128), LinearBottleneck(128, 128), LinearBottleneck(128, 128),
            PPM(128, 128),
        )

    def forward(self, x):
        high = self.lds(x)
        return high, self.gfe(high)


class Head(nn.Sequential):
    def __init__(self, cin, cout, p):
        super().__init__(DSConv(cin, cin), DSConv(cin, cin), McDropout(p), nn.Conv2d(cin, cout, 1))


class CoralHead(nn.Module):
    """CORAL: tek ortak skor + K-1 sıralı bias. b1 >= b2 garanti edilir, böylece
    P(y>1) >= P(y>2) (sıra tutarlılığı) mimari olarak sağlanır."""

    def __init__(self, cin, p, num_classes=3):
        super().__init__()
        self.body = nn.Sequential(DSConv(cin, cin), DSConv(cin, cin), McDropout(p))
        self.score = nn.Conv2d(cin, 1, 1, bias=False)
        self.b0 = nn.Parameter(torch.tensor(0.5))
        self.gaps = nn.Parameter(torch.zeros(num_classes - 2))

    def biases(self):
        steps = F.softplus(self.gaps) + 1e-3
        return torch.cat([self.b0.view(1), self.b0 - torch.cumsum(steps, 0)])

    def forward(self, x):
        s = self.score(self.body(x))  # B,1,H,W
        return s + self.biases().view(1, -1, 1, 1)  # B,K-1,H,W


class SiameseFastSCNN(nn.Module):
    """head='coral': hasar çıktısı K-1 sıralı eşik logiti. head='ce': K hasar sınıfı logiti (ablasyon 1–2)."""

    def __init__(self, dropout=0.1, num_classes=3, head="coral"):
        super().__init__()
        self.head, self.num_classes = head, num_classes
        self.encoder = Encoder()
        self.bld_ffm = FFM(64, 128, 128)
        self.bld_head = Head(128, 1, dropout)
        self.diff_low = ConvBNReLU(256, 128, 1)
        self.diff_high = ConvBNReLU(128, 64, 1)
        self.dmg_ffm = FFM(64, 128, 128)
        self.dmg_head = CoralHead(128, dropout, num_classes) if head == "coral" else Head(128, num_classes, dropout)

    def forward(self, pre, post):
        size = pre.shape[-2:]
        hp, lp = self.encoder(pre)
        hq, lq = self.encoder(post)
        building = self.bld_head(self.bld_ffm(hp, lp))
        low = self.diff_low(torch.cat([lq, (lp - lq).abs()], 1))
        high = self.diff_high(torch.cat([hq, (hp - hq).abs()], 1))
        damage = self.dmg_head(self.dmg_ffm(high, low))
        building = F.interpolate(building, size=size, mode="bilinear", align_corners=False)
        damage = F.interpolate(damage, size=size, mode="bilinear", align_corners=False)
        return building, damage


# ------------------------------------------------------------------ önceden eğitilmiş kodlayıcılı Siyam ağlar
# ad: (torchvision ağırlığı, 1/4-1/8-1/16-(1/32) kanal sayıları, kod çözücü genişlikleri)
BACKBONES = {"mobilenet_v2": ("MobileNet_V2_Weights.IMAGENET1K_V2", (24, 32, 96), (96, 64)),
             "convnext_tiny": ("ConvNeXt_Tiny_Weights.IMAGENET1K_V1", (96, 192, 384, 768), (256, 128))}


class Backbone(nn.Module):
    """ImageNet ile önceden eğitilmiş kodlayıcı; 1/4, 1/8 ve 1/16 (ve varsa 1/32) çözünürlükte özellik verir.
    MobileNetV2, 1/16'da kesilir (son iki aşama atılır): parametrelerin çoğu orada, uzamsal ayrıntı değil."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        import torchvision.models as tv
        w = tv.get_weight(BACKBONES[name][0]) if pretrained else None
        f = getattr(tv, name)(weights=w).features
        cut = ((0, 4), (4, 7), (7, 14)) if name == "mobilenet_v2" else ((0, 2), (2, 4), (4, 6), (6, 8))
        self.stages = nn.ModuleList([f[a:b] for a, b in cut])

    def forward(self, x):
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x)
        return out


class LightDecoder(nn.Module):
    """En kaba ölçekten 1/4 çözünürlüğe: 1x1 indirgeme, atlamalı toplama, derinlemesine ayrılabilir konvolüsyon."""

    def __init__(self, chans, cout, p, widths=(96, 64)):
        super().__init__()
        c, k = widths
        lat = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))
        self.top = lat(chans[-1], c)
        self.lat = nn.ModuleList([lat(q, c) for q in chans[1:-1][::-1]])
        self.fuse = nn.ModuleList([DSConv(c, c) for _ in self.lat])
        self.red, self.lat4 = lat(c, k), lat(chans[0], k)
        self.fuse4 = nn.Sequential(DSConv(k, k), DSConv(k, k))
        self.drop, self.out = McDropout(p), nn.Conv2d(k, cout, 1)

    def forward(self, feats):
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        x = self.top(feats[-1])
        for lat, fuse, f in zip(self.lat, self.fuse, feats[1:-1][::-1]):
            x = fuse(F.relu(up(x, f) + lat(f)))
        return self.out(self.drop(self.fuse4(F.relu(up(self.red(x), feats[0]) + self.lat4(feats[0])))))


class SiamesePretrained(nn.Module):
    """Önceden eğitilmiş kodlayıcılı Siyam ağ. Bina kolu afet öncesi özelliklerden, hasar kolu [sonrası, |öncesi − sonrası|]
    özelliklerinden beslenir; ikisinin çıktısı da 1/4 çözünürlüktedir. Dropout, MC örneklemesi için çıkarımda da açılabilir."""

    def __init__(self, backbone="mobilenet_v2", dropout=0.1, num_classes=3, head="ce", pretrained=True):
        super().__init__()
        self.head, self.num_classes = head, num_classes
        _, ch, wd = BACKBONES[backbone]
        self.encoder = Backbone(backbone, pretrained)
        self.ppm = PPM(ch[-1], 128 if backbone == "mobilenet_v2" else 384)
        ch = (*ch[:-1], 128 if backbone == "mobilenet_v2" else 384)
        self.drop = McDropout(dropout)
        self.bld = LightDecoder(ch, 1, dropout, wd)
        self.dmg = LightDecoder([2 * c for c in ch], num_classes if head == "ce" else 1, dropout, wd)
        if head == "coral":
            self.b0 = nn.Parameter(torch.tensor(0.5))
            self.gaps = nn.Parameter(torch.zeros(num_classes - 2))

    biases = CoralHead.biases

    def forward(self, pre, post):
        n = pre.shape[0]
        f = self.encoder(torch.cat([pre, post]))
        f[-1] = self.ppm(f[-1])
        p, q = [t[:n] for t in f], [t[n:] for t in f]
        d = [torch.cat([b, (a - b).abs()], 1) for a, b in zip(p, q)]
        building = self.bld([*p[:-1], self.drop(p[-1])])
        damage = self.dmg([*d[:-1], self.drop(d[-1])])
        if self.head == "coral":
            damage = damage + self.biases().view(1, -1, 1, 1)
        up = lambda a: F.interpolate(a, size=pre.shape[-2:], mode="bilinear", align_corners=False)
        return up(building), up(damage)


class MergeDamaged(nn.Module):
    """Dört dereceli ağı üç sınıflı arayüzle kullanır: az ve ağır hasarın olasılıkları toplanır (hasarlı).
    CE: çıktı log-olasılıktır, softmax'ı toplanmış olasılıkları aynen verir. CORAL: ortadaki eşik atılır, sonuç aynıdır."""

    def __init__(self, net):
        super().__init__()
        assert net.num_classes == 4
        self.net, self.head, self.num_classes = net, net.head, 3

    def forward(self, pre, post):
        building, damage = self.net(pre, post)
        if self.head == "coral":
            return building, torch.cat([damage[:, :1], damage[:, 2:]], 1)
        p = damage.log_softmax(1)
        return building, torch.cat([p[:, :1], p[:, 1:3].logsumexp(1, keepdim=True), p[:, 3:]], 1)


def set_mc(model: nn.Module, on: bool) -> None:
    for m in model.modules():
        if isinstance(m, McDropout):
            m.mc = on


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_gmacs(model: nn.Module, size=256) -> float:
    """Conv ve Linear katmanlarının çarp-topla (MAC) sayısı, tek ileri geçiş, GMAC cinsinden.
    Not: Birçok makale MAC'i 'FLOPs' diye raporlar. Hertel vd. ile aynı sayma yöntemini
    kullandığınızı makalede belirtin (gerekirse x2 = FLOPs)."""
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(out, tuple):
            out = out[0]
        ks = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
        total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * ks[0] * ks[1]

    def lin(m, inp, out):  # ConvNeXt'in nokta konvolüsyonları nn.Linear ile yazılmıştır
        nonlocal total
        total += out.numel() // out.shape[0] * m.in_features

    # nn.Conv2d ve BayesianTorch konvolüsyonları (in_channels + kernel_size taşıyan yaprak modüller)
    convs = [m for m in model.modules() if hasattr(m, "in_channels") and hasattr(m, "kernel_size")
             and not list(m.children())]
    hs = [m.register_forward_hook(hook) for m in convs]
    hs += [m.register_forward_hook(lin) for m in model.modules() if isinstance(m, nn.Linear)]
    was = model.training
    model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, size, size, device=next(model.parameters()).device)
        model(x, x)
    model.train(was)
    for h in hs:
        h.remove()
    return total / 1e9


def load_student(path: str | None, device: str = "cpu", dropout: float = 0.1):
    """Geriye dönük uyumluluk: checkpoint.load_model kullanır. Dönüş: (model, eğitilmiş_mi)."""
    from .checkpoint import load_model

    model, meta = load_model(path, device, default_dropout=dropout)
    return model, meta["trained"]
