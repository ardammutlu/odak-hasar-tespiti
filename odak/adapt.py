"""Ağı yeni bir afete etiketsiz uyarlama: normalleştirme istatistikleri (AdaBN; Li vd. 2018, Benson ve Ecker 2020).

Ağırlıklar değişmez, etiket gerekmez. BatchNorm katmanları görüntülerin ortalama ve değişinti istatistiklerini eğitimden taşır; yeni bir
afetin ışığı, mevsimi ya da uydusu farklıysa bu değerler tutmaz. Burada istatistikler o afetin görüntülerinden yeniden ölçülür ve
eğitimdekilerle karıştırılır (mix: 0 eğitimdeki, 1 yalnızca afetinki). Kodlayıcıda afet öncesi ve sonrası ayrı ölçülür, çünkü iki
çekim çoğu kez farklı koşullarda yapılmıştır.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class DateNorm(nn.Module):
    """Kodlayıcı iki tarihi tek yığında görür ([önce, sonra]); her yarı kendi istatistikleriyle normalleştirilir."""

    def __init__(self, bn):
        super().__init__()
        self.pre, self.post = bn, copy.deepcopy(bn)

    def forward(self, x):
        n = x.shape[0] // 2
        return torch.cat([self.pre(x[:n]), self.post(x[n:])])


def split_dates(m: nn.Module) -> None:
    for name, c in list(m.named_children()):
        if isinstance(c, nn.BatchNorm2d):
            setattr(m, name, DateNorm(c))
        else:
            split_dates(c)


def event_tiles(read, images, want: int = 640):
    """Bir afetin görüntülerinden rastgele sırayla yaklaşık `want` karo çifti; read(i) -> (önce, sonra) karoları [N,3,H,W].
    Bütünüyle siyah (görüntünün dışında kalan) karolar alınmaz."""
    pre, post = [], []
    for i in np.random.default_rng(0).permutation(images):
        p, q = read(i)
        ok = (p.flatten(1).std(1) > 0.02) & (q.flatten(1).std(1) > 0.02)
        pre, post = pre + [p[ok]], post + [q[ok]]
        if sum(map(len, pre)) >= want:
            break
    pre, post = torch.cat(pre), torch.cat(post)
    j = torch.from_numpy(np.random.default_rng(1).permutation(len(pre)))
    return pre[j], post[j]


class EventAdapter:
    """model: SiamesePretrained ya da onu saran MergeDamaged. fit() her çağrıldığında eğitimdeki istatistiklerden başlar."""

    def __init__(self, model, mix: float = 0.5):
        net = getattr(model, "net", model)
        if not (hasattr(net, "encoder") and hasattr(net, "ppm")):
            raise ValueError("Uyarlama yalnızca ön eğitimli kodlayıcılı ağlar içindir")
        split_dates(net.encoder)
        split_dates(net.ppm)
        self.model, self.mix = model, mix
        self.layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        self.train_stats = [(m.running_mean.clone(), m.running_var.clone(), m.momentum) for m in self.layers]

    @torch.no_grad()
    def fit(self, tiles, batch: int = 16) -> int:
        """tiles: aynı afetin karoları, (önce, sonra) çifti; her biri [N,3,H,W], normalleştirilmiş (odak/inference.py, to_tiles)."""
        dev = self.train_stats[0][0].device
        self.model.eval()
        for m in self.layers:
            m.reset_running_stats()
            m.momentum = None  # birikimli ortalama
            m.train()
        pre, post = tiles
        n = max(len(pre) // batch, 1)
        for i in range(n):
            self.model(*(x[i * batch:(i + 1) * batch].to(dev) for x in (pre, post)))
        for m, (mu, var, mom) in zip(self.layers, self.train_stats):
            m.running_mean.lerp_(mu, 1 - self.mix)
            m.running_var.lerp_(var, 1 - self.mix)
            m.momentum = mom
            m.eval()
        return n * batch
