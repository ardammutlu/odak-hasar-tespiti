"""Kayıp fonksiyonları (2209-A önerisi Bölüm 2.2.3, 2.3.2 ve Hertel vd. 2025 Bölüm 3.5).

Etiket kuralı: hasar hedefi y ∈ {0: hasarsız, 1: hasarlı, 2: yıkık}; mask = geçerli bina pikselleri.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-4


def _masked_mean(l: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return l.mean()
    mask = mask.float()
    return (l * mask).sum() / mask.sum().clamp_min(1)


# ------------------------------------------------------------------ gerçek etiket kayıpları
def coral_targets(y: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
    """(B,H,W) -> (B,K-1,H,W). Hasarsız -> [0,0], Hasarlı -> [1,0], Yıkık -> [1,1]."""
    ks = torch.arange(num_classes - 1, device=y.device).view(1, -1, 1, 1)
    return (y.unsqueeze(1) > ks).float()


def coral_loss(logits, y, mask=None):
    """L_ordinal = -1/[N(K-1)] ΣΣ [y log σ(z) + (1-y) log(1-σ(z))]  (bina piksellerinde)."""
    tgt = coral_targets(y.clamp(0, logits.shape[1]), logits.shape[1] + 1)
    l = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none").mean(1)
    return _masked_mean(l, mask)


def ce_damage_loss(logits, y, mask=None):
    """Standart CrossEntropy (3 hasar sınıfı, sıra bilgisi yok) — ablasyon koşulları 1–2."""
    l = F.cross_entropy(logits, y.clamp(0, logits.shape[1] - 1), reduction="none")
    return _masked_mean(l, mask)


def ce4_loss(logits, target4):
    """Öğretmen (makaleye sadık): [arka plan, hasarsız, hasarlı, yıkık] softmax CE, 255 yok sayılır."""
    return F.cross_entropy(logits, target4, ignore_index=255)


def building_loss(logits, target, valid=None):
    """Bina bölütleme: BCE + Dice."""
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits[:, 0], t, reduction="none")
    bce = _masked_mean(bce, valid)
    p = torch.sigmoid(logits[:, 0])
    if valid is not None:
        p, t = p * valid, t * valid
    inter = (p * t).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    return bce + dice.mean()


# ------------------------------------------------------------------ bilgi süzme (KD)
def class_probs_to_thresholds(p: torch.Tensor) -> torch.Tensor:
    """(B,K,H,W) sınıf olasılıkları -> (B,K-1,H,W) eşik aşma olasılıkları [P(y>0), P(y>1), …]."""
    return p.flip(1).cumsum(1).flip(1)[:, 1:]


def thresholds_to_class_probs(q: torch.Tensor) -> torch.Tensor:
    q = [q[:, i] for i in range(q.shape[1])]
    for i in range(1, len(q)):
        q[i] = torch.minimum(q[i - 1], q[i])
    p = torch.stack([1 - q[0], *(a - b for a, b in zip(q, q[1:])), q[-1]], 1).clamp_min(0)
    return p / p.sum(1, keepdim=True).clamp_min(1e-8)


def distill_coral(student_logits, teacher_thr, T: float = 4.0, mask=None):
    """L_distill = BCE(q_öğretmen(T), q_öğrenci(T)).
    teacher_thr: öğretmenin 100 MC ortalamasından gelen eşik olasılıkları; T ile yumuşatılır:
    q_öğretmen(T) = σ(logit(p)/T)."""
    p = teacher_thr.clamp(EPS, 1 - EPS)
    q_t = torch.sigmoid(torch.log(p / (1 - p)) / T)
    l = F.binary_cross_entropy_with_logits(student_logits / T, q_t, reduction="none")
    # Hedefin kendi entropisi (öğrenciden bağımsız sabit) çıkarılır: gradyan aynı kalır, kayıp tam
    # eşleşmede 0 olur (Bernoulli KL). Böylece günlükteki KD değeri yorumlanabilir.
    h_t = -(q_t * q_t.clamp_min(EPS).log() + (1 - q_t) * (1 - q_t).clamp_min(EPS).log())
    return _masked_mean((l - h_t).mean(1), mask)


def distill_ce(student_logits, teacher_probs, T: float = 4.0, mask=None):
    """Softmax öğrenci için Hinton KD: KL(softmax(log p_t / T) || softmax(z_s / T))."""
    q_t = torch.softmax(torch.log(teacher_probs.clamp_min(EPS)) / T, 1)
    log_q_s = torch.log_softmax(student_logits / T, 1)
    l = (q_t * (torch.log(q_t.clamp_min(EPS)) - log_q_s)).sum(1)
    return _masked_mean(l, mask)


def student_damage_loss(logits, y, mask, teacher_thr=None, alpha: float = 0.3, T: float = 4.0, add: float | None = None, coral: bool | None = None):
    """KD yoksa L_gerçek. KD varsa iki biçim:
      karışım (add=None): α·L_gerçek + (1−α)·T²·L_distill
      toplamsal (add=λ) : L_gerçek + λ·T²·L_distill — gerçek etiketin ağırlığı azalmaz.
    coral: başlığın türü. Verilmezse üç sınıf varsayılır (2 kanal -> CORAL, 3 kanal -> CE)."""
    coral = logits.shape[1] == 2 if coral is None else coral
    hard = coral_loss(logits, y, mask) if coral else ce_damage_loss(logits, y, mask)
    if teacher_thr is None:
        return hard, {"hard": hard.item()}
    if coral:
        soft = distill_coral(logits, teacher_thr, T, mask)
    else:
        soft = distill_ce(logits, thresholds_to_class_probs(teacher_thr), T, mask)
    total = alpha * hard + (1 - alpha) * T ** 2 * soft if add is None else hard + add * T ** 2 * soft
    return total, {"hard": hard.item(), "kd": soft.item()}


def distill_building(logits, teacher_p):
    """Bina bölütleme için KD: öğretmenin bina olasılığına Bernoulli KL (tam eşleşmede 0)."""
    q = teacher_p.clamp(EPS, 1 - EPS)
    h = -(q * q.log() + (1 - q) * (1 - q).log())
    return (F.binary_cross_entropy_with_logits(logits[:, 0], q, reduction="none") - h).mean()


def damage_dice(logits, y, mask, coral: bool | None = None):
    """Hasar sınıflarında Dice: seyrek sınıfların piksel sayısından bağımsız katkısı. Yalnızca batch'te bulunan sınıflar."""
    coral = logits.shape[1] == 2 if coral is None else coral
    p = thresholds_to_class_probs(torch.sigmoid(logits)) if coral else torch.softmax(logits, 1)
    k = p.shape[1]
    o = F.one_hot(y.clamp(0, k - 1), k).permute(0, 3, 1, 2).float()
    m = mask[:, None].float()
    inter, tot, n = (p * o * m).sum((0, 2, 3)), ((p + o) * m).sum((0, 2, 3)), (o * m).sum((0, 2, 3))
    has = (n > 0).float()
    return ((1 - (2 * inter + 1) / (tot + 1)) * has).sum() / has.sum().clamp_min(1)
