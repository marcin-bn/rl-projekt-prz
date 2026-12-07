"""Metryki jakosci obrazu (PSNR, SSIM) wspoldzielone przez srodowisko i ewaluacje."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def psnr_from_mse(mse: float) -> float:
    """Przelicza blad MSE w skali [0, 1] na PSNR [dB]."""
    return 10.0 * math.log10(1.0 / max(mse, 1e-8))


def ssim(img_a: torch.Tensor, img_b: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Oblicza lokalny wspolczynnik podobienstwa strukturalnego SSIM dla batcha [B, 3, H, W].
    ((2*mu_a*mu_b + c1)(2*cov_ab + c2)) / ((mu_a^2 + mu_b^2 + c1)(var_a + var_b + c2)).
    """
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2

    mean_a = F.avg_pool2d(img_a, window_size, stride=1, padding=pad, count_include_pad=False)
    mean_b = F.avg_pool2d(img_b, window_size, stride=1, padding=pad, count_include_pad=False)

    # Var(a) = E[a^2] - E[a]^2; Cov(a, b) = E[ab] - E[a]*E[b]
    var_a = (F.avg_pool2d(img_a * img_a, window_size, stride=1, padding=pad, count_include_pad=False) - mean_a * mean_a).clamp_min(0.0)
    var_b = (F.avg_pool2d(img_b * img_b, window_size, stride=1, padding=pad, count_include_pad=False) - mean_b * mean_b).clamp_min(0.0)
    cov_ab = F.avg_pool2d(img_a * img_b, window_size, stride=1, padding=pad, count_include_pad=False) - mean_a * mean_b

    numerator = (2.0 * mean_a * mean_b + c1) * (2.0 * cov_ab + c2)
    denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))
