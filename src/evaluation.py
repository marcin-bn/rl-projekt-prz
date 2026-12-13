"""Deterministyczna ewaluacja dowolnego agenta (RL i bazowego) oraz zapis podgladow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
from PIL import Image

from .env import PaintEnv
from .metrics import psnr_from_mse, ssim


class AgentProtocol(Protocol):
    """Wspolny interfejs dla agentow RL i agentow bazowych (baseline)."""

    def act_deterministic(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dla batcha obserwacji [B, 10, 64, 64] zwraca (pos_idx [B], action_unit [B, 12])."""
        ...


@dataclass
class EvalMetrics:
    """Zbiorcze wyniki deterministycznej ewaluacji na zbiorze obrazow."""

    mse: float
    psnr: float
    psnr_std: float
    ssim: float
    ssim_std: float
    mean_return: float
    return_std: float
    radius_early: float
    radius_late: float
    per_image_psnr: list[float]


def _make_comparison_row(target_batch: torch.Tensor, canvas_batch: torch.Tensor) -> torch.Tensor:
    """Uklada obrazy obok siebie (wzdluz szerokosci), a cel nad plotnem (wzdluz wysokosci)."""
    # Kazdy element ma ksztalt [C, H, W], wiec dim=2 to szerokosc, a dim=1 to wysokosc
    target_strip = torch.cat(list(target_batch), dim=2)  # [C, H, N*W]
    canvas_strip = torch.cat(list(canvas_batch), dim=2)  # [C, H, N*W]
    return torch.cat([target_strip, canvas_strip], dim=1)  # [C, 2*H, N*W]


def save_comparison_grid(targets: torch.Tensor, canvas: torch.Tensor, output_path: str) -> None:
    """Zapisuje siatke porownawcza (cel nad namalowanym obrazem) powiekszona 3x."""
    num_images = targets.shape[0]
    row_size = num_images // 2 if (num_images > 8 and num_images % 2 == 0) else num_images

    rows = [_make_comparison_row(targets[:row_size], canvas[:row_size])]
    if row_size < num_images:
        rows.append(_make_comparison_row(targets[row_size:], canvas[row_size:]))

    grid_tensor = torch.cat(rows, dim=1).clamp(0.0, 1.0)                 # [C, H_total, W_total]
    grid_rgb = (grid_tensor * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    image = Image.fromarray(grid_rgb)
    image.resize((image.width * 3, image.height * 3), Image.Resampling.NEAREST).save(output_path)


@torch.no_grad()
def evaluate(
    agent: AgentProtocol,
    targets: torch.Tensor,
    num_strokes: int,
    device: torch.device,
    output_path: str | None,
    init: str,
    amp_dtype: torch.dtype,
    use_amp: bool,
    reward_type: str = "log_mse",
    brush_type: str = "smooth",
    batch_size: int = 64,
    max_grid_images: int = 16,
) -> EvalMetrics:
    """Uruchamia pelny deterministyczny epizod ewaluacyjny w batchach i opcjonalnie zapisuje PNG."""
    if batch_size <= 0:
        raise ValueError(f"batch_size musi byc > 0, otrzymano: {batch_size}")

    is_module = isinstance(agent, nn.Module)
    was_training = agent.training if is_module else False
    if is_module:
        agent.eval()

    env = PaintEnv(
        num_strokes=num_strokes,
        device=device,
        init=init,
        reward_type=reward_type,
        brush_type=brush_type,
        validate_actions=True,
    )

    total_images = targets.shape[0]
    all_mse: list[torch.Tensor] = []
    all_ssim: list[torch.Tensor] = []
    all_returns: list[torch.Tensor] = []
    preview_targets: list[torch.Tensor] = []
    preview_canvases: list[torch.Tensor] = []
    preview_collected = 0

    # Sumy wazone rozmiarem batcha dla sredniego promienia w 1. i 4. cwiartce epizodu (coarse-to-fine)
    radius_early_weighted = 0.0
    radius_late_weighted = 0.0
    early_end = max(1, num_strokes // 4)
    late_start = 3 * num_strokes // 4

    for start in range(0, total_images, batch_size):
        batch_targets = targets[start : start + batch_size]
        cur_bs = batch_targets.shape[0]

        obs = env.reset(batch_targets)
        done = False
        batch_returns = torch.zeros(cur_bs, device=device)
        step_radii: list[torch.Tensor] = []

        while not done:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pos_idx, action_unit = agent.act_deterministic(obs)
            obs, reward, done, info = env.step(pos_idx, action_unit)
            batch_returns += reward
            step_radii.append(info["mean_radius"])

        all_mse.append(env.mse().cpu())
        all_ssim.append(ssim(env.canvas, batch_targets).cpu())
        all_returns.append(batch_returns.cpu())

        radii_tensor = torch.stack(step_radii)
        radius_early_weighted += radii_tensor[:early_end].mean().item() * cur_bs
        radius_late_weighted += radii_tensor[late_start:].mean().item() * cur_bs

        if output_path is not None and preview_collected < max_grid_images:
            take = min(cur_bs, max_grid_images - preview_collected)
            preview_targets.append(batch_targets[:take].cpu())
            preview_canvases.append(env.canvas[:take].cpu())
            preview_collected += take

    if is_module and was_training:
        agent.train()

    per_image_mse = torch.cat(all_mse, dim=0)
    per_image_ssim = torch.cat(all_ssim, dim=0)
    per_image_returns = torch.cat(all_returns, dim=0)

    per_image_psnr = [psnr_from_mse(val) for val in per_image_mse.tolist()]
    psnr_tensor = torch.tensor(per_image_psnr, dtype=torch.float64)
    ssim_tensor = per_image_ssim.double()
    ret_tensor = per_image_returns.double()

    mean_mse = per_image_mse.mean().item()
    has_sample_std = len(per_image_psnr) > 1
    psnr_mean = float(psnr_tensor.mean().item())
    psnr_std = float(psnr_tensor.std(correction=1).item()) if has_sample_std else 0.0
    ssim_mean = float(ssim_tensor.mean().item())
    ssim_std = float(ssim_tensor.std(correction=1).item()) if has_sample_std else 0.0
    return_mean = float(ret_tensor.mean().item())
    return_std = float(ret_tensor.std(correction=1).item()) if has_sample_std else 0.0

    if output_path is not None and preview_targets:
        save_comparison_grid(
            torch.cat(preview_targets, dim=0),
            torch.cat(preview_canvases, dim=0),
            output_path,
        )

    return EvalMetrics(
        mse=mean_mse,
        psnr=psnr_mean,
        psnr_std=psnr_std,
        ssim=ssim_mean,
        ssim_std=ssim_std,
        mean_return=return_mean,
        return_std=return_std,
        radius_early=radius_early_weighted / float(total_images),
        radius_late=radius_late_weighted / float(total_images),
        per_image_psnr=per_image_psnr,
    )
