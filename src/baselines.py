"""Agenci bazowi (baseline) do porownania z agentem RL - ten sam interfejs AgentProtocol."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import ACTION_DIM, IMAGE_SIZE

NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE


class RandomAgent:
    """Agent losowy: w kazdym kroku losuje pozycje p0 oraz 12 parametrow akcji z U(0, 1)."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._generator = torch.Generator(device="cpu").manual_seed(seed)

    def reset_rng(self) -> None:
        """Resetuje generator liczb losowych do poczatkowego seeda."""
        self._generator.manual_seed(self.seed)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Losuje poprawna akcje (pos_idx [B], action_unit [B, 12]) dla batcha obserwacji."""
        batch_size = obs.shape[0]
        device = obs.device

        pos_idx = torch.randint(0, NUM_PIXELS, (batch_size,), generator=self._generator, dtype=torch.long)
        action_unit = torch.rand((batch_size, ACTION_DIM), generator=self._generator, dtype=torch.float32)
        return pos_idx.to(device), action_unit.to(device)


class HeuristicAgent:
    """Deterministyczny agent heurystyczny.

    Korzysta wylacznie z obserwacji obs (bez dostepu do renderera ani przeszukiwania):
      1. Wybiera srodek regionu o najwiekszym bledzie L2 (okno 7x7 w pierwszej polowie, 3x3 w drugiej).
      2. Pobiera lokalna srednia koloru docelowego RGB (5x5 / 3x3) wokol wybranego piksela p0.
      3. Ustawia kierunek pedzla wzdluz lokalnej krawedzi obrazu (prostopadle do gradientu jasnosci).
      4. Skaluje promien i dlugosc pedzla wg harmonogramu coarse-to-fine zaleznego od t/T.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset_rng(self) -> None:
        """Zachowane dla spojnosci interfejsu z RandomAgent (heurystyka jest deterministyczna)."""

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Wyznacza heurystyczna akcje (pos_idx [B], action_unit [B, 12]) na podstawie obs."""
        batch_size = obs.shape[0]
        device = obs.device

        canvas = obs[:, 0:3].float()              # [B, 3, H, W]
        target = obs[:, 3:6].float()              # [B, 3, H, W]
        step_fraction = obs[:, -1, 0, 0].float()  # [B] wartosc t/T w [0, 1]
        is_fine_phase = bool(step_fraction.mean().item() >= 0.5)

        # 1. Pozycja p0: srodek obszaru o najwiekszym bledzie (7x7 na poczatku -> 3x3 w fazie detali)
        err_win = 3 if is_fine_phase else 7
        pixel_error = ((target - canvas) ** 2).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        region_error = F.avg_pool2d(pixel_error, kernel_size=err_win, stride=1, padding=err_win // 2)
        pos_idx = region_error.flatten(start_dim=1).argmax(dim=-1)        # [B]

        # 2. Lokalny kolor docelowy RGB (5x5 na poczatku -> 3x3 w fazie detali)
        col_win = 3 if is_fine_phase else 5
        smooth_target = F.avg_pool2d(
            target, kernel_size=col_win, stride=1, padding=col_win // 2, count_include_pad=False
        )
        gather_rgb = pos_idx.view(batch_size, 1, 1).expand(-1, 3, 1)
        target_rgb = smooth_target.flatten(start_dim=2).gather(dim=2, index=gather_rgb).squeeze(-1).clamp(0.0, 1.0)

        # 3. Kierunek pedzla wzdluz krawedzi: wektor styczny (-gy, gx) prostopadly do gradientu jasnosci
        luma = smooth_target.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        grad_x = F.pad(luma[:, :, :, 2:] - luma[:, :, :, :-2], (1, 1, 0, 0), mode="replicate")
        grad_y = F.pad(luma[:, :, 2:, :] - luma[:, :, :-2, :], (0, 0, 1, 1), mode="replicate")
        gather_1ch = pos_idx.view(batch_size, 1)
        gx_p0 = grad_x.flatten(start_dim=1).gather(dim=1, index=gather_1ch).squeeze(-1)
        gy_p0 = grad_y.flatten(start_dim=1).gather(dim=1, index=gather_1ch).squeeze(-1)

        # Zwijamy kat stycznej do [-pi/2, pi/2] (proste pociagniecie jest symetryczne wzgledem 180 st.)
        tangent_theta = torch.atan2(gx_p0, -gy_p0)
        tangent_theta = torch.remainder(tangent_theta + 0.5 * math.pi, math.pi) - 0.5 * math.pi
        angle_u = (tangent_theta / math.pi + 0.5).clamp(0.0, 1.0)

        # 4. Harmonogram coarse-to-fine dla dlugosci i promienia pociagniecia
        length_u = (0.38 * (1.0 - step_fraction) + 0.10 * step_fraction).clamp(0.08, 0.45)
        radius_u = (0.95 * (1.0 - step_fraction) + 0.35 * step_fraction).clamp(0.30, 0.95)

        action_unit = torch.full((batch_size, ACTION_DIM), 0.5, device=device, dtype=torch.float32)
        action_unit[:, 0] = angle_u         # kierunek wzdluz krawedzi obrazu
        action_unit[:, 1] = length_u        # malejaca dlugosc
        action_unit[:, 2] = 0.5             # brak przesuniecia wzdluz cieciwy
        action_unit[:, 3] = 0.5             # prosty slad (brak wygiecia)
        action_unit[:, 4] = radius_u        # promien poczatkowy r0
        action_unit[:, 5] = radius_u        # promien koncowy r1
        action_unit[:, 6] = 0.5             # brak przesuniecia subpikselowego dx
        action_unit[:, 7] = 0.5             # brak przesuniecia subpikselowego dy
        action_unit[:, 8:11] = target_rgb   # lokalny kolor celu w p0
        action_unit[:, 11] = 0.95           # wysokie krycie alpha
        return pos_idx, action_unit
