"""Srodowisko - geometria pedzla, fizyka i nagrody."""
from __future__ import annotations

import math
import torch

from .config import ACTION_DIM, BRUSH_TYPES, IMAGE_SIZE, REWARD_TYPES
from .metrics import ssim


def make_obs(canvas: torch.Tensor, target: torch.Tensor, step_fraction: torch.Tensor) -> torch.Tensor:
    """Buduje 10-kanalowa obserwacje [B, 10, H, W]: canvas(3), target(3), diff*2.5(3), step_t(1)."""
    color_diff = (target - canvas) * 2.5
    step_channel = step_fraction.view(-1, 1, 1, 1).expand(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
    return torch.cat([canvas, target, color_diff, step_channel], dim=1)


class PaintEnv:
    """Zwektoryzowane srodowisko malowania typu black-box (bez gradientu przez renderer).

    Kontrakt MDP:
      - reset(target) -> initial_obs [B, 10, 64, 64]
      - step(pos_idx, action_unit) -> (next_obs, reward, done, info)

    Warianty srodowiska:
      - brush_type: 'smooth' (gladki pedzel Beziera) lub 'oil' (nierozniczkowalny pedzel olejny),
      - reward_type: 'log_mse', 'mse', 'log_mse_ssim', 'sparse'.
    """

    NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE
    R_MIN = 0.35
    R_MAX = 6.00
    R_RATIO = R_MAX / R_MIN
    L_MAX = 0.24
    BEND_MAX = 0.14
    SUBPX_MAX = 1.5 / float(IMAGE_SIZE - 1)
    MSE_EPS = 2e-4

    def __init__(
        self,
        num_strokes: int,
        device: torch.device,
        num_segments: int = 6,
        init: str = "white",
        softness: float = 0.45,
        reward_type: str = "log_mse",
        brush_type: str = "smooth",
        validate_actions: bool = True,
    ):
        if num_strokes <= 0:
            raise ValueError(f"num_strokes musi byc > 0, otrzymano: {num_strokes}")
        if init not in ("white", "gray"):
            raise ValueError(f"Nieznany tryb inicjalizacji plotna: {init!r} (dozwolone: 'white', 'gray')")
        if reward_type not in REWARD_TYPES:
            raise ValueError(f"Nieznany reward_type={reward_type!r}; dozwolone: {REWARD_TYPES}")
        if brush_type not in BRUSH_TYPES:
            raise ValueError(f"Nieznany brush_type={brush_type!r}; dozwolone: {BRUSH_TYPES}")

        self.num_strokes = num_strokes
        self.num_segments = num_segments
        self.device = device
        self.init = init
        self.softness = softness
        self.reward_type = reward_type
        self.brush_type = brush_type
        self.validate_actions = validate_actions

        # Siatka wspolrzednych pikseli [1, H*W, 2] uzywana do szybkiego liczenia odleglosci od krzywej
        grid_y, grid_x = torch.meshgrid(
            torch.arange(IMAGE_SIZE, device=device),
            torch.arange(IMAGE_SIZE, device=device),
            indexing="ij",
        )
        self.pixel_grid = torch.stack([grid_x, grid_y], dim=-1).float().view(1, self.NUM_PIXELS, 2)
        self.pixel_grid_sq = (self.pixel_grid ** 2).sum(dim=-1, keepdim=True)  # [1, H*W, 1]

        # Punkty dyskretyzacji t w [0, 1] dla lamanej aproksymujacej krzywa Beziera
        self.curve_t = torch.linspace(0.0, 1.0, num_segments + 1, device=device).view(1, -1, 1)
        self.curve_t_1d = self.curve_t.squeeze(-1)  # [1, num_segments + 1]

        self.target: torch.Tensor | None = None
        self.canvas: torch.Tensor | None = None
        self._prev_mse: torch.Tensor | None = None
        self._prev_log_mse: torch.Tensor | None = None
        self._initial_log_mse: torch.Tensor | None = None
        self._prev_ssim: torch.Tensor | None = None
        self.current_step: int = 0
        self.done: bool = False

    def _build_current_obs(self) -> torch.Tensor:
        """Zwraca obserwacje dla aktualnego stanu plotna i kroku current_step."""
        batch_size = self.canvas.shape[0]
        frac_val = min(self.current_step, self.num_strokes) / float(self.num_strokes)
        step_fraction = torch.full((batch_size,), frac_val, device=self.device, dtype=torch.float32)
        return make_obs(self.canvas, self.target, step_fraction)

    def _validate_step_inputs(self, pos_idx: torch.Tensor, action_unit: torch.Tensor) -> bool:
        """Sprawdza poprawnosc akcji i zwraca True, jesli action_unit wykraczalo poza [0, 1]."""
        batch_size = self.canvas.shape[0]
        if pos_idx.ndim != 1 or pos_idx.shape[0] != batch_size:
            raise ValueError(f"Oczekiwano pos_idx o ksztalcie ({batch_size},), otrzymano {tuple(pos_idx.shape)}")
        if pos_idx.is_floating_point():
            raise ValueError(f"pos_idx musi byc tensorem calkowitym, otrzymano dtype={pos_idx.dtype}")
        if (pos_idx < 0).any() or (pos_idx >= self.NUM_PIXELS).any():
            raise ValueError(f"Indeksy pikseli pos_idx musza miescic sie w [0, {self.NUM_PIXELS - 1}]")

        if action_unit.ndim != 2 or action_unit.shape != (batch_size, ACTION_DIM):
            raise ValueError(
                f"Oczekiwano action_unit o ksztalcie ({batch_size}, {ACTION_DIM}), otrzymano {tuple(action_unit.shape)}"
            )
        if not torch.isfinite(action_unit).all():
            raise ValueError("action_unit zawiera niedozwolone wartosci NaN lub Inf")

        return bool(((action_unit < 0.0) | (action_unit > 1.0)).any().item())

    @torch.no_grad()
    def decode(self, pos_idx: torch.Tensor, action_unit: torch.Tensor) -> torch.Tensor:
        """Dekoduje dyskretny piksel pos_idx i 12D wektor w [0, 1] do [p0, p1, p2, r0_u, r1_u, R, G, B, A]."""
        act = action_unit.float().clamp(0.0, 1.0)  # [B, 12]

        # Rozpakowanie 12 abstrakcyjnych parametrow akcji
        angle_u = act[:, 0]               # kierunek pociagniecia
        length_u = act[:, 1:2]            # polowa dlugosci cieciwy
        bend_parallel_u = act[:, 2:3]     # przesuniecie punktu kontrolnego wzdluz cieciwy
        bend_perp_u = act[:, 3:4]         # wygiecie luku prostopadle do cieciwy
        radii_u = act[:, 4:6]             # znormalizowane promienie [r0_u, r1_u]
        subpixel_u = act[:, 6:8]          # subpikselowa korekta srodka [dx, dy]
        rgba = act[:, 8:12]               # kolor i krycie [R, G, B, alpha]

        # Srodek pociagniecia wyznaczony z indeksu piksela + korekty subpikselowej
        pixel_x = (pos_idx % IMAGE_SIZE).float()
        pixel_y = (pos_idx // IMAGE_SIZE).float()
        center = torch.stack([pixel_x, pixel_y], dim=-1) / float(IMAGE_SIZE - 1)
        center = (center + (2.0 * subpixel_u - 1.0) * self.SUBPX_MAX).clamp(0.0, 1.0)

        # Wektory kierunkowy i normalny oraz trzy punkty kontrolne kwadratowej krzywej Beziera
        theta = (angle_u - 0.5) * math.pi
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        dir_vec = torch.stack([cos_t, sin_t], dim=-1)      # [B, 2]
        norm_vec = torch.stack([-sin_t, cos_t], dim=-1)    # [B, 2]

        half_span = self.L_MAX * length_u * dir_vec
        bend_offset = self.BEND_MAX * (
            (2.0 * bend_parallel_u - 1.0) * dir_vec
            + (2.0 * bend_perp_u - 1.0) * norm_vec
        )

        p0 = (center - half_span).clamp(0.0, 1.0)
        p1 = (center + bend_offset).clamp(0.0, 1.0)
        p2 = (center + half_span).clamp(0.0, 1.0)
        return torch.cat([p0, p1, p2, radii_u, rgba], dim=-1)  # [B, 12]

    @torch.no_grad()
    @torch.amp.autocast("cuda", enabled=False)
    def render_brush(self, stroke_geom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Renderuje maske krycia [B, 1, H, W] oraz opcjonalny relief impastu (dla brush_type='oil')."""
        geom = stroke_geom.float()
        batch_size = geom.shape[0]
        max_coord = float(IMAGE_SIZE - 1)

        # Punkty kontrolne w pikselach [B, 2] oraz promienie na koncach krzywej [B]
        p0 = geom[:, 0:2] * max_coord
        p1 = geom[:, 2:4] * max_coord
        p2 = geom[:, 4:6] * max_coord
        r0 = self.R_MIN * (self.R_RATIO ** geom[:, 6])
        r1 = self.R_MIN * (self.R_RATIO ** geom[:, 7])

        # Wyznaczenie punktow kwadratowej krzywej Beziera i jej szerokosci w punktach dyskretyzacji
        t = self.curve_t
        one_minus_t = 1.0 - t
        points = (
            (one_minus_t ** 2) * p0.unsqueeze(1)
            + 2.0 * one_minus_t * t * p1.unsqueeze(1)
            + (t ** 2) * p2.unsqueeze(1)
        )  # [B, num_segments + 1, 2]
        widths = (1.0 - self.curve_t_1d) * r0.unsqueeze(1) + self.curve_t_1d * r1.unsqueeze(1)

        # Odcinki lamanej A -> B (wektor V = B - A)
        seg_start = points[:, :-1]                     # [B, num_segments, 2]
        seg_vec = points[:, 1:] - seg_start            # [B, num_segments, 2]
        seg_len_sq = (seg_vec * seg_vec).sum(dim=-1).clamp_min(1e-6)
        start_sq = (seg_start * seg_start).sum(dim=-1)
        start_dot_vec = (seg_start * seg_vec).sum(dim=-1)

        # Rzut kazdego piksela siatki na kazdy odcinek lamanej: u in [0, 1]
        grid_dot_pts = torch.matmul(self.pixel_grid, points.transpose(1, 2))  # [B, H*W, num_segments + 1]
        grid_dot_a = grid_dot_pts[:, :, :-1]
        grid_dot_b = grid_dot_pts[:, :, 1:]
        ga_dot_vec = grid_dot_b - grid_dot_a - start_dot_vec.unsqueeze(1)
        proj_u = (ga_dot_vec / seg_len_sq.unsqueeze(1)).clamp(0.0, 1.0)

        # Odleglosc euklidesowa od najblizszego punktu na odcinku oraz interpolowany promien
        dist_sq = (
            self.pixel_grid_sq
            + start_sq.unsqueeze(1)
            - 2.0 * grid_dot_a
            - 2.0 * proj_u * ga_dot_vec
            + (proj_u ** 2) * seg_len_sq.unsqueeze(1)
        )
        dist = dist_sq.clamp_min(1e-8).sqrt()
        seg_width = widths[:, :-1].unsqueeze(1) + proj_u * (widths[:, 1:] - widths[:, :-1]).unsqueeze(1)
        sdf = dist - seg_width  # [B, H*W, num_segments]

        if self.brush_type == "smooth":
            min_sdf = sdf.min(dim=-1).values
            mask = ((self.softness - min_sdf) / (2.0 * self.softness)).clamp(0.0, 1.0)
            return mask.view(batch_size, 1, IMAGE_SIZE, IMAGE_SIZE), None

        # --- Nierozniczkowalny pedzel olejny: twardy argmin + wlosie + skok Heaviside'a + impasto ---
        best_sdf, best_seg = sdf.min(dim=-1)                                  # [B, H*W]
        seg_idx = best_seg.unsqueeze(-1)                                      # [B, H*W, 1]
        u_best = proj_u.gather(dim=-1, index=seg_idx).squeeze(-1)             # [B, H*W]
        w_best = seg_width.gather(dim=-1, index=seg_idx).squeeze(-1).clamp_min(0.25)

        # Wspolrzedne lokalne wzdluz krzywej (s_arc in [0, 1]) i w poprzek pedzla (v_lat in [-1, 1])
        s_arc = (best_seg.float() + u_best) / float(self.num_segments)
        seg_len = seg_len_sq.sqrt()
        normal_hat = torch.stack([-seg_vec[..., 1] / seg_len, seg_vec[..., 0] / seg_len], dim=-1)
        grid_dot_n = torch.matmul(self.pixel_grid, normal_hat.transpose(1, 2))
        start_dot_n = (seg_start * normal_hat).sum(dim=-1).unsqueeze(1)
        lat_dist = (grid_dot_n - start_dot_n).gather(dim=-1, index=seg_idx).squeeze(-1)
        v_lat = (lat_dist / w_best).clamp(-1.25, 1.25)

        # Deterministyczna faza wlosia i twardy prog suchego pedzla (Heaviside 0/1)
        phase = ((geom[:, 0] * 31.7 + geom[:, 1] * 53.3 + geom[:, 4] * 19.1) * 6.28318).unsqueeze(1)
        bristle_low = torch.sin(v_lat * 15.0 + phase)
        bristle_high = torch.sin(v_lat * 31.0 + phase * 1.7 + s_arc * 2.2)
        bristle = 0.56 + 0.28 * bristle_low + 0.16 * bristle_high

        edge_soft = ((self.softness * 0.85 - best_sdf) / (1.7 * self.softness)).clamp(0.0, 1.0)
        dry_thresh = 0.14 + 0.44 * (s_arc ** 2.4) + 0.24 * (v_lat.abs() ** 3.0)
        bristle_on = (bristle > dry_thresh).float()
        paint_load = (1.0 - 0.35 * (s_arc ** 2.0)) * (0.80 + 0.20 * (s_arc * 5.0).clamp(0.0, 1.0))

        mask_oil = (edge_soft * (0.20 + 0.80 * bristle_on) * (0.58 + 0.42 * bristle) * paint_load).clamp(0.0, 1.0)

        # Subtelny relief impastu na grzbietach wlosia (srednia po szerokosci ~ 0)
        light_proj = (normal_hat[..., 0] * -0.707 + normal_hat[..., 1] * -0.707).gather(dim=-1, index=best_seg)
        ridge = torch.cos(v_lat * 15.0 + phase) * 0.65 + torch.cos(v_lat * 31.0 + phase * 1.7 + s_arc * 2.2) * 0.35
        impasto = (0.045 * ridge * light_proj * edge_soft * bristle_on).view(batch_size, 1, IMAGE_SIZE, IMAGE_SIZE)

        return mask_oil.view(batch_size, 1, IMAGE_SIZE, IMAGE_SIZE), impasto

    @torch.no_grad()
    def render_mask(self, stroke_geom: torch.Tensor) -> torch.Tensor:
        """Zwraca sama maske krycia pedzla [B, 1, H, W]."""
        mask, _ = self.render_brush(stroke_geom)
        return mask

    def _compute_step_reward(self, current_mse: torch.Tensor) -> torch.Tensor:
        """Wyznacza nagrode wg wybranej strategii `self.reward_type` i aktualizuje potencjaly."""
        current_log_mse = (current_mse + self.MSE_EPS).log()

        if self.reward_type == "log_mse":
            reward = self._prev_log_mse - current_log_mse
        elif self.reward_type == "mse":
            reward = (self._prev_mse - current_mse) * 10.0
        elif self.reward_type == "log_mse_ssim":
            current_ssim = ssim(self.canvas, self.target)
            reward = (self._prev_log_mse - current_log_mse) + 2.0 * (current_ssim - self._prev_ssim)
            self._prev_ssim = current_ssim
        elif self.reward_type == "sparse":
            if self.done:
                reward = self._initial_log_mse - current_log_mse
            else:
                reward = torch.zeros_like(current_mse)
        else:
            raise ValueError(f"Nieznany reward_type={self.reward_type!r}")

        self._prev_mse = current_mse
        self._prev_log_mse = current_log_mse
        return reward

    def reset(self, target: torch.Tensor) -> torch.Tensor:
        """Inicjalizuje nowy epizod czystym plotnem i zwraca poczatkowa obserwacje [B, 10, 64, 64]."""
        if target.ndim != 4 or target.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Oczekiwano target o ksztalcie (B, 3, {IMAGE_SIZE}, {IMAGE_SIZE}), otrzymano {tuple(target.shape)}"
            )
        self.target = target.to(self.device).float()
        fill_value = 1.0 if self.init == "white" else 0.5
        self.canvas = torch.full_like(self.target, fill_value)

        init_mse = self.mse()
        init_log_mse = (init_mse + self.MSE_EPS).log()
        self._prev_mse = init_mse
        self._prev_log_mse = init_log_mse
        self._initial_log_mse = init_log_mse.clone()
        self._prev_ssim = ssim(self.canvas, self.target) if self.reward_type == "log_mse_ssim" else None

        self.current_step = 0
        self.done = False
        return self._build_current_obs()

    def mse(self) -> torch.Tensor:
        """Zwraca blad sredniokwadratowy MSE [B] miedzy aktualnym plotnem a celem."""
        if self.canvas is None or self.target is None:
            raise RuntimeError("Srodowisko nie zostalo zainicjalizowane - wywolaj reset().")
        return ((self.canvas - self.target) ** 2).mean(dim=(1, 2, 3))

    def select_and_broadcast_branches(self, chosen_indices: torch.Tensor, repeats: int) -> None:
        """Wybiera po jednej galezi na obraz i kopiuje jej stan do wszystkich rownoleglych galezi."""
        self.canvas = self.canvas[chosen_indices].repeat_interleave(repeats, dim=0)
        self._prev_mse = self._prev_mse[chosen_indices].repeat_interleave(repeats, dim=0)
        self._prev_log_mse = self._prev_log_mse[chosen_indices].repeat_interleave(repeats, dim=0)
        self._initial_log_mse = self._initial_log_mse[chosen_indices].repeat_interleave(repeats, dim=0)
        if self._prev_ssim is not None:
            self._prev_ssim = self._prev_ssim[chosen_indices].repeat_interleave(repeats, dim=0)

    @torch.no_grad()
    def step(
        self,
        pos_idx: torch.Tensor,
        action_unit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, dict[str, object]]:
        """Wykonuje krok MDP: naklada pociagniecie i zwraca (next_obs, reward, done, info)."""
        if self.canvas is None or self._prev_log_mse is None:
            raise RuntimeError("Wywolaj reset() przed pierwszym step().")
        if self.done:
            raise RuntimeError("Epizod zostal juz zakonczony (done=True) - wywolaj reset() przed kolejnym step().")

        was_clipped = False
        if self.validate_actions:
            was_clipped = self._validate_step_inputs(pos_idx, action_unit)

        stroke = self.decode(pos_idx, action_unit)
        stroke_geom = stroke[:, :8]
        stroke_rgb = stroke[:, 8:11].view(-1, 3, 1, 1)
        stroke_alpha = stroke[:, 11].view(-1, 1, 1, 1)

        brush_mask, impasto = self.render_brush(stroke_geom)
        alpha_mask = brush_mask * stroke_alpha
        paint_rgb = (stroke_rgb + impasto).clamp(0.0, 1.0) if impasto is not None else stroke_rgb
        self.canvas = self.canvas * (1.0 - alpha_mask) + paint_rgb * alpha_mask

        self.current_step += 1
        self.done = self.current_step >= self.num_strokes

        current_mse = self.mse()
        reward = self._compute_step_reward(current_mse)
        mean_radius = (self.R_MIN * (self.R_RATIO ** stroke[:, 6:8])).mean()
        next_obs = self._build_current_obs()
        info: dict[str, object] = {
            "mean_radius": mean_radius,
            "mse": current_mse,
            "step": self.current_step,
            "action_clipped": was_clipped,
        }
        return next_obs, reward, self.done, info
