"""Testy srodowiska PaintEnv, agentow bazowych, ewaluacji i podzialu danych.

Uruchomienie:
  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.prepare_dataset import split_dataset
from src.baselines import HeuristicAgent, RandomAgent
from src.config import ACTION_DIM, IMAGE_SIZE, OBS_CHANNELS
from src.env import PaintEnv
from src.evaluation import evaluate

CPU = torch.device("cpu")
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
CENTER_PIXEL = IMAGE_SIZE * (IMAGE_SIZE // 2) + (IMAGE_SIZE // 2)
LAST_PIXEL = IMAGE_SIZE * IMAGE_SIZE - 1


def solid_image(color: tuple[float, float, float], batch_size: int = 1) -> torch.Tensor:
    rgb = torch.tensor(color, dtype=torch.float32, device=CPU).view(1, 3, 1, 1)
    return rgb.expand(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE).clone()


class Stroke:
    def __init__(self, batch_size: int = 1):
        self._pos = torch.full((batch_size,), CENTER_PIXEL, dtype=torch.long, device=CPU)
        self._act = torch.full((batch_size, ACTION_DIM), 0.5, dtype=torch.float32, device=CPU)

    def at(self, pixel: int) -> Stroke:
        self._pos.fill_(pixel)
        return self

    def color(self, rgb: tuple[float, float, float]) -> Stroke:
        self._act[:, 8:11] = torch.tensor(rgb, dtype=torch.float32, device=CPU)
        return self

    def radius(self, value: float) -> Stroke:
        self._act[:, 4:6] = value
        return self

    def length(self, value: float) -> Stroke:
        self._act[:, 1] = value
        return self

    def alpha(self, value: float) -> Stroke:
        self._act[:, 11] = value
        return self

    def raw_values(self, value: float) -> Stroke:
        self._act.fill_(value)
        return self

    def build(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._pos.clone(), self._act.clone()


class TestPaintEnv(unittest.TestCase):
    def test_should_return_initial_canvas_and_zero_progress_when_reset(self) -> None:
        # Given
        target = solid_image(BLACK)
        env = PaintEnv(num_strokes=5, device=CPU, init="white")

        # When
        obs = env.reset(target)

        # Then
        canvas_from_obs = obs[:, 0:3]
        progress_from_obs = obs[:, -1]
        self.assertEqual(obs.shape, (1, OBS_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
        self.assertTrue(torch.allclose(canvas_from_obs, solid_image(WHITE)))
        self.assertTrue(torch.allclose(progress_from_obs, torch.zeros_like(progress_from_obs)))

    def test_should_give_positive_reward_when_stroke_moves_canvas_closer_to_target(self) -> None:
        # Given
        target = solid_image(BLACK)
        pos, action = Stroke().color(BLACK).radius(1.0).alpha(1.0).build()

        for reward_type in ("log_mse", "mse", "log_mse_ssim"):
            with self.subTest(reward_type=reward_type):
                env = PaintEnv(num_strokes=4, device=CPU, init="white", reward_type=reward_type)
                env.reset(target)

                # When
                next_obs, reward, done, _ = env.step(pos, action)

                # Then
                self.assertFalse(done)
                self.assertGreater(reward.item(), 0.0)
                self.assertAlmostEqual(next_obs[0, -1, 0, 0].item(), 1.0 / 4.0, places=6)

    def test_should_leave_canvas_unchanged_and_give_zero_reward_when_stroke_is_transparent(self) -> None:
        # Given
        target = solid_image(BLACK)
        pos, action = Stroke().color(BLACK).radius(1.0).alpha(0.0).build()

        for brush_type in ("smooth", "oil"):
            with self.subTest(brush_type=brush_type):
                env = PaintEnv(num_strokes=3, device=CPU, init="white", brush_type=brush_type)
                initial_obs = env.reset(target)

                # When
                next_obs, reward, _, _ = env.step(pos, action)

                # Then
                self.assertTrue(torch.allclose(next_obs[:, 0:3], initial_obs[:, 0:3]))
                self.assertAlmostEqual(reward.item(), 0.0, places=6)

    def test_should_give_reward_only_on_final_step_when_reward_is_sparse(self) -> None:
        # Given
        target = solid_image(BLACK)
        env = PaintEnv(num_strokes=3, device=CPU, init="white", reward_type="sparse")
        env.reset(target)
        pos, action = Stroke().color(BLACK).radius(1.0).alpha(1.0).build()

        # When
        rewards = [env.step(pos, action)[1].item() for _ in range(3)]

        # Then
        self.assertEqual(rewards[:2], [0.0, 0.0])
        self.assertGreater(rewards[2], 0.0)

    def test_should_render_distinct_valid_canvas_when_oil_brush_is_used(self) -> None:
        # Given
        target = solid_image(BLACK)
        pos, action = Stroke().color(BLACK).radius(1.0).alpha(1.0).build()
        env_smooth = PaintEnv(num_strokes=3, device=CPU, init="white", brush_type="smooth")
        env_oil = PaintEnv(num_strokes=3, device=CPU, init="white", brush_type="oil")
        env_smooth.reset(target)
        env_oil.reset(target)

        # When
        obs_smooth, _, _, _ = env_smooth.step(pos, action)
        obs_oil, reward_oil, _, _ = env_oil.step(pos, action)

        # Then
        canvas_oil = obs_oil[:, 0:3]
        self.assertGreater(reward_oil.item(), 0.0)
        self.assertTrue((canvas_oil >= 0.0).all() and (canvas_oil <= 1.0).all())
        self.assertFalse(torch.allclose(canvas_oil, obs_smooth[:, 0:3]))

    def test_should_end_episode_at_stroke_limit_and_replay_identically_after_reset(self) -> None:
        # Given
        target = solid_image(BLACK)
        env = PaintEnv(num_strokes=2, device=CPU, init="white")
        pos, action = Stroke().color(BLACK).alpha(1.0).build()

        with self.assertRaises(RuntimeError):
            env.step(pos, action)

        # When
        env.reset(target)
        _, _, done_step_1, _ = env.step(pos, action)
        obs_run_1, reward_run_1, done_step_2, _ = env.step(pos, action)

        # Then
        self.assertFalse(done_step_1)
        self.assertTrue(done_step_2)
        with self.assertRaises(RuntimeError):
            env.step(pos, action)

        # When: ponowne uruchomienie tego samego epizodu po reset()
        env.reset(target)
        env.step(pos, action)
        obs_run_2, reward_run_2, _, _ = env.step(pos, action)

        # Then
        self.assertTrue(torch.allclose(obs_run_1, obs_run_2))
        self.assertTrue(torch.allclose(reward_run_1, reward_run_2))

    def test_should_reject_invalid_actions_when_validation_is_enabled(self) -> None:
        # Given
        env = PaintEnv(num_strokes=3, device=CPU, validate_actions=True)
        env.reset(solid_image(BLACK))
        valid_pos, valid_act = Stroke().build()

        nan_act = valid_act.clone()
        nan_act[0, 0] = float("nan")
        inf_act = valid_act.clone()
        inf_act[0, 0] = float("inf")

        invalid_cases = [
            ("negative_pixel", torch.tensor([-1]), valid_act),
            ("pixel_past_canvas", torch.tensor([IMAGE_SIZE * IMAGE_SIZE]), valid_act),
            ("float_pixel", torch.tensor([10.5]), valid_act),
            ("nan_action", valid_pos, nan_act),
            ("inf_action", valid_pos, inf_act),
            ("wrong_action_size", valid_pos, torch.zeros((1, ACTION_DIM - 1))),
        ]

        # When / Then
        for case_name, bad_pos, bad_act in invalid_cases:
            with self.subTest(case=case_name):
                with self.assertRaises(ValueError):
                    env.step(bad_pos, bad_act)

    def test_should_stay_finite_and_in_bounds_when_boundary_strokes_are_applied(self) -> None:
        # Given
        boundary_cases = [
            ("top_left_underflow", Stroke().at(0).raw_values(-5.0).build()),
            ("bottom_right_overflow", Stroke().at(LAST_PIXEL).raw_values(5.0).build()),
            ("zero_length_min_radius", Stroke().at(0).length(0.0).radius(0.0).build()),
        ]

        for case_name, (pos, action) in boundary_cases:
            with self.subTest(case=case_name):
                env = PaintEnv(num_strokes=2, device=CPU, validate_actions=True)
                env.reset(solid_image(BLACK))

                # When
                next_obs, reward, _, _ = env.step(pos, action)

                # Then
                canvas = next_obs[:, 0:3]
                self.assertTrue(torch.isfinite(next_obs).all())
                self.assertTrue(torch.isfinite(reward).all())
                self.assertTrue((canvas >= 0.0).all() and (canvas <= 1.0).all())


class TestBaselineAgents(unittest.TestCase):
    def test_should_outperform_random_agent_when_heuristic_agent_paints_target(self) -> None:
        # Given
        target = solid_image(BLACK)
        target[:, 1, IMAGE_SIZE // 2 :, :] = 0.8

        # When
        metrics_random = evaluate(
            RandomAgent(seed=0),
            target,
            num_strokes=30,
            device=CPU,
            output_path=None,
            init="white",
            amp_dtype=torch.float32,
            use_amp=False,
        )
        metrics_heuristic = evaluate(
            HeuristicAgent(seed=0),
            target,
            num_strokes=30,
            device=CPU,
            output_path=None,
            init="white",
            amp_dtype=torch.float32,
            use_amp=False,
        )

        # Then
        self.assertGreater(metrics_heuristic.psnr, metrics_random.psnr)


class TestEvaluationAndDatasetSplit(unittest.TestCase):
    def test_should_split_dataset_into_80_10_10_counts_when_ratios_given(self) -> None:
        # Given
        images = torch.zeros((100, 3, IMAGE_SIZE, IMAGE_SIZE))

        # When
        train_imgs, val_imgs, test_imgs = split_dataset(images, val_ratio=0.10, test_ratio=0.10)

        # Then
        self.assertEqual((train_imgs.shape[0], val_imgs.shape[0], test_imgs.shape[0]), (80, 10, 10))

    def test_should_produce_identical_metrics_when_evaluated_in_uneven_batches(self) -> None:
        # Given: 5 obrazow nie dzieli sie rowno przez batch_size=2
        gen = torch.Generator(device="cpu").manual_seed(7)
        targets = torch.rand((5, 3, IMAGE_SIZE, IMAGE_SIZE), generator=gen, device=CPU)
        agent = HeuristicAgent()

        # When
        single_batch = evaluate(
            agent, targets, num_strokes=4, device=CPU,
            output_path=None, init="white", amp_dtype=torch.float32, use_amp=False, batch_size=5,
        )
        uneven_batches = evaluate(
            agent, targets, num_strokes=4, device=CPU,
            output_path=None, init="white", amp_dtype=torch.float32, use_amp=False, batch_size=2,
        )

        # Then
        expected_mean_psnr = sum(uneven_batches.per_image_psnr) / 5.0
        self.assertAlmostEqual(single_batch.mse, uneven_batches.mse, places=6)
        self.assertAlmostEqual(single_batch.psnr, uneven_batches.psnr, places=6)
        self.assertAlmostEqual(single_batch.psnr, expected_mean_psnr, places=6)
        self.assertAlmostEqual(single_batch.ssim, uneven_batches.ssim, places=6)
        self.assertAlmostEqual(single_batch.ssim_std, uneven_batches.ssim_std, places=6)
        self.assertAlmostEqual(single_batch.mean_return, uneven_batches.mean_return, places=6)
        self.assertAlmostEqual(single_batch.return_std, uneven_batches.return_std, places=6)


if __name__ == "__main__":
    unittest.main()
