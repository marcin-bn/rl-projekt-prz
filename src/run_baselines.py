"""Skrypt uruchamiajacy i zapisujacy wyniki agentow bazowych (RandomAgent, HeuristicAgent).

Uruchomienie:
  python -u src/run_baselines.py --split test --brush_type smooth --out results/baselines_smooth
  python -u -m src.run_baselines --split test --brush_type oil --out results/baselines_oil
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = os.path.basename(os.path.dirname(os.path.abspath(__file__)))

from .baselines import HeuristicAgent, RandomAgent
from .config import (
    BRUSH_TYPES,
    DEFAULT_BRUSH_TYPE,
    DEFAULT_DATASET,
    DEFAULT_INIT,
    DEFAULT_REWARD_TYPE,
    DEFAULT_STROKES,
    REWARD_TYPES,
)
from .data import load_dataset
from .evaluation import EvalMetrics, evaluate


def run_baselines(
    dataset_path: str,
    split: str,
    num_strokes: int,
    init: str,
    seed: int,
    output_dir: str,
    reward_type: str = DEFAULT_REWARD_TYPE,
    brush_type: str = DEFAULT_BRUSH_TYPE,
    batch_size: int = 64,
) -> dict[str, EvalMetrics]:
    """Ewaluuje agentow bazowych na wybranym podzbiorze (val/test) i zapisuje PNG, CSV, JSON."""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_images, test_images = load_dataset(dataset_path, device)
    eval_images = test_images if split == "test" else val_images

    agents = {
        "random": RandomAgent(seed=seed),
        "heuristic": HeuristicAgent(seed=seed),
    }

    results: dict[str, EvalMetrics] = {}
    summary_rows: list[dict[str, object]] = []
    json_payload: dict[str, object] = {
        "dataset": dataset_path,
        "split": split,
        "num_eval_images": int(eval_images.shape[0]),
        "num_strokes": num_strokes,
        "init": init,
        "reward_type": reward_type,
        "brush_type": brush_type,
        "seed": seed,
        "agents": {},
    }

    print(
        f"[Baselines] dev={device} | split={split} ({eval_images.shape[0]} img) | strokes={num_strokes} | "
        f"init={init} | reward={reward_type} | brush={brush_type} | seed={seed}"
    )
    for name, agent in agents.items():
        grid_path = os.path.join(output_dir, f"{name}_{split}.png")
        metrics = evaluate(
            agent=agent,
            targets=eval_images,
            num_strokes=num_strokes,
            device=device,
            output_path=grid_path,
            init=init,
            amp_dtype=torch.float32,
            use_amp=False,
            reward_type=reward_type,
            brush_type=brush_type,
            batch_size=batch_size,
        )
        results[name] = metrics
        row = {
            "agent": name,
            "psnr_db": round(metrics.psnr, 4),
            "psnr_std": round(metrics.psnr_std, 4),
            "ssim": round(metrics.ssim, 4),
            "ssim_std": round(metrics.ssim_std, 4),
            "mse": round(metrics.mse, 6),
            "mean_return": round(metrics.mean_return, 4),
            "return_std": round(metrics.return_std, 4),
            "radius_early": round(metrics.radius_early, 4),
            "radius_late": round(metrics.radius_late, 4),
        }
        summary_rows.append(row)
        json_payload["agents"][name] = {
            **row,
            "per_image_psnr": [round(val, 4) for val in metrics.per_image_psnr],
        }
        print(
            f"  {name:10s} | PSNR={metrics.psnr:6.2f}±{metrics.psnr_std:.2f} dB | "
            f"SSIM={metrics.ssim:.3f}±{metrics.ssim_std:.3f} | MSE={metrics.mse:.5f} | "
            f"ret={metrics.mean_return:.2f}±{metrics.return_std:.2f} | "
            f"r {metrics.radius_early:.2f}->{metrics.radius_late:.2f}"
        )

    csv_path = os.path.join(output_dir, "baseline_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = os.path.join(output_dir, "baseline_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    print(f"Zapisano wyniki bazowe w: {output_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ewaluacja agentow bazowych (RandomAgent, HeuristicAgent)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--strokes", type=int, default=DEFAULT_STROKES)
    parser.add_argument("--init", choices=["white", "gray"], default=DEFAULT_INIT)
    parser.add_argument("--reward_type", choices=list(REWARD_TYPES), default=DEFAULT_REWARD_TYPE)
    parser.add_argument("--brush_type", choices=list(BRUSH_TYPES), default=DEFAULT_BRUSH_TYPE)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/baselines_smooth")
    args = parser.parse_args()
    run_baselines(
        dataset_path=args.dataset,
        split=args.split,
        num_strokes=args.strokes,
        init=args.init,
        seed=args.seed,
        output_dir=args.out,
        reward_type=args.reward_type,
        brush_type=args.brush_type,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
