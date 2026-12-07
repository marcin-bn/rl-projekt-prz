"""Ladowanie zbioru obrazow (train/val/test) oraz prosta augmentacja danych treningowych."""
from __future__ import annotations

import os
import torch

from .config import DEFAULT_DATASET, IMAGE_SIZE, RGB_PERMUTATIONS


def resolve_dataset_path(path: str) -> str:
    """Wyszukuje plik datasetu pod wskazana lub domyslna sciezka wzgledna."""
    candidates = (
        path,
        DEFAULT_DATASET,
        os.path.join("..", DEFAULT_DATASET),
    )
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Nie znaleziono datasetu: {path}. "
        "Uruchom: python scripts/prepare_dataset.py --from_dir sciezka/do/zdjec --out data/dataset_64.pt"
    )


def load_dataset(path: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Laduje tensory (train_images, val_images, test_images) w formacie [N, 3, H, W]."""
    dataset = torch.load(resolve_dataset_path(path), map_location=device, weights_only=True)
    missing = [key for key in ("train", "val", "test") if key not in dataset]
    if missing:
        raise KeyError(
            f"Plik datasetu nie zawiera wymaganych podzialow {missing}. "
            "Wygeneruj nowy podzial 80/10/10 skryptem scripts/prepare_dataset.py."
        )
    train_images = dataset["train"].to(device).float()
    val_images = dataset["val"].to(device).float()
    test_images = dataset["test"].to(device).float()
    return train_images, val_images, test_images


def make_rgb_perm_table(device: torch.device) -> torch.Tensor:
    """Tworzy tablice [6, 3] z permutacjami kanalow RGB na wskazanym urzadzeniu."""
    return torch.tensor(RGB_PERMUTATIONS, dtype=torch.long, device=device)


def sample_augmented_batch(
    train_images: torch.Tensor,
    batch_size: int,
    rgb_perm_table: torch.Tensor,
) -> torch.Tensor:
    """Losuje batch obrazow [B, 3, H, W] i stosuje odbicie poziome oraz permutacje RGB."""
    device = train_images.device
    num_available = train_images.shape[0]

    # 1. Losowy podzbior obrazow bez zwracania
    indices = torch.randperm(num_available, device=device)[:batch_size]
    images = train_images[indices]  # [B, 3, H, W]

    # 2. Losowe odbicie lustrzane w poziomie (50% szans)
    should_flip = torch.rand(batch_size, 1, 1, 1, device=device) < 0.5
    images = torch.where(should_flip, torch.flip(images, dims=[-1]), images)

    # 3. Losowa permutacja kanalow RGB (6 mozliwosci)
    perm_ids = torch.randint(0, len(RGB_PERMUTATIONS), (batch_size,), device=device)
    channel_order = rgb_perm_table[perm_ids].view(batch_size, 3, 1, 1)
    channel_order = channel_order.expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)
    return images.gather(dim=1, index=channel_order)
