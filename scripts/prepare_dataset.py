"""Skrypt przygotowujacy plik data/dataset_64.pt z podzialem 80/10/10 (train/val/test).

Przyklad:
  python scripts/prepare_dataset.py --from_dir path/to/images --out data/dataset_64.pt
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_SIZE = 64
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _load_images_from_dir(root_dir: str, max_images: int | None, seed: int) -> torch.Tensor:
    """Wczytuje obrazy z katalogu, przycina centralnie do kwadratu i skaluje do 64x64."""
    paths: list[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(VALID_EXTS):
                paths.append(os.path.join(dirpath, fname))

    if not paths:
        raise FileNotFoundError(f"Nie znaleziono zadnych obrazow w katalogu: {root_dir}")

    # Deterministyczna kolejnosc niezalezna od systemu plikow przed przetasowaniem
    paths.sort()
    rng = random.Random(seed)
    rng.shuffle(paths)
    if max_images is not None:
        paths = paths[:max_images]

    tensors: list[torch.Tensor] = []
    for img_path in paths:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            side = min(w, h)
            im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
            im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

    return torch.stack(tensors, dim=0)


def split_dataset(
    images: torch.Tensor,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dzieli zbior na rozlaczne czesci (train, val, test) wg zadanych proporcji."""
    if not (0.0 < val_ratio < 1.0 and 0.0 < test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError(f"Niepoprawne proporcje: val_ratio={val_ratio}, test_ratio={test_ratio}")

    total = images.shape[0]
    n_val = max(1, int(round(total * val_ratio)))
    n_test = max(1, int(round(total * test_ratio)))
    n_train = total - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Za malo obrazow ({total}) na podzial train/val/test.")

    train_imgs = images[:n_train]
    val_imgs = images[n_train : n_train + n_val]
    test_imgs = images[n_train + n_val :]
    return train_imgs, val_imgs, test_imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Przygotowanie zbioru dataset_64.pt (80/10/10)")
    parser.add_argument("--from_dir", type=str, required=True, help="Sciezka do katalogu z obrazami .jpg/.png")
    parser.add_argument("--val_ratio", type=float, default=0.10, help="Udzial zbioru walidacyjnego (domyslnie 0.10)")
    parser.add_argument("--test_ratio", type=float, default=0.10, help="Udzial zbioru testowego (domyslnie 0.10)")
    parser.add_argument("--max_images", type=int, default=None, help="Opcjonalny limit liczby obrazow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/dataset_64.pt")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_imgs = _load_images_from_dir(args.from_dir, max_images=args.max_images, seed=args.seed)

    train_imgs, val_imgs, test_imgs = split_dataset(all_imgs, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    torch.save({"train": train_imgs, "val": val_imgs, "test": test_imgs}, args.out)
    print(
        f"Zapisano {args.out}: "
        f"train={tuple(train_imgs.shape)}, val={tuple(val_imgs.shape)}, test={tuple(test_imgs.shape)}"
    )


if __name__ == "__main__":
    main()
