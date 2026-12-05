from __future__ import annotations

# Stale przestrzeni obserwacji i akcji
IMAGE_SIZE = 64
RAW_OBS_CHANNELS = 9                  # canvas(3) + target(3) + diff(3)
OBS_CHANNELS = RAW_OBS_CHANNELS + 1   # + step_fraction(1)
ACTION_DIM = 12                       # 12 parametrow ciaglych pociagniecia (8 geom + 4 RGBA)

# Dozwolone warianty srodowiska
REWARD_TYPES = ("log_mse", "mse", "log_mse_ssim", "sparse")
BRUSH_TYPES = ("smooth", "oil")

# Wszystkie 6 permutacji kanalow RGB uzywanych w augmentacji danych
RGB_PERMUTATIONS = (
    (0, 1, 2), (0, 2, 1),
    (1, 0, 2), (1, 2, 0),
    (2, 0, 1), (2, 1, 0),
)

# Domyslne ustawienia srodowiska i sciezek
DEFAULT_DATASET = "data/dataset_64.pt"
DEFAULT_STROKES = 160
DEFAULT_INIT = "white"
DEFAULT_REWARD_TYPE = "log_mse"
DEFAULT_BRUSH_TYPE = "smooth"
