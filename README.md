## Sekwencyjne malowanie obrazów z wykorzystaniem uczenia się ze wzmocnieniem

Projekt zakłada opracowanie systemu uczącego się sekwencyjnego odtwarzania zadanego obrazu referencyjnego o rozdzielczości 64 × 64 pikseli na początkowo pustym płótnie przy użyciu ustalonej liczby pociągnięć pędzla. Pojedyncze pociągnięcie modelowane jest jako półprzezroczysta krzywa Béziera drugiego stopnia o określonym położeniu, grubości, barwie oraz miękkości krawędzi (z opcją gładkiego pędzla `smooth` oraz nieróżniczkowalnego pędzla olejnego `oil`).

---

### Struktura projektu (Etap E2)

```text
rl-projekt-prz/
├── src/
│   ├── config.py           # stałe środowiska i parametry domyślne
│   ├── data.py             # ładowanie zbioru train/val/test i augmentacja
│   ├── metrics.py          # metryki jakości obrazu (PSNR, SSIM)
│   ├── env.py              # zwektoryzowane środowisko black-box PaintEnv
│   ├── baselines.py        # agenci bazowi: RandomAgent, HeuristicAgent
│   ├── evaluation.py       # ewaluacja deterministyczna w batchach i zapis siatek PNG
│   └── run_baselines.py    # uruchamianie i zapis wyników agentów bazowych
├── scripts/
│   └── prepare_dataset.py  # podział 80/10/10 (train/val/test) do data/dataset_64.pt
├── tests/
│   └── test_env.py         # testy jednostkowe i przypadków brzegowych PaintEnv + baseline'ów
├── results/
│   ├── baselines_smooth/   # zapisane wyniki agentów bazowych na zbiorze test (pędzel smooth)
│   └── baselines_oil/      # zapisane wyniki agentów bazowych na zbiorze test (pędzel oil)
├── report/                 # raport projektowy
├── requirements.txt
└── README.md
```

---

### Instalacja i uruchomienie od zera

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

#### 1. Testy środowiska, podziału danych i przypadków brzegowych
```bash
python -m unittest discover -s tests -v
```

#### 2. Przygotowanie danych (`data/dataset_64.pt`, podział 80% `train` / 10% `val` / 10% `test`)
Ze względu na rozmiar (~200 MB) pełny zbiór obrazów nie jest przechowywany w repozytorium. W projekcie wykorzystano publiczny zbiór **Landscape Pictures** (4319 zdjęć krajobrazów -> podział 3455 / 432 / 432) dostępny na Kaggle: https://www.kaggle.com/datasets/arnaud58/landscape-pictures

Po pobraniu i rozpakowaniu archiwum (lub dla dowolnego własnego katalogu obrazów `.jpg` / `.png`) należy wygenerować plik `data/dataset_64.pt`:

```bash
python scripts/prepare_dataset.py --from_dir sciezka/do/zdjec --seed 0 --out data/dataset_64.pt
```

#### 3. Uruchomienie agentów bazowych (`RandomAgent` i `HeuristicAgent`)
```bash
# Gładki pędzel (smooth, zbiór test):
python -u src/run_baselines.py --dataset data/dataset_64.pt --split test --brush_type smooth --seed 0 --out results/baselines_smooth

# Pędzel olejny z fakturą włosia (oil, zbiór test):
python -u src/run_baselines.py --dataset data/dataset_64.pt --split test --brush_type oil --seed 0 --out results/baselines_oil
```

Wyniki zapisywane są w katalogu `--out` jako `baseline_summary.csv`, `baseline_summary.json` oraz siatki porównawcze pierwszych 16 obrazów (`random_test.png`, `heuristic_test.png`).
