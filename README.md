# 🔆 YOLO PV Detection

Modele YOLO do detekcji i klasyfikacji paneli fotowoltaicznych:

1. **Model klasyfikacji zanieczyszczeń** - rozpoznawanie stanu powierzchni paneli (czyste, naturalne, odchody, piasek, popiół)
2. **Model detekcji uszkodzeń** - wykrywanie hotspots i defektów na panelach PV

## 📁 Struktura projektu

```
yolo_pv_detection/
├── configs/                    # Konfiguracje datasetów
│   ├── data_contamination.yaml
│   └── data_defects.yaml
├── dataset_contamination/      # Dataset klasyfikacji (pobierz osobno)
├── dataset_defects/            # Dataset detekcji (pobierz osobno)
├── models/                     # Foldery na modele
├── runs/                       # Wyniki treningu
├── scripts/
│   ├── train_contamination.py  # Trening klasyfikacji
│   ├── train_defects.py        # Trening detekcji
│   ├── predict.py              # Predykcja
│   ├── validate.py             # Walidacja
│   ├── export.py               # Eksport modelu
│   └── sync_data.sh            # Synchronizacja danych SSH
├── pyproject.toml              # Konfiguracja projektu (uv)
└── README.md
```

## 🚀 Szybki start

### 1. Wymagania

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) - szybki menedżer pakietów Python
- GPU NVIDIA (opcjonalnie, ale zalecane)

### 2. Instalacja uv

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# lub przez pip
pip install uv
```

### 3. Klonowanie i instalacja

```bash
# Klonuj repozytorium
git clone https://github.com/YOUR_USERNAME/yolo-pv-detection.git
cd yolo-pv-detection

# Zainstaluj zależności (uv automatycznie utworzy .venv)
uv sync
```

### 4. Pobieranie danych

Dane nie są w repozytorium. Pobierz je z serwera:

```bash
# Skonfiguruj dostęp do serwera
export PV_SERVER="user@your-server.com"
export PV_REMOTE_PATH="/path/to/pv_data"

# Pobierz dane
chmod +x scripts/sync_data.sh
./scripts/sync_data.sh download
```

Lub skopiuj ręcznie przez SCP:
```bash
scp -r user@server:/path/to/dataset_contamination ./
scp -r user@server:/path/to/dataset_defects ./
```

### 5. Trening

```bash
# Klasyfikacja zanieczyszczeń (5 klas)
uv run python scripts/train_contamination.py --epochs 50

# Detekcja uszkodzeń/hotspots
uv run python scripts/train_defects.py --epochs 100

# Z większym modelem (lepsza dokładność, wolniejszy)
uv run python scripts/train_contamination.py --model yolov8s-cls.pt --epochs 100
```

### 6. Predykcja

```bash
# Na zdjęciu
uv run python scripts/predict.py --source image.jpg

# Na folderze
uv run python scripts/predict.py --source folder/

# Na kamerze
uv run python scripts/predict.py --source 0 --show
```

## 🖥️ Uruchomienie na serwerze (bez GUI)

### Połączenie SSH

```bash
ssh user@server
cd /path/to/yolo-pv-detection
```

### Instalacja na serwerze

```bash
# Zainstaluj uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # lub ~/.zshrc

# Zainstaluj projekt
uv sync

# Sprawdź GPU
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Trening na serwerze (w tle)

```bash
# Użyj screen lub tmux aby trening działał po rozłączeniu
screen -S training

# Uruchom trening
uv run python scripts/train_contamination.py --epochs 100

# Odłącz się: Ctrl+A, D
# Podłącz ponownie: screen -r training
```

Lub z nohup:
```bash
nohup uv run python scripts/train_contamination.py --epochs 100 > training.log 2>&1 &
tail -f training.log  # podgląd logów
```

### Monitoring treningu

```bash
# Sprawdź postęp
tail -f runs/classify/contamination/results.csv

# Sprawdź użycie GPU
nvidia-smi -l 1
```

## 📊 Datasety

### Model 1: Klasyfikacja zanieczyszczeń

| Klasa | Opis | Przykłady |
|-------|------|-----------|
| czyste | Panel bez zanieczyszczeń | 11 |
| naturalne | Naturalne zabrudzenia | 22 |
| odchody | Odchody ptaków | 53 |
| piasek | Piasek/kurz | 57 |
| popiol | Popiół | 10 |

Struktura:
```
dataset_contamination/
├── train/
│   ├── czyste/
│   ├── naturalne/
│   ├── odchody/
│   ├── piasek/
│   └── popiol/
├── val/
└── test/
```

### Model 2: Detekcja uszkodzeń

- **Klasa**: hotspot (uszkodzenie/hotspot na panelu)
- **Format**: YOLO (class x_center y_center width height)
- **Train**: 623 obrazów
- **Val**: 55 obrazów
- **Test**: 55 obrazów

## 🔧 Komendy pomocnicze

```bash
# Weryfikacja datasetu
uv run python scripts/prepare_dataset.py --action verify

# Eksport modelu do ONNX
uv run python scripts/export.py --format onnx

# Walidacja wytrenowanego modelu
uv run python scripts/validate.py --model runs/classify/contamination/weights/best.pt
```

## 📤 Synchronizacja danych (SSH)

### Konfiguracja

Ustaw zmienne środowiskowe w `~/.bashrc` lub `~/.zshrc`:

```bash
export PV_SERVER="user@your-server.com"
export PV_REMOTE_PATH="/home/user/pv_detection_data"
```

### Użycie

```bash
# Wyślij dane na serwer
./scripts/sync_data.sh upload

# Pobierz dane z serwera
./scripts/sync_data.sh download

# Sprawdź co jest na serwerze
./scripts/sync_data.sh status
```

## 🏷️ Modele bazowe YOLO

### Klasyfikacja (YOLOv8-cls)

| Model | Rozmiar | Top-1 Acc | 
|-------|---------|-----------|
| yolov8n-cls.pt | 5.4 MB | ★★☆ |
| yolov8s-cls.pt | 12 MB | ★★★ |
| yolov8m-cls.pt | 38 MB | ★★★ |

### Detekcja (YOLOv8)

| Model | Rozmiar | mAP | 
|-------|---------|-----|
| yolov8n.pt | 6 MB | ★★☆ |
| yolov8s.pt | 22 MB | ★★★ |
| yolov8m.pt | 52 MB | ★★★ |

## 📝 Licencja

MIT License

## 🤝 Autorzy

- Dataset: dane z farm PV, zdjęcia dronowe
- Model: YOLOv8 (Ultralytics)
