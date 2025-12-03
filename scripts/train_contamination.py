#!/usr/bin/env python3
"""
Trening modelu klasyfikacji zanieczyszczeń PV.

Klasy: czyste, naturalne, odchody, piasek, popiol

Użycie:
    uv run python scripts/train_contamination.py
    uv run python scripts/train_contamination.py --epochs 100 --batch 16
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Trening klasyfikacji zanieczyszczeń PV')
    parser.add_argument('--model', type=str, default='yolov8n-cls.pt',
                        help='Model bazowy (yolov8n-cls.pt, yolov8s-cls.pt, ...)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Liczba epok')
    parser.add_argument('--batch', type=int, default=32,
                        help='Rozmiar batcha')
    parser.add_argument('--imgsz', type=int, default=224,
                        help='Rozmiar obrazu')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie (0, cpu)')
    args = parser.parse_args()

    # Ścieżki względem katalogu projektu
    project_dir = Path(__file__).parent.parent
    data_path = project_dir / 'dataset_contamination'
    runs_path = project_dir / 'runs' / 'classify'

    print("=" * 60)
    print("🔆 YOLO PV - Klasyfikacja zanieczyszczeń")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Dataset: {data_path}")
    print(f"Epoki: {args.epochs}")
    print(f"Batch: {args.batch}")
    print("=" * 60)

    # Załaduj model klasyfikacji
    model = YOLO(args.model)

    # Trenuj
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_path),
        name='contamination',
        exist_ok=True,
        plots=True,
    )

    print("\n" + "=" * 60)
    print("✅ Trening zakończony!")
    print(f"📦 Model: {runs_path}/contamination/weights/best.pt")
    print("=" * 60)

    return results


if __name__ == '__main__':
    main()
