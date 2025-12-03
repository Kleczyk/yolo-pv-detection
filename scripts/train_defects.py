#!/usr/bin/env python3
"""
Trening modelu detekcji uszkodzeń/hotspots PV.

Użycie:
    uv run python scripts/train_defects.py
    uv run python scripts/train_defects.py --epochs 150 --model yolov8s.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Trening detekcji uszkodzeń PV')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='Model bazowy (yolov8n.pt, yolov8s.pt, ...)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Liczba epok')
    parser.add_argument('--batch', type=int, default=16,
                        help='Rozmiar batcha')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie (0, cpu)')
    args = parser.parse_args()

    # Ścieżki względem katalogu projektu
    project_dir = Path(__file__).parent.parent
    config_path = project_dir / 'configs' / 'data_defects.yaml'
    runs_path = project_dir / 'runs' / 'detect'

    print("=" * 60)
    print("🔆 YOLO PV - Detekcja uszkodzeń/hotspots")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Config: {config_path}")
    print(f"Epoki: {args.epochs}")
    print(f"Batch: {args.batch}")
    print("=" * 60)

    # Załaduj model detekcji
    model = YOLO(args.model)

    # Trenuj
    results = model.train(
        data=str(config_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_path),
        name='defects',
        exist_ok=True,
        plots=True,
    )

    print("\n" + "=" * 60)
    print("✅ Trening zakończony!")
    print(f"📦 Model: {runs_path}/defects/weights/best.pt")
    print("=" * 60)

    return results


if __name__ == '__main__':
    main()
