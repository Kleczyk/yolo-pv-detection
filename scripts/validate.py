#!/usr/bin/env python3
"""
Skrypt do walidacji wytrenowanego modelu YOLO.

Użycie:
    python validate.py --model ../models/trained/pv_detection_best.pt
    python validate.py --model ../runs/train/pv_detection/weights/best.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Walidacja modelu YOLO do detekcji PV')
    
    parser.add_argument('--model', type=str, 
                        default='../models/trained/pv_detection_best.pt',
                        help='Ścieżka do wytrenowanego modelu')
    parser.add_argument('--data', type=str, default='../configs/data.yaml',
                        help='Ścieżka do pliku konfiguracyjnego datasetu')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu wejściowego')
    parser.add_argument('--batch', type=int, default=16,
                        help='Rozmiar batcha')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie CUDA lub cpu')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val', 'test'],
                        help='Podzbiór danych do walidacji')
    parser.add_argument('--conf', type=float, default=0.001,
                        help='Próg pewności dla detekcji')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='Próg IoU dla NMS')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    script_dir = Path(__file__).parent
    model_path = (script_dir / args.model).resolve()
    data_path = (script_dir / args.data).resolve()
    
    print("=" * 60)
    print("YOLO PV Detection - Walidacja")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Dane: {data_path}")
    print(f"Split: {args.split}")
    print("=" * 60)
    
    # Załaduj model
    model = YOLO(str(model_path))
    
    # Waliduj
    results = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=True,
    )
    
    print("\n" + "=" * 60)
    print("Wyniki walidacji:")
    print(f"  mAP50: {results.box.map50:.4f}")
    print(f"  mAP50-95: {results.box.map:.4f}")
    print(f"  Precision: {results.box.mp:.4f}")
    print(f"  Recall: {results.box.mr:.4f}")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    main()



