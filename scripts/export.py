#!/usr/bin/env python3
"""
Skrypt do eksportu modelu YOLO do różnych formatów.

Użycie:
    python export.py --format onnx
    python export.py --format tensorrt --half
    python export.py --format tflite
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Eksport modelu YOLO')
    
    parser.add_argument('--model', type=str, 
                        default='../models/trained/pv_detection_best.pt',
                        help='Ścieżka do wytrenowanego modelu')
    parser.add_argument('--format', type=str, default='onnx',
                        choices=['onnx', 'torchscript', 'tensorrt', 'tflite', 
                                 'coreml', 'saved_model', 'pb', 'openvino'],
                        help='Format eksportu')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu wejściowego')
    parser.add_argument('--half', action='store_true',
                        help='Eksport z FP16 (half precision)')
    parser.add_argument('--dynamic', action='store_true',
                        help='Dynamiczne wymiary wejściowe (ONNX)')
    parser.add_argument('--simplify', action='store_true', default=True,
                        help='Uproszczenie modelu ONNX')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie CUDA lub cpu')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    script_dir = Path(__file__).parent
    model_path = (script_dir / args.model).resolve()
    
    print("=" * 60)
    print("YOLO PV Detection - Eksport modelu")
    print("=" * 60)
    print(f"Model źródłowy: {model_path}")
    print(f"Format docelowy: {args.format}")
    print(f"Half precision: {args.half}")
    print("=" * 60)
    
    # Załaduj model
    model = YOLO(str(model_path))
    
    # Eksportuj
    exported_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify,
        device=args.device,
    )
    
    print("\n" + "=" * 60)
    print("Eksport zakończony!")
    print(f"Model wyeksportowany do: {exported_path}")
    print("=" * 60)
    
    return exported_path


if __name__ == '__main__':
    main()



