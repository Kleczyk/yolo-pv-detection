#!/usr/bin/env python3
"""
Skrypt do predykcji/inferencji z wytrenowanym modelem YOLO.

Użycie:
    python predict.py --source image.jpg
    python predict.py --source folder_ze_zdjeciami/
    python predict.py --source video.mp4
    python predict.py --source 0  # kamera
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Predykcja YOLO do detekcji PV')
    
    parser.add_argument('--model', type=str, 
                        default='../models/trained/pv_detection_best.pt',
                        help='Ścieżka do wytrenowanego modelu')
    parser.add_argument('--source', type=str, required=True,
                        help='Źródło: ścieżka do obrazu, folderu, video lub 0 dla kamery')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu wejściowego')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Próg pewności dla detekcji')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='Próg IoU dla NMS')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie CUDA lub cpu')
    parser.add_argument('--save', action='store_true', default=True,
                        help='Zapisz wyniki')
    parser.add_argument('--save-txt', action='store_true',
                        help='Zapisz wyniki jako pliki .txt')
    parser.add_argument('--save-crop', action='store_true',
                        help='Zapisz wycięte detekcje')
    parser.add_argument('--show', action='store_true',
                        help='Wyświetl wyniki')
    parser.add_argument('--project', type=str, default='../runs/predict',
                        help='Folder do zapisu wyników')
    parser.add_argument('--name', type=str, default='pv_detection',
                        help='Nazwa eksperymentu')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    script_dir = Path(__file__).parent
    model_path = (script_dir / args.model).resolve()
    project_path = (script_dir / args.project).resolve()
    
    # Obsługa źródła
    if args.source.isdigit():
        source = int(args.source)  # kamera
    else:
        source = str((script_dir / args.source).resolve())
    
    print("=" * 60)
    print("YOLO PV Detection - Predykcja")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Źródło: {source}")
    print(f"Próg pewności: {args.conf}")
    print("=" * 60)
    
    # Załaduj model
    model = YOLO(str(model_path))
    
    # Wykonaj predykcję
    results = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt,
        save_crop=args.save_crop,
        show=args.show,
        project=str(project_path),
        name=args.name,
        exist_ok=True,
    )
    
    print("\n" + "=" * 60)
    print("Predykcja zakończona!")
    print(f"Wyniki zapisane w: {project_path / args.name}")
    print("=" * 60)
    
    # Wyświetl podsumowanie detekcji
    total_detections = 0
    for r in results:
        total_detections += len(r.boxes)
        
    print(f"Łączna liczba wykrytych obiektów: {total_detections}")
    
    return results


if __name__ == '__main__':
    main()



