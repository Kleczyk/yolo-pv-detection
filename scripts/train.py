#!/usr/bin/env python3
"""
Skrypt do trenowania modelu YOLO do detekcji paneli PV.

Użycie:
    python train.py --epochs 100 --batch 16 --model yolov8n.pt
    python train.py --resume  # wznowienie treningu
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Trenowanie YOLO do detekcji PV')
    
    # Model
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='Model bazowy: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt')
    
    # Dane
    parser.add_argument('--data', type=str, default='../configs/data.yaml',
                        help='Ścieżka do pliku konfiguracyjnego datasetu')
    
    # Hiperparametry treningu
    parser.add_argument('--epochs', type=int, default=100,
                        help='Liczba epok treningu')
    parser.add_argument('--batch', type=int, default=16,
                        help='Rozmiar batcha')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu wejściowego')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    
    # Urządzenie
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie CUDA (np. 0, 0,1,2,3) lub cpu')
    
    # Zapis
    parser.add_argument('--project', type=str, default='../runs/train',
                        help='Folder projektu do zapisu wyników')
    parser.add_argument('--name', type=str, default='pv_detection',
                        help='Nazwa eksperymentu')
    
    # Wznowienie
    parser.add_argument('--resume', action='store_true',
                        help='Wznów ostatni trening')
    
    # Inne
    parser.add_argument('--workers', type=int, default=8,
                        help='Liczba workerów do ładowania danych')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Użyj wstępnie wytrenowanych wag')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Przejdź do katalogu scripts
    script_dir = Path(__file__).parent
    
    # Ścieżki
    data_path = (script_dir / args.data).resolve()
    project_path = (script_dir / args.project).resolve()
    
    print("=" * 60)
    print("YOLO PV Detection - Trening")
    print("=" * 60)
    print(f"Model bazowy: {args.model}")
    print(f"Konfiguracja danych: {data_path}")
    print(f"Epoki: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Rozmiar obrazu: {args.imgsz}")
    print(f"Urządzenie: {args.device}")
    print("=" * 60)
    
    # Załaduj model
    if args.resume:
        # Wznów trening z ostatniego checkpointu
        model = YOLO(project_path / args.name / 'weights' / 'last.pt')
        print("Wznawianie treningu z ostatniego checkpointu...")
    else:
        # Nowy trening
        model = YOLO(args.model)
        print(f"Ładowanie modelu bazowego: {args.model}")
    
    # Trenuj model
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        device=args.device,
        project=str(project_path),
        name=args.name,
        exist_ok=True,
        pretrained=args.pretrained,
        workers=args.workers,
        verbose=True,
        save=True,
        plots=True,
    )
    
    print("\n" + "=" * 60)
    print("Trening zakończony!")
    print(f"Najlepszy model zapisany w: {project_path / args.name / 'weights' / 'best.pt'}")
    print("=" * 60)
    
    # Kopiuj najlepszy model do folderu trained
    best_model_path = project_path / args.name / 'weights' / 'best.pt'
    if best_model_path.exists():
        import shutil
        trained_dir = script_dir.parent / 'models' / 'trained'
        trained_dir.mkdir(parents=True, exist_ok=True)
        dest_path = trained_dir / f'pv_detection_best.pt'
        shutil.copy(best_model_path, dest_path)
        print(f"Model skopiowany do: {dest_path}")
    
    return results


if __name__ == '__main__':
    main()



