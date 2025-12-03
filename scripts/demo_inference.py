#!/usr/bin/env python3
"""
🔆 Demo - Szybka detekcja paneli PV

Prosty skrypt do testowania wytrenowanego modelu.

Użycie:
    python demo_inference.py image.jpg
    python demo_inference.py folder_ze_zdjeciami/
    python demo_inference.py --webcam
"""

import argparse
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
    import cv2
except ImportError:
    print("Instaluj wymagane pakiety:")
    print("  pip install ultralytics opencv-python")
    sys.exit(1)


def find_best_model():
    """Znajdź najlepszy dostępny model."""
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    
    # Kolejność szukania
    possible_paths = [
        project_dir / 'models' / 'trained' / 'pv_detection_best.pt',
        project_dir / 'runs' / 'train' / 'pv_detection' / 'weights' / 'best.pt',
    ]
    
    # Szukaj też w runs/train/*/weights/best.pt
    runs_dir = project_dir / 'runs' / 'train'
    if runs_dir.exists():
        for exp_dir in sorted(runs_dir.iterdir(), reverse=True):
            best_pt = exp_dir / 'weights' / 'best.pt'
            if best_pt.exists():
                possible_paths.insert(0, best_pt)
    
    for path in possible_paths:
        if path.exists():
            return path
    
    # Fallback - użyj pretrenowanego YOLOv8
    print("⚠️  Nie znaleziono wytrenowanego modelu PV!")
    print("   Używam domyślnego YOLOv8n (nie wykryje paneli PV)")
    return 'yolov8n.pt'


def run_inference(source, model_path, conf=0.25, show=True, save=True):
    """Uruchom detekcję."""
    print(f"\n🔆 YOLO PV Detection - Demo")
    print(f"{'='*50}")
    print(f"Model: {model_path}")
    print(f"Źródło: {source}")
    print(f"Próg pewności: {conf}")
    print(f"{'='*50}\n")
    
    # Załaduj model
    model = YOLO(str(model_path))
    
    # Uruchom predykcję
    results = model.predict(
        source=source,
        conf=conf,
        show=show,
        save=save,
        verbose=True
    )
    
    # Podsumowanie
    total_detections = sum(len(r.boxes) for r in results)
    print(f"\n{'='*50}")
    print(f"✅ Wykryto {total_detections} paneli PV")
    
    if save:
        print(f"📁 Wyniki zapisane w: runs/detect/")
    
    return results


def run_webcam(model_path, conf=0.25):
    """Uruchom detekcję na kamerze w czasie rzeczywistym."""
    print(f"\n🔆 YOLO PV Detection - Kamera na żywo")
    print(f"{'='*50}")
    print(f"Model: {model_path}")
    print(f"Naciśnij 'q' aby zakończyć")
    print(f"{'='*50}\n")
    
    model = YOLO(str(model_path))
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Nie można otworzyć kamery!")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detekcja
        results = model.predict(frame, conf=conf, verbose=False)
        
        # Rysuj wyniki
        annotated = results[0].plot()
        
        # Dodaj info
        num_detections = len(results[0].boxes)
        cv2.putText(annotated, f"Panele PV: {num_detections}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('YOLO PV Detection', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Demo detekcji paneli PV')
    parser.add_argument('source', nargs='?', default=None,
                        help='Ścieżka do obrazu lub folderu')
    parser.add_argument('--model', type=str, default=None,
                        help='Ścieżka do modelu (domyślnie auto-wykrywanie)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Próg pewności (0-1)')
    parser.add_argument('--webcam', action='store_true',
                        help='Użyj kamery')
    parser.add_argument('--no-show', action='store_true',
                        help='Nie wyświetlaj wyników')
    parser.add_argument('--no-save', action='store_true',
                        help='Nie zapisuj wyników')
    
    args = parser.parse_args()
    
    # Znajdź model
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = find_best_model()
    
    # Uruchom
    if args.webcam:
        run_webcam(model_path, args.conf)
    elif args.source:
        run_inference(
            args.source, 
            model_path, 
            conf=args.conf,
            show=not args.no_show,
            save=not args.no_save
        )
    else:
        print("Użycie:")
        print("  python demo_inference.py obraz.jpg")
        print("  python demo_inference.py folder/")
        print("  python demo_inference.py --webcam")


if __name__ == '__main__':
    main()



