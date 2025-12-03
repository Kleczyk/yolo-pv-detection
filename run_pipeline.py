#!/usr/bin/env python3
"""
🚀 GŁÓWNY PROGRAM - Pipeline do treningu modelu detekcji paneli PV

Ten skrypt uruchamia cały proces:
1. Pobieranie datasetu z Roboflow (opcjonalnie)
2. Weryfikacja datasetu
3. Trening modelu YOLO
4. Walidacja wyników
5. Eksport modelu

Użycie:
    # Pełny pipeline z pobieraniem datasetu
    python run_pipeline.py --download --api-key TWOJ_KLUCZ
    
    # Tylko trening (gdy masz już dane)
    python run_pipeline.py --train --epochs 100
    
    # Szybki test
    python run_pipeline.py --train --epochs 10 --model yolov8n.pt
    
    # Pełny pipeline bez pobierania
    python run_pipeline.py --train --validate --export
"""

import argparse
import sys
import subprocess
from pathlib import Path
from datetime import datetime


def print_banner():
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🔆 YOLO PV Detection - Solar Panel Detector 🔆              ║
    ║                                                               ║
    ║   Automatyczny pipeline do treningu modelu                    ║
    ║   detekcji paneli fotowoltaicznych                            ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_step(step_num, total, message):
    print(f"\n{'='*60}")
    print(f"[{step_num}/{total}] {message}")
    print('='*60)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Pipeline do treningu modelu detekcji paneli PV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Przykłady użycia:
  python run_pipeline.py --download --api-key ABC123 --train --epochs 50
  python run_pipeline.py --train --model yolov8s.pt --epochs 100
  python run_pipeline.py --validate --model models/trained/pv_detection_best.pt
  python run_pipeline.py --predict --source test_image.jpg
        """
    )
    
    # Akcje
    parser.add_argument('--download', action='store_true',
                        help='Pobierz dataset z Roboflow')
    parser.add_argument('--verify', action='store_true',
                        help='Zweryfikuj dataset')
    parser.add_argument('--train', action='store_true',
                        help='Trenuj model')
    parser.add_argument('--validate', action='store_true',
                        help='Waliduj wytrenowany model')
    parser.add_argument('--export', action='store_true',
                        help='Eksportuj model do ONNX')
    parser.add_argument('--predict', action='store_true',
                        help='Uruchom predykcję')
    
    # Parametry pobierania
    parser.add_argument('--api-key', type=str,
                        help='Klucz API Roboflow')
    parser.add_argument('--dataset-version', type=int, default=1,
                        help='Wersja datasetu Roboflow')
    
    # Parametry treningu
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='Model bazowy (yolov8n/s/m/l/x.pt)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Liczba epok treningu')
    parser.add_argument('--batch', type=int, default=16,
                        help='Rozmiar batcha')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Rozmiar obrazu')
    parser.add_argument('--device', type=str, default='0',
                        help='Urządzenie (0, 1, cpu)')
    
    # Parametry predykcji
    parser.add_argument('--source', type=str,
                        help='Źródło do predykcji (obraz, folder, video)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Próg pewności')
    
    # Inne
    parser.add_argument('--name', type=str, 
                        default=f'pv_{datetime.now().strftime("%Y%m%d_%H%M")}',
                        help='Nazwa eksperymentu')
    
    return parser.parse_args()


def run_command(cmd, cwd=None):
    """Uruchom komendę i pokaż output."""
    print(f"Uruchamiam: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode == 0


def check_dataset(project_dir):
    """Sprawdź czy dataset istnieje."""
    dataset_dir = project_dir / 'dataset'
    train_images = dataset_dir / 'images' / 'train'
    
    if not train_images.exists():
        return False, 0
    
    images = list(train_images.glob('*.[jJ][pP][gG]')) + \
             list(train_images.glob('*.[pP][nN][gG]'))
    
    return len(images) > 0, len(images)


def download_dataset(args, project_dir):
    """Pobierz dataset z Roboflow."""
    if not args.api_key:
        print("❌ Błąd: Podaj --api-key do pobrania datasetu!")
        print("   Uzyskaj klucz na: https://roboflow.com -> Settings -> API Keys")
        return False
    
    script = project_dir / 'scripts' / 'download_roboflow_dataset.py'
    cmd = [
        sys.executable, str(script),
        '--api-key', args.api_key,
        '--version', str(args.dataset_version)
    ]
    
    return run_command(cmd)


def verify_dataset(project_dir):
    """Zweryfikuj dataset."""
    script = project_dir / 'scripts' / 'prepare_dataset.py'
    cmd = [sys.executable, str(script), '--action', 'verify']
    return run_command(cmd, cwd=project_dir / 'scripts')


def train_model(args, project_dir):
    """Trenuj model."""
    script = project_dir / 'scripts' / 'train.py'
    cmd = [
        sys.executable, str(script),
        '--model', args.model,
        '--epochs', str(args.epochs),
        '--batch', str(args.batch),
        '--imgsz', str(args.imgsz),
        '--device', args.device,
        '--name', args.name
    ]
    return run_command(cmd, cwd=project_dir / 'scripts')


def validate_model(args, project_dir):
    """Waliduj model."""
    # Znajdź najlepszy model
    model_path = project_dir / 'models' / 'trained' / 'pv_detection_best.pt'
    if not model_path.exists():
        # Szukaj w runs
        runs_dir = project_dir / 'runs' / 'train'
        if runs_dir.exists():
            for exp_dir in sorted(runs_dir.iterdir(), reverse=True):
                best_pt = exp_dir / 'weights' / 'best.pt'
                if best_pt.exists():
                    model_path = best_pt
                    break
    
    if not model_path.exists():
        print("❌ Nie znaleziono wytrenowanego modelu!")
        return False
    
    script = project_dir / 'scripts' / 'validate.py'
    cmd = [
        sys.executable, str(script),
        '--model', str(model_path),
        '--device', args.device
    ]
    return run_command(cmd, cwd=project_dir / 'scripts')


def export_model(args, project_dir):
    """Eksportuj model do ONNX."""
    model_path = project_dir / 'models' / 'trained' / 'pv_detection_best.pt'
    if not model_path.exists():
        print("❌ Nie znaleziono modelu do eksportu!")
        return False
    
    script = project_dir / 'scripts' / 'export.py'
    cmd = [
        sys.executable, str(script),
        '--model', str(model_path),
        '--format', 'onnx'
    ]
    return run_command(cmd, cwd=project_dir / 'scripts')


def run_prediction(args, project_dir):
    """Uruchom predykcję."""
    if not args.source:
        print("❌ Podaj --source (ścieżka do obrazu/folderu/video)")
        return False
    
    model_path = project_dir / 'models' / 'trained' / 'pv_detection_best.pt'
    if not model_path.exists():
        print("❌ Nie znaleziono wytrenowanego modelu!")
        return False
    
    script = project_dir / 'scripts' / 'predict.py'
    cmd = [
        sys.executable, str(script),
        '--model', str(model_path),
        '--source', args.source,
        '--conf', str(args.conf),
        '--device', args.device
    ]
    return run_command(cmd, cwd=project_dir / 'scripts')


def main():
    print_banner()
    args = parse_args()
    
    # Znajdź katalog projektu
    project_dir = Path(__file__).parent.resolve()
    
    print(f"📁 Katalog projektu: {project_dir}")
    
    # Sprawdź czy są jakieś akcje do wykonania
    actions = [args.download, args.verify, args.train, args.validate, args.export, args.predict]
    if not any(actions):
        print("\n⚠️  Nie wybrano żadnej akcji!")
        print("   Użyj --help aby zobaczyć dostępne opcje")
        print("\n   Przykłady:")
        print("   python run_pipeline.py --train --epochs 50")
        print("   python run_pipeline.py --download --api-key KLUCZ --train")
        return
    
    # Policz kroki
    total_steps = sum(actions)
    current_step = 0
    
    # 1. Pobieranie datasetu
    if args.download:
        current_step += 1
        print_step(current_step, total_steps, "📥 Pobieranie datasetu z Roboflow")
        if not download_dataset(args, project_dir):
            print("❌ Pobieranie nie powiodło się!")
            return
        print("✅ Dataset pobrany!")
    
    # Sprawdź dataset
    has_data, num_images = check_dataset(project_dir)
    if not has_data and (args.train or args.verify):
        print("\n❌ Brak danych treningowych!")
        print("   Użyj --download --api-key KLUCZ aby pobrać dataset")
        print("   lub ręcznie dodaj zdjęcia do dataset/images/train/")
        return
    
    if has_data:
        print(f"\n📊 Dataset: {num_images} obrazów treningowych")
    
    # 2. Weryfikacja
    if args.verify:
        current_step += 1
        print_step(current_step, total_steps, "🔍 Weryfikacja datasetu")
        verify_dataset(project_dir)
    
    # 3. Trening
    if args.train:
        current_step += 1
        print_step(current_step, total_steps, "🏋️ Trening modelu")
        print(f"   Model: {args.model}")
        print(f"   Epoki: {args.epochs}")
        print(f"   Batch: {args.batch}")
        print(f"   Urządzenie: {args.device}")
        
        if not train_model(args, project_dir):
            print("❌ Trening nie powiódł się!")
            return
        print("✅ Trening zakończony!")
    
    # 4. Walidacja
    if args.validate:
        current_step += 1
        print_step(current_step, total_steps, "📈 Walidacja modelu")
        validate_model(args, project_dir)
    
    # 5. Eksport
    if args.export:
        current_step += 1
        print_step(current_step, total_steps, "📦 Eksport modelu do ONNX")
        export_model(args, project_dir)
    
    # 6. Predykcja
    if args.predict:
        current_step += 1
        print_step(current_step, total_steps, "🔮 Predykcja")
        run_prediction(args, project_dir)
    
    # Podsumowanie
    print("\n" + "="*60)
    print("🎉 PIPELINE ZAKOŃCZONY!")
    print("="*60)
    
    if args.train:
        print(f"\n📁 Wyniki treningu: {project_dir / 'runs' / 'train' / args.name}")
        print(f"📦 Model: {project_dir / 'models' / 'trained' / 'pv_detection_best.pt'}")
    
    print("\n💡 Następne kroki:")
    print("   - Predykcja: python run_pipeline.py --predict --source obraz.jpg")
    print("   - Eksport: python run_pipeline.py --export")


if __name__ == '__main__':
    main()



