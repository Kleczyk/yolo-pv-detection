#!/usr/bin/env python3
"""
Skrypt do pobrania datasetu Solar Panel Detection z Roboflow.

Dataset: https://universe.roboflow.com/solardusty/solar_panel_detection-wcxou

Użycie:
    python download_roboflow_dataset.py --api-key TWOJ_KLUCZ_API
    
Aby uzyskać API key:
    1. Zarejestruj się na https://roboflow.com
    2. Przejdź do Settings -> API Keys
    3. Skopiuj swój klucz
"""

import argparse
import os
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Pobierz dataset Solar Panel z Roboflow')
    
    parser.add_argument('--api-key', type=str, required=True,
                        help='Klucz API Roboflow (uzyskaj na roboflow.com)')
    parser.add_argument('--version', type=int, default=1,
                        help='Wersja datasetu')
    parser.add_argument('--format', type=str, default='yolov8',
                        choices=['yolov8', 'yolov5', 'coco', 'voc'],
                        help='Format eksportu')
    parser.add_argument('--output', type=str, default='../dataset',
                        help='Folder docelowy')
    
    return parser.parse_args()


def download_dataset(api_key, version, format_type, output_dir):
    """Pobierz dataset z Roboflow."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Instalowanie roboflow...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'roboflow'])
        from roboflow import Roboflow
    
    print("=" * 60)
    print("Pobieranie datasetu Solar Panel Detection")
    print("=" * 60)
    
    # Połącz z Roboflow
    rf = Roboflow(api_key=api_key)
    
    # Pobierz projekt
    project = rf.workspace("solardusty").project("solar_panel_detection-wcxou")
    
    print(f"Projekt: {project.name}")
    print(f"Typ: {project.type}")
    
    # Pobierz wersję datasetu
    dataset = project.version(version).download(format_type)
    
    print(f"\nDataset pobrany do: {dataset.location}")
    
    return dataset.location


def organize_dataset(source_dir, output_dir):
    """Zorganizuj pobrany dataset do struktury projektu."""
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    print("\nOrganizowanie datasetu...")
    
    # Struktura Roboflow YOLOv8: train/, valid/, test/ z images/ i labels/
    splits_map = {
        'train': 'train',
        'valid': 'val',
        'test': 'test'
    }
    
    for src_split, dst_split in splits_map.items():
        src_images = source_path / src_split / 'images'
        src_labels = source_path / src_split / 'labels'
        
        dst_images = output_path / 'images' / dst_split
        dst_labels = output_path / 'labels' / dst_split
        
        if src_images.exists():
            dst_images.mkdir(parents=True, exist_ok=True)
            for img in src_images.glob('*'):
                if img.is_file():
                    shutil.copy(img, dst_images / img.name)
            print(f"  {src_split} images: {len(list(src_images.glob('*')))} plików")
        
        if src_labels.exists():
            dst_labels.mkdir(parents=True, exist_ok=True)
            for label in src_labels.glob('*.txt'):
                shutil.copy(label, dst_labels / label.name)
            print(f"  {src_split} labels: {len(list(src_labels.glob('*.txt')))} plików")
    
    # Skopiuj data.yaml jeśli istnieje
    data_yaml = source_path / 'data.yaml'
    if data_yaml.exists():
        shutil.copy(data_yaml, output_path.parent / 'configs' / 'data_roboflow.yaml')
        print(f"\nSkopiowano data.yaml do configs/data_roboflow.yaml")
    
    print("\n✓ Dataset zorganizowany!")


def main():
    args = parse_args()
    
    script_dir = Path(__file__).parent
    output_path = (script_dir / args.output).resolve()
    
    # Pobierz dataset
    dataset_location = download_dataset(
        args.api_key, 
        args.version, 
        args.format,
        str(output_path)
    )
    
    # Zorganizuj do struktury projektu
    organize_dataset(dataset_location, output_path)
    
    print("\n" + "=" * 60)
    print("Gotowe! Możesz teraz uruchomić trening:")
    print("  cd scripts")
    print("  python train.py --epochs 100")
    print("=" * 60)


if __name__ == '__main__':
    main()



