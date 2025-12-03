#!/usr/bin/env python3
"""
Skrypt pomocniczy do przygotowania datasetu.

Funkcje:
- Podział datasetu na train/val/test
- Konwersja z różnych formatów adnotacji do YOLO
- Weryfikacja datasetu

Użycie:
    python prepare_dataset.py --action split --ratio 0.8 0.1 0.1
    python prepare_dataset.py --action verify
    python prepare_dataset.py --action convert --format coco --input annotations.json
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Przygotowanie datasetu do YOLO')
    
    parser.add_argument('--action', type=str, required=True,
                        choices=['split', 'verify', 'convert', 'stats'],
                        help='Akcja do wykonania')
    parser.add_argument('--input', type=str, default='../dataset/raw',
                        help='Folder wejściowy z danymi')
    parser.add_argument('--output', type=str, default='../dataset',
                        help='Folder wyjściowy')
    parser.add_argument('--ratio', nargs=3, type=float, default=[0.8, 0.1, 0.1],
                        help='Proporcje train/val/test')
    parser.add_argument('--format', type=str, default='yolo',
                        choices=['coco', 'voc', 'labelme'],
                        help='Format źródłowy adnotacji (do konwersji)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed dla losowego podziału')
    
    return parser.parse_args()


def split_dataset(input_dir, output_dir, ratio, seed=42):
    """Podziel dataset na train/val/test."""
    random.seed(seed)
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Znajdź wszystkie obrazy
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = [f for f in input_path.iterdir() 
              if f.suffix.lower() in image_extensions]
    
    if not images:
        print(f"Brak obrazów w {input_path}")
        return
    
    # Sprawdź czy mają odpowiadające etykiety
    valid_pairs = []
    for img in images:
        label = img.with_suffix('.txt')
        if label.exists():
            valid_pairs.append((img, label))
        else:
            print(f"Brak etykiety dla: {img.name}")
    
    # Losowy podział
    random.shuffle(valid_pairs)
    
    n = len(valid_pairs)
    n_train = int(n * ratio[0])
    n_val = int(n * ratio[1])
    
    splits = {
        'train': valid_pairs[:n_train],
        'val': valid_pairs[n_train:n_train + n_val],
        'test': valid_pairs[n_train + n_val:]
    }
    
    # Kopiuj pliki
    for split_name, pairs in splits.items():
        img_dir = output_path / 'images' / split_name
        label_dir = output_path / 'labels' / split_name
        
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        
        for img, label in pairs:
            shutil.copy(img, img_dir / img.name)
            shutil.copy(label, label_dir / label.name)
        
        print(f"{split_name}: {len(pairs)} par (obrazy + etykiety)")
    
    print(f"\nDataset podzielony! Łącznie: {n} par")


def verify_dataset(dataset_dir):
    """Zweryfikuj poprawność datasetu."""
    dataset_path = Path(dataset_dir)
    
    errors = []
    stats = {'train': 0, 'val': 0, 'test': 0}
    class_counts = {}
    
    for split in ['train', 'val', 'test']:
        img_dir = dataset_path / 'images' / split
        label_dir = dataset_path / 'labels' / split
        
        if not img_dir.exists():
            errors.append(f"Brak folderu: {img_dir}")
            continue
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        images = [f for f in img_dir.iterdir() 
                  if f.suffix.lower() in image_extensions]
        
        for img in images:
            label = label_dir / img.with_suffix('.txt').name
            
            if not label.exists():
                errors.append(f"Brak etykiety: {label}")
                continue
            
            # Sprawdź format etykiety
            try:
                with open(label) as f:
                    for line_num, line in enumerate(f, 1):
                        parts = line.strip().split()
                        if len(parts) != 5:
                            errors.append(f"{label}:{line_num} - nieprawidłowa liczba wartości")
                            continue
                        
                        class_id = int(parts[0])
                        x, y, w, h = map(float, parts[1:])
                        
                        # Sprawdź zakresy
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                            errors.append(f"{label}:{line_num} - wartości poza zakresem [0, 1]")
                        
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1
                        
            except Exception as e:
                errors.append(f"Błąd parsowania {label}: {e}")
            
            stats[split] += 1
    
    # Raport
    print("=" * 60)
    print("Weryfikacja datasetu")
    print("=" * 60)
    print(f"\nStatystyki:")
    print(f"  Train: {stats['train']} obrazów")
    print(f"  Val: {stats['val']} obrazów")
    print(f"  Test: {stats['test']} obrazów")
    
    print(f"\nKlasy i liczba obiektów:")
    for class_id, count in sorted(class_counts.items()):
        print(f"  Klasa {class_id}: {count} obiektów")
    
    if errors:
        print(f"\nZnaleziono {len(errors)} błędów:")
        for err in errors[:10]:  # Pokaż pierwsze 10
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... i {len(errors) - 10} więcej")
    else:
        print("\n✓ Dataset jest poprawny!")
    
    print("=" * 60)


def convert_coco_to_yolo(coco_json, output_dir, images_dir):
    """Konwertuj adnotacje COCO do formatu YOLO."""
    with open(coco_json) as f:
        coco = json.load(f)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Mapa kategorii
    cat_map = {cat['id']: idx for idx, cat in enumerate(coco['categories'])}
    
    # Mapa obrazów
    img_map = {img['id']: img for img in coco['images']}
    
    # Grupuj adnotacje po obrazie
    img_annotations = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in img_annotations:
            img_annotations[img_id] = []
        img_annotations[img_id].append(ann)
    
    # Konwertuj
    for img_id, annotations in img_annotations.items():
        img_info = img_map[img_id]
        img_w, img_h = img_info['width'], img_info['height']
        
        label_file = output_path / Path(img_info['file_name']).with_suffix('.txt').name
        
        with open(label_file, 'w') as f:
            for ann in annotations:
                class_id = cat_map[ann['category_id']]
                x, y, w, h = ann['bbox']
                
                # Konwertuj do formatu YOLO (normalizowane centrum + wymiary)
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
    
    print(f"Skonwertowano {len(img_annotations)} plików etykiet")
    
    # Zapisz mapowanie klas
    classes_file = output_path / 'classes.txt'
    with open(classes_file, 'w') as f:
        for cat in sorted(coco['categories'], key=lambda x: cat_map[x['id']]):
            f.write(f"{cat['name']}\n")
    
    print(f"Zapisano listę klas do: {classes_file}")


def show_stats(dataset_dir):
    """Pokaż statystyki datasetu."""
    verify_dataset(dataset_dir)


def main():
    args = parse_args()
    script_dir = Path(__file__).parent
    
    input_path = (script_dir / args.input).resolve()
    output_path = (script_dir / args.output).resolve()
    
    if args.action == 'split':
        split_dataset(input_path, output_path, args.ratio, args.seed)
    elif args.action == 'verify':
        verify_dataset(output_path)
    elif args.action == 'convert':
        if args.format == 'coco':
            convert_coco_to_yolo(input_path, output_path / 'labels', output_path / 'images')
        else:
            print(f"Format {args.format} nie jest jeszcze obsługiwany")
    elif args.action == 'stats':
        show_stats(output_path)


if __name__ == '__main__':
    main()



