# src/check_labels.py
#
# SCOPO: Analizza la distribuzione delle classi nei file di label YOLO (.txt)
# del dataset NMCD, contando quante istanze ci sono per ogni class_id.
#
# USO: python src/check_labels.py
# INPUT: data/NMCD.coco/valid/labels/*.txt
# OUTPUT: stampa a video il numero di file analizzati e la distribuzione delle classi
#
# AUTORE: Mirko Patruno
# DATA: Settembre 2026

import os
from pathlib import Path
from collections import Counter

labels_dir = Path('data/NMCD.coco/valid/labels')

class_counts = Counter()
total_files = 0

for label_file in labels_dir.glob('*.txt'):
    total_files += 1
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                class_id = int(parts[0])
                class_counts[class_id] += 1

print(f"File di labels analizzati: {total_files}")
print("\nDistribuzione delle classi (YOLO ID):")
for class_id, count in sorted(class_counts.items()):
    print(f"  Classe {class_id}: {count} istanze")