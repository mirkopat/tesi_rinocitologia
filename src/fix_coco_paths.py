# src/fix_coco_paths.py
#
# SCOPO: Corregge i percorsi delle immagini nei file COCO per RF-DETR.
# RF-DETR si aspetta che i file_name abbiano il prefisso 'images/',
# mentre il dataset NMCD originale non lo ha. Questo script aggiunge
# il prefisso a tutti i file_name che non lo hanno già.
#
# USO: python src/fix_coco_paths.py
# INPUT/OUTPUT: data/NMCD.coco/{train,valid,test}/_annotations.coco.json (modificati in-place)
#
# AUTORE: Mirko Patruno
# DATA: Settembre 2026

import json
from pathlib import Path


def fix_paths(coco_file):
    """
    Aggiunge il prefisso 'images/' ai file_name in un file JSON COCO.

    Args:
        coco_file (str): percorso del file JSON da correggere (modificato in-place)
    """
    with open(coco_file, 'r') as f:
        coco = json.load(f)

    # Aggiunge "images/" al prefisso di ogni file_name
    for img in coco['images']:
        if not img['file_name'].startswith('images/'):
            img['file_name'] = 'images/' + img['file_name']

    with open(coco_file, 'w') as f:
        json.dump(coco, f)

    print(f"✅ Corretto: {coco_file}")


# Correggi tutti gli split
fix_paths('data/NMCD.coco/train/_annotations.coco.json')
fix_paths('data/NMCD.coco/valid/_annotations.coco.json')
fix_paths('data/NMCD.coco/test/_annotations.coco.json')

print("✅ Tutti i percorsi corretti!")