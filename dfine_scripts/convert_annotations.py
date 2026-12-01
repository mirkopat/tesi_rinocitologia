# tools/convert_annotations.py
#
# SCOPO: Converte i category_id delle annotazioni COCO per D-FINE.
# D-FINE (e molti framework) si aspettano che i category_id partano da 0,
# mentre COCO parte da 1. Questo script:
#   - Esclude la categoria 'cells' (id 0, generica)
#   - Rimappa i category_id da 1..N a 0..N-1
#   - Aggiorna sia 'annotations' che 'categories'
#
# USO: python tools/convert_annotations.py
# INPUT: dataset/annotations/instances_{train,val}.json
# OUTPUT: dataset/annotations/instances_{train,val}_converted.json
#
# AUTORE: Mirko Patruno
# DATA: Settembre 2026

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def convert_annotations(input_file, output_file):
    """
    Converte i category_id da 1-based a 0-based.

    Args:
        input_file (Path): file JSON di input (COCO originale)
        output_file (Path): file JSON di output (COCO convertito)
    """
    if not input_file.exists():
        print(f"❌ File non trovato: {input_file}")
        return

    with open(input_file, 'r') as f:
        data = json.load(f)

    old_categories = [cat for cat in data['categories'] if cat['name'] != 'cells']
    old_ids = sorted([cat['id'] for cat in old_categories])

    id_map = {old_id: new_id for new_id, old_id in enumerate(old_ids)}

    print(f"  Mappatura: {id_map}")

    new_annotations = []
    for ann in data['annotations']:
        old_id = ann['category_id']
        if old_id in id_map:
            ann['category_id'] = id_map[old_id]
            new_annotations.append(ann)

    new_categories = []
    for new_id, old_id in enumerate(old_ids):
        for cat in data['categories']:
            if cat['id'] == old_id:
                new_cat = cat.copy()
                new_cat['id'] = new_id
                new_categories.append(new_cat)
                break

    data['annotations'] = new_annotations
    data['categories'] = new_categories

    with open(output_file, 'w') as f:
        json.dump(data, f)

    print(f"  ✅ Convertito: {output_file}")
    print(f"     - Immagini: {len(data['images'])}")
    print(f"     - Annotazioni: {len(data['annotations'])}")
    print(f"     - Categorie: {[c['name'] for c in data['categories']]}")


if __name__ == '__main__':
    print("🔧 Conversione annotazioni per D-FINE")

    input_train = BASE_DIR / 'dataset/annotations/instances_train.json'
    input_val = BASE_DIR / 'dataset/annotations/instances_val.json'
    output_train = BASE_DIR / 'dataset/annotations/instances_train_converted.json'
    output_val = BASE_DIR / 'dataset/annotations/instances_val_converted.json'

    convert_annotations(input_train, output_train)
    convert_annotations(input_val, output_val)

    print("✅ Tutte le annotazioni convertite!")