# tools/fix_filenames.py
#
# SCOPO: Corregge i file_name nelle annotazioni rimuovendo il prefisso 'images/'.
# Il dataset originale ha file_name come 'images/img_001.jpg', ma il codice
# si aspetta solo 'img_001.jpg'. Questo script rimuove il prefisso.
#
# USO: python tools/fix_filenames.py
# INPUT/OUTPUT: dataset/annotations/instances_{train,val}.json (modificati in-place)
#
# AUTORE: Mirko Patruno
# DATA: Settembre 2026

import json
from pathlib import Path


def fix_filenames(json_file):
    """
    Rimuove il prefisso 'images/' dai file_name in un file JSON COCO.

    Args:
        json_file (str): percorso del file JSON da correggere (modificato in-place)
    """
    with open(json_file, 'r') as f:
        data = json.load(f)

    fixed = 0
    for img in data['images']:
        old_name = img['file_name']
        # Rimuovi il prefisso 'images/' se presente
        if old_name.startswith('images/'):
            img['file_name'] = old_name[len('images/'):]
            fixed += 1

    with open(json_file, 'w') as f:
        json.dump(data, f)

    print(f"✅ Corretti {fixed} file_name in: {json_file}")
    print(f"   Esempio: {data['images'][0]['file_name']}")


if __name__ == '__main__':
    fix_filenames('dataset/annotations/instances_train.json')
    fix_filenames('dataset/annotations/instances_val.json')
    print("✅ Tutti i file_name corretti!")