# src/extract_cell_crops.py
#
# SCOPO: Estrazione automatica di ritagli (crop) rappresentativi per ciascuna
# delle 10 classi del dataset NMCD, selezionando le cellule più isolate
# (minima sovrapposizione IoU) e lontane dai bordi dell'immagine.
#
# USO: python src/extract_cell_crops.py
# INPUT: data/NMCD.coco/<train|valid|test>/_annotations.coco.json e relative immagini
# OUTPUT: salva in cell_crops/ il miglior ritaglio (crop_<classe>.png) e 2 alternative
#
# AUTORE: Mirko Patruno
# DATA: Dicembre 2026

import json
from pathlib import Path
from PIL import Image

# ============================================================================
# 1. CONFIGURAZIONE
# ============================================================================

DATA_DIR = Path("data/NMCD.coco")
OUT_DIR = Path("cell_crops")
SPLITS = ["train", "valid", "test"]
TOP_K = 3
PADDING_RATIO = 0.18
BORDER_MARGIN = 15

# Mappa dei nomi: COCO originale -> nome file ritaglio per LaTeX
TARGET_CLASSES = {
    'epithelial': 'crop_epithelial',
    'neutrophil': 'crop_neutrophil',
    'eosinophil': 'crop_eosinophil',
    'mast cell': 'crop_mast_cell',
    'mast_cell': 'crop_mast_cell',
    'lymphocyte': 'crop_lymphocyte',
    'muciparous': 'crop_muciparous',
    'metaplastic': 'crop_metaplastic',
    'epithelial ciliated': 'crop_ciliated',
    'ciliated': 'crop_ciliated',
    'emazia': 'crop_erythrocyte',
    'erythrocyte': 'crop_erythrocyte',
    'artefatto': 'crop_artifact',
    'artifact': 'crop_artifact'
}

# ============================================================================
# 2. FUNZIONI DI SUPPORTO
# ============================================================================

def compute_iou(box1, box2):
    """Calcola l'Intersection over Union (IoU) tra due bounding box [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


# ============================================================================
# 3. RACCOLTA E SELEZIONE DEI CANDIDATI
# ============================================================================

def collect_candidates():
    """Scansiona gli split del dataset e assegna uno score di isolamento a ogni cellula."""
    candidates = {}

    for split in SPLITS:
        ann_path = DATA_DIR / split / "_annotations.coco.json"
        if not ann_path.exists():
            continue

        with open(ann_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)

        cat_map = {cat['id']: cat['name'] for cat in coco_data['categories']}
        img_map = {img['id']: img for img in coco_data['images']}

        # Raggruppa le annotazioni per image_id
        anns_by_image = {}
        for ann in coco_data['annotations']:
            anns_by_image.setdefault(ann['image_id'], []).append(ann)

        for img_id, anns in anns_by_image.items():
            img_info = img_map[img_id]
            img_w, img_h = img_info['width'], img_info['height']
            img_path = DATA_DIR / split / "images" / Path(img_info['file_name']).name

            if not img_path.exists():
                continue

            for idx, ann in enumerate(anns):
                raw_name = cat_map.get(ann['category_id'], '')
                out_name = TARGET_CLASSES.get(raw_name)
                if not out_name:
                    continue

                x, y, w, h = ann['bbox']
                area = w * h

                # Verifica che la cellula non sia tagliata vicino ai bordi
                margin_ok = (
                    x > BORDER_MARGIN
                    and y > BORDER_MARGIN
                    and (x + w) < img_w - BORDER_MARGIN
                    and (y + h) < img_h - BORDER_MARGIN
                )

                # Calcola la massima sovrapposizione con le altre cellule nello stesso campo
                max_iou = 0.0
                for j, other in enumerate(anns):
                    if idx != j:
                        max_iou = max(max_iou, compute_iou(ann['bbox'], other['bbox']))

                # Priorità: lontano dai bordi -> minima sovrapposizione -> area maggiore
                score = (1 if margin_ok else 0, -round(max_iou, 3), area)
                candidates.setdefault(out_name, []).append((score, img_path, ann['bbox']))

    return candidates


# ============================================================================
# 4. SALVATAGGIO DEI RITAGLI
# ============================================================================

def save_top_crops(candidates):
    """Ordina i candidati per classe e salva i migliori ritagli su disco."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for out_name, items in sorted(candidates.items()):
        items.sort(key=lambda t: t[0], reverse=True)
        best_iou = -items[0][0][1]
        print(f"   {out_name:<20} -> {len(items):>4} istanze (miglior IoU sovrapposizione: {best_iou:.3f})")

        for rank, (score, img_path, (x, y, w, h)) in enumerate(items[:TOP_K], start=1):
            with Image.open(img_path) as im:
                img_w, img_h = im.size
                pad_x = w * PADDING_RATIO
                pad_y = h * PADDING_RATIO

                left = max(0, int(x - pad_x))
                top = max(0, int(y - pad_y))
                right = min(img_w, int(x + w + pad_x))
                bottom = min(img_h, int(y + h + pad_y))

                crop = im.crop((left, top, right, bottom))
                filename = f"{out_name}.png" if rank == 1 else f"{out_name}_alt{rank}.png"
                crop.save(OUT_DIR / filename)


# ============================================================================
# 5. MAIN
# ============================================================================

if __name__ == '__main__':
    print(f"🔍 Ricerca esempi rappresentativi in: {DATA_DIR}")
    candidates = collect_candidates()

    print("\n📊 Estrazione ritagli migliori per classe:")
    save_top_crops(candidates)

    print(f"\n✅ Ritagli salvati in: {OUT_DIR.resolve()}")
